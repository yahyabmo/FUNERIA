"""Bounded CUDA lookahead without batching or changing image-encoder arithmetic."""
from __future__ import annotations
from collections import OrderedDict
from .tensor_frames import TensorFrames


class Sam2FeatureCache:
    def __init__(self, predictor, images: TensorFrames, initial: dict, *,
                 reverse: bool = False, stream=None):
        import torch
        self.predictor, self.images = predictor, images
        self.device, self.reverse = predictor.device, reverse
        self.stream = stream if stream is not None else torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        ready = torch.cuda.Event()
        ready.record(current)
        self.cache = OrderedDict(
            (index, (image, features, ready))
            for index, (image, features) in initial.items())

    def _enqueue(self, index: int) -> None:
        import torch
        if index in self.cache or not 0 <= index < len(self.images):
            return
        cpu = self.images[index].pin_memory()
        with torch.cuda.stream(self.stream):
            image = cpu.to(self.device, non_blocking=True).float().unsqueeze(0)
            features = self.predictor.forward_image(image)
            ready = torch.cuda.Event()
            ready.record(self.stream)
        self.cache[index] = image, features, ready
        if len(self.cache) > 2:
            self.cache.popitem(last=False)

    def get(self, index: int, default=None):
        import torch
        if not 0 <= index < len(self.images):
            return default
        self._enqueue(index)
        image, features, ready = self.cache[index]
        self.cache.move_to_end(index)
        current = torch.cuda.current_stream(self.device)
        current.wait_event(ready)
        # Features produced on the lookahead stream are consumed on SAM2's stream.
        for tensor in (image, *features["backbone_fpn"], *features["vision_pos_enc"]):
            tensor.record_stream(current)
        self._enqueue(index + (-1 if self.reverse else 1))
        return image, features

    def clear(self) -> None:
        try:
            self.stream.synchronize()
        finally:
            self.cache.clear()
