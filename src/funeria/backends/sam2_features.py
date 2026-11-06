"""Bounded CUDA lookahead without batching or changing image-encoder arithmetic."""
from __future__ import annotations
from collections import OrderedDict
from .tensor_frames import TensorFrames


class Sam2FeatureBank:
    """Cube-local, byte-bounded admission cache; keep hits even during long scans."""
    def __init__(self, max_bytes: int):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("Le budget du cache de features doit etre un entier positif.")
        self.max_bytes = max_bytes
        self.cache, self.sources, self.storages = {}, {}, {}
        self.positions = None
        self.bytes = self.hits = self.encodes = 0

    def get(self, frames, index: int):
        entry = self.cache.get((id(frames), index))
        if entry is not None:
            self.hits += 1
        return entry

    def add(self, frames, index: int, entry):
        import torch
        self.encodes += 1
        image, features, ready = entry
        positions = features["vision_pos_enc"]
        if self.positions is not None and len(positions) == len(self.positions):
            if all(a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
                   for a, b in zip(positions, self.positions)):
                positions = self.positions
        # SAM2's video feature accessor consumes only these two backbone fields.
        features = {"backbone_fpn": features["backbone_fpn"], "vision_pos_enc": positions}
        entry = image, features, ready
        storages = {}
        for tensor in (image, *features["backbone_fpn"], *positions):
            storage = tensor.untyped_storage()
            key = (tensor.device, storage.data_ptr())
            if key not in self.storages:
                storages[key] = storage.nbytes()
        size = sum(storages.values())
        if self.bytes + size <= self.max_bytes:
            self.cache[id(frames), index] = entry
            self.sources[id(frames)] = frames
            self.storages.update(storages)
            self.bytes += size
            if self.positions is None:
                self.positions = positions
        return entry

    def clear(self) -> None:
        self.cache.clear()
        self.sources.clear()
        self.storages.clear()
        self.positions = None
        self.bytes = 0


class Sam2FeatureCache:
    def __init__(self, predictor, images: TensorFrames, initial: dict, *,
                 reverse: bool = False, stream=None, shared: Sam2FeatureBank | None = None,
                 prefetch: bool = True):
        import torch
        self.predictor, self.images = predictor, images
        self.device, self.reverse = predictor.device, reverse
        self.shared, self.prefetch = shared, prefetch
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
        entry = self.shared.get(self.images.frames, index) if self.shared is not None else None
        if entry is None:
            cpu = self.images[index].pin_memory()
            with torch.cuda.stream(self.stream):
                image = cpu.to(self.device, non_blocking=True).float().unsqueeze(0)
                features = self.predictor.forward_image(image)
                ready = torch.cuda.Event()
                ready.record(self.stream)
                entry = image, features, ready
                if self.shared is not None:
                    entry = self.shared.add(self.images.frames, index, entry)
        self.cache[index] = entry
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
        if self.prefetch:
            self._enqueue(index + (-1 if self.reverse else 1))
        return image, features

    def clear(self) -> None:
        try:
            self.stream.synchronize()
        finally:
            self.cache.clear()
