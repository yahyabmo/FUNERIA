"""Session interactive : conserver la mémoire, ajouter les prompts au moment voulu."""
from contextlib import ExitStack
import numpy as np
from ..contracts import PredictionFrame, Prompt
from .sam2_state import clear_state, init_from_frames
from .tensor_frames import TensorFrames
from .torch_context import inference_context


class Sam2Session:
    def __init__(self, backend, frames):
        self.backend, self.frames = backend, frames
        self.stack = ExitStack()
        self.ids = set()

    def __enter__(self):
        b = self.backend
        try:
            self.stack.enter_context(inference_context(b.device, b.precision))
            self.images = TensorFrames(self.frames, b.predictor.image_size,
                                      (.485, .456, .406), (.229, .224, .225), b.cache_size)
            self.stack.callback(self.images.clear)
            height, width = self.frames.shape[1:]
            self.state = init_from_frames(b.predictor, self.images, height, width, b.offload_state,
                                          prefetch_features=b.prefetch_features,
                                          feature_stream=b.feature_stream())
            self.stack.callback(clear_state, self.state)
            return self
        except BaseException:
            self.stack.close()
            raise

    def add(self, prompt: Prompt):
        if (prompt.object_id in self.ids) != (prompt.action == "correct"):
            raise ValueError("Initialisation/correction incompatible avec les objets de la session.")
        args = dict(inference_state=self.state, frame_idx=prompt.z, obj_id=prompt.object_id)
        predictor = self.backend.predictor
        if prompt.mask is not None:
            predictor.add_new_mask(**args, mask=prompt.mask)
        else:
            predictor.add_new_points_or_box(**args, points=prompt.points, labels=prompt.labels,
                                            box=prompt.box, normalize_coords=True)
        self.ids.add(prompt.object_id)

    def segment(self, start: int, end: int, *, reverse: bool = False):
        # SAM2 ignore start=0 en sens inverse. Rejouer 1->0 seulement à ce bord.
        actual_start = 1 if reverse and start == 0 and len(self.frames) > 1 else start
        actual_reverse = reverse and actual_start > 0
        if self.backend.prefetch_features:
            self.state["cached_features"].reverse = actual_reverse
        stream = self.backend.predictor.propagate_in_video(
            self.state, start_frame_idx=actual_start,
            max_frame_num_to_track=abs(end-actual_start), reverse=actual_reverse)
        expected = iter(range(start, end + (-1 if reverse else 1), -1 if reverse else 1))
        try:
            for z, ids, logits in stream:
                if actual_start != start and int(z) == actual_start:
                    continue
                if int(z) != next(expected, None):
                    raise RuntimeError("SAM2 : indices de propagation inattendus.")
                values = logits.detach().float().cpu().numpy()
                if values.ndim == 4 and values.shape[1] == 1:
                    values = values[:, 0]
                yield PredictionFrame(int(z), tuple(int(i) for i in ids), values.astype(np.float32))
            if next(expected, None) is not None:
                raise RuntimeError("SAM2 : propagation incomplète.")
        finally:
            stream.close()

    def __exit__(self, *exc):
        self.stack.close()
