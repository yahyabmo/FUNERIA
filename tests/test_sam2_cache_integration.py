"""Real SAM2, exact FP32 logits: opt-in with a local checkpoint."""
import os
import numpy as np
import pytest


@pytest.mark.integration
@pytest.mark.parametrize("prefetch", [False, True])
def test_real_shared_features_preserve_independent_tracking(prefetch):
    checkpoint = os.environ.get("FUNERIA_SAM2_CHECKPOINT")
    if not checkpoint:
        pytest.skip("FUNERIA_SAM2_CHECKPOINT absent : cache CUDA non execute")
    import torch
    from funeria.backends.sam2_backend import Sam2Backend
    from funeria.contracts import Prompt
    from funeria.cubes.geometry import CubeFrames
    from funeria.preprocessing import IntensityWindow

    device = os.environ.get("FUNERIA_SAM2_DEVICE", "cuda")
    if not device.startswith("cuda") or not torch.cuda.is_available():
        pytest.skip("Le cache partage necessite CUDA")
    reference = Sam2Backend(checkpoint, os.environ.get(
        "FUNERIA_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
        device=device, prefetch_features=prefetch)
    cached = Sam2Backend("shared", "shared", device=device, predictor=reference.predictor,
                         prefetch_features=prefetch, shared_feature_cache_mb=1024)
    raw = np.zeros((4, 6, 8), np.float32)
    raw[:, 1:4, 2:5] = 180
    raw[2:, 4:, 5:] = 240
    window = IntensityWindow(0, 255)
    calls = []
    original = reference.predictor.forward_image

    def count(image):
        calls.append(tuple(image.shape))
        return original(image)

    reference.predictor.forward_image = count

    def collect(backend):
        frames = CubeFrames(raw, "z", window)
        prompt = Prompt(1, 2, "synthetic", mask=raw[2] == 180)
        out = []
        with backend.reuse_features():
            for mask in (raw[2] == 180, raw[2] == 240):
                prompt = Prompt(1, 2, "synthetic", mask=mask)
                for reverse in (False, True):
                    out.extend(backend.propagate(frames, [prompt], 2, reverse))
            stream = backend.propagate(frames, [prompt], 2, False)
            out.append(next(stream))
            stream.close()
            # Separate source identity despite equal shape, then a different orientation.
            for other in (CubeFrames(raw + 5, "z", window), CubeFrames(raw, "y", window)):
                seed = Prompt(1, 1, "synthetic", mask=other.planes[1] > 60)
                out.extend(backend.propagate(other, [seed], 1, False))
        assert backend._feature_bank is None
        return out

    try:
        torch.manual_seed(0)
        expected = collect(reference)
        baseline_calls = len(calls)
        calls.clear()
        torch.manual_seed(0)
        actual = collect(cached)
        assert len(calls) < baseline_calls
        assert [(f.index, f.object_ids) for f in actual] == [(f.index, f.object_ids) for f in expected]
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a.logits, b.logits)
        assert cached.describe()["shared_feature_cache"]["peak_bytes"] <= 1024 ** 3
        assert cached.describe()["shared_feature_cache"]["hits"] > 0
    finally:
        reference.predictor.forward_image = original
        cached.close()
        reference.close()
