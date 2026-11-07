"""VRAIS tests de modèles, opt-in avec checkpoints locaux. Jamais remplacés par toy."""
import os
import pytest
from funeria.io.json_utils import read_document
from funeria.runner import run


@pytest.mark.integration
def test_real_sam2_cube_rgb_cache_preserves_exact_logits():
    checkpoint = os.environ.get("FUNERIA_SAM2_CHECKPOINT")
    if not checkpoint:
        pytest.skip("FUNERIA_SAM2_CHECKPOINT absent : equivalence RGB SAM2 non executee")
    import numpy as np
    import torch
    from funeria.backends.sam2_backend import Sam2Backend
    from funeria.contracts import Prompt
    from funeria.cubes.geometry import CubeFrames
    from funeria.preprocessing import IntensityWindow

    class UncachedFrames(CubeFrames):
        def __getitem__(self, index):
            return self.window.rgb(self.planes[index])

    raw = np.zeros((3, 6, 8), np.uint16)
    raw[:, 1:5, 2:7] = 100
    window = IntensityWindow(0, 100)
    backend = Sam2Backend(checkpoint, os.environ.get(
        "FUNERIA_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
        device=os.environ.get("FUNERIA_SAM2_DEVICE", "cuda"), precision="float32")
    try:
        for axis in ("z", "y", "x"):
            cached = CubeFrames(raw, axis, window)
            uncached = UncachedFrames(raw, axis, window)
            anchor = len(cached) // 2
            prompt = Prompt(1, anchor, "synthetic_mask", mask=cached.planes[anchor] > 60)
            for reverse in (False, True):
                torch.manual_seed(0)
                reference = list(backend.propagate(uncached, [prompt], anchor, reverse))
                torch.manual_seed(0)
                actual = list(backend.propagate(cached, [prompt], anchor, reverse))
                assert [(f.index, f.object_ids) for f in actual] == [
                    (f.index, f.object_ids) for f in reference]
                for expected, observed in zip(reference, actual):
                    np.testing.assert_array_equal(observed.logits, expected.logits)
    finally:
        backend.close()


@pytest.mark.integration
def test_real_sam2_interactive_late_object_and_correction():
    checkpoint = os.environ.get("FUNERIA_SAM2_CHECKPOINT")
    if not checkpoint:
        pytest.skip("FUNERIA_SAM2_CHECKPOINT absent : session interactive non exécutée")
    from dataclasses import replace
    import numpy as np
    from funeria.backends.sam2_backend import Sam2Backend
    from funeria.contracts import Prompt
    class Frames:
        shape = (3, 12, 16)
        def __len__(self): return 3
        def __getitem__(self, index):
            raw = np.zeros((12, 16, 3), np.uint8)
            raw[2:7, 2:7] = 180
            if index == 2:
                raw[7:11, 10:15] = 240
            return raw
    backend = Sam2Backend(checkpoint, os.environ.get("FUNERIA_SAM2_CONFIG",
        "configs/sam2.1/sam2.1_hiera_b+.yaml"), device=os.environ.get("FUNERIA_SAM2_DEVICE", "cuda"))
    prompt = Prompt(7, 0, "synthetic", box=np.array([2, 2, 6, 6], np.float32))
    try:
        with backend.session(Frames()) as session:
            session.add(prompt)
            before = list(session.segment(0, 1))
            assert all(f.object_ids == (7,) for f in before)
            session.add(replace(prompt, object_id=23, z=2, box=np.array([10, 7, 14, 10], np.float32)))
            session.add(replace(prompt, z=2, action="correct"))
            after = list(session.segment(2, 2))
            assert after[0].object_ids == (7, 23)
            assert after[0].logits.shape == (2, 12, 16)
            assert np.isfinite(after[0].logits).all()
        with backend.session(Frames()) as session:
            session.add(replace(prompt, z=2))
            assert [f.index for f in session.segment(2, 1, reverse=True)] == [2, 1]
            session.add(replace(prompt, action="correct"))
            assert [f.index for f in session.segment(0, 0, reverse=True)] == [0]
    finally:
        backend.close()


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["forward", "reverse", "session", "early_close", "repeat"])
def test_real_sam2_prefetch_preserves_exact_logits(mode):
    checkpoint = os.environ.get("FUNERIA_SAM2_CHECKPOINT")
    if not checkpoint:
        pytest.skip("FUNERIA_SAM2_CHECKPOINT absent : equivalence CUDA non executee")
    import numpy as np
    import torch
    from dataclasses import replace
    from funeria.backends.sam2_backend import Sam2Backend
    from funeria.contracts import Prompt

    device = os.environ.get("FUNERIA_SAM2_DEVICE", "cuda")
    if not device.startswith("cuda") or not torch.cuda.is_available():
        pytest.skip("Le pre-encodage SAM2 requiert CUDA")

    class Frames:
        shape = (4, 24, 32)
        def __len__(self): return self.shape[0]
        def __getitem__(self, index):
            image = np.zeros((24, 32, 3), np.uint8)
            image[3:12, 4+index:16+index] = 180
            image[15:22, 21:30] = 240
            return image

    baseline = Sam2Backend(checkpoint, os.environ.get(
        "FUNERIA_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_b+.yaml"), device=device)
    accelerated = Sam2Backend(checkpoint, "shared", device=device,
                              prefetch_features=True, predictor=baseline.predictor)
    anchor = 2 if mode == "reverse" else 0
    first = Prompt(7, anchor, "synthetic", points=np.array([[8, 6]], np.float32),
                   labels=np.array([1]))
    second = Prompt(23, anchor, "synthetic", points=np.array([[25, 18]], np.float32),
                    labels=np.array([1]))

    def collect(backend):
        torch.manual_seed(0)
        if mode == "early_close":
            stream = backend.propagate(Frames(), [first, second], anchor, False)
            try:
                return [next(stream)]
            finally:
                stream.close()
        if mode == "repeat":
            frames = list(backend.propagate(Frames(), [first, second], anchor, False))
            frames.extend(backend.propagate(Frames(), [first, second], anchor, False))
            return frames
        if mode != "session":
            return list(backend.propagate(Frames(), [first, second], anchor, mode == "reverse"))
        with backend.session(Frames()) as session:
            session.add(first)
            frames = list(session.segment(0, 1))
            session.add(replace(second, z=2))
            session.add(replace(first, z=2, action="correct"))
            frames.extend(session.segment(2, 3))
            frames.extend(session.segment(1, 0, reverse=True))
            return frames

    try:
        reference, candidate = collect(baseline), collect(accelerated)
        assert [(frame.index, frame.object_ids) for frame in candidate] == [
            (frame.index, frame.object_ids) for frame in reference]
        for expected, actual in zip(reference, candidate):
            assert actual.logits.dtype == np.float32
            np.testing.assert_array_equal(actual.logits, expected.logits)
    finally:
        accelerated.close()
        baseline.close()


@pytest.mark.integration
def test_real_sam2_temporal_runner(temporal_scene):
    checkpoint = os.environ.get("FUNERIA_SAM2_CHECKPOINT")
    if not checkpoint:
        pytest.skip("FUNERIA_SAM2_CHECKPOINT absent : protocole multi-Z non exécuté")
    import numpy as np
    import yaml
    root, cfg, manifest, _ = temporal_scene
    manifest["crop"]["z"] = [1, 5]
    (root / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    cfg["backend"] = {"name": "sam2", "checkpoint": checkpoint,
                      "model_config": os.environ.get("FUNERIA_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
                      "device": os.environ.get("FUNERIA_SAM2_DEVICE", "cuda")}
    cfg["protocol"].update(oracle=True, corrections="periodic", budget=1, period=1,
                           holdout_z=[3], cycle_distance=1, cycle_stride=1, cycle_max_pairs=1)
    destination = run(cfg)
    assert read_document(destination / "run_status.json")["status"] == "completed"
    assert read_document(destination / "metrics_3d.json")["primary_subset"] == "holdout"
    summary = read_document(destination / "protocol_summary.json")
    assert summary["requested_corrections"] == summary["applied_boxes"] == 1
    meta = read_document(destination / "predictions/metadata.json")
    assert meta["object_ids"] == [7, 23] and meta["shape_zyx"] == [4, 12, 15]
    assert np.load(destination / "predictions/object_masks.npy").shape == (2, 4, 12, 15)
    assert (destination / "cycle_consistency.csv").is_file()


@pytest.mark.integration
@pytest.mark.parametrize('model', ['sam2','sam3'])
def test_real_checkpoint(model,demo):
    key='FUNERIA_SAM2_CHECKPOINT' if model=='sam2' else 'FUNERIA_SAM3_CHECKPOINT'
    checkpoint=os.environ.get(key)
    if not checkpoint:
        pytest.skip(f'{key} absent : réseau réel non exécuté')
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    _,cfg=demo
    cfg['backend']=read_document(root / f'configs/{model}.yaml')['backend']
    cfg['backend']['checkpoint']=checkpoint
    if model=='sam2':
        cfg['backend']['device']=os.environ.get('FUNERIA_SAM2_DEVICE','cuda')
        cfg['backend']['model_config']=os.environ.get('FUNERIA_SAM2_CONFIG',cfg['backend']['model_config'])
    out=run(cfg)
    assert read_document(out/'run_status.json')['status']=='completed'


@pytest.mark.integration
def test_real_sam2_automatic_checkpoint(demo):
    checkpoint = os.environ.get("FUNERIA_SAM2_CHECKPOINT")
    if not checkpoint:
        pytest.skip("FUNERIA_SAM2_CHECKPOINT absent : SAM2 image réel non exécuté")
    from pathlib import Path
    import numpy as np
    from funeria.automatic import run as run_automatic
    root = Path(__file__).resolve().parents[1]
    manifest, guided_cfg = demo
    cfg = read_document(root / "configs/sam2_automatic_640.yaml")
    cfg.update(manifest=str(manifest), output_dir=guided_cfg["output_dir"])
    cfg["backend"].update(checkpoint=checkpoint, grid_stride=8, max_area_ratio=1.0,
                          device=os.environ.get("FUNERIA_SAM2_DEVICE", "cuda"),
                          model_config=os.environ.get("FUNERIA_SAM2_CONFIG",
                                                      cfg["backend"]["model_config"]))
    cfg["z_bounds"] = [7, 10]
    out = run_automatic(cfg)
    assert read_document(out / "run_status.json")["status"] == "completed"
    assert np.load(out / "predictions/union.npy").shape == (3, 56, 84)
    assert read_document(out / "predictions/metadata.json")["tracked_instances"] is False


@pytest.mark.integration
def test_real_sam2_cube_shared_model_and_three_axes(tmp_path, monkeypatch):
    checkpoint = os.environ.get("FUNERIA_SAM2_CHECKPOINT")
    if not checkpoint:
        pytest.skip("FUNERIA_SAM2_CHECKPOINT absent : mémoire SAM2 réelle non exécutée")
    from pathlib import Path
    import numpy as np
    from funeria.cubes.explorer import CubeExplorer
    from funeria.cubes.geometry import CubeOptions
    from funeria.cubes.memory import ObjectMemory
    from funeria.cubes.sam2 import CubeSam2
    from funeria.geometry import Crop
    from funeria.preprocessing import IntensityWindow
    root = Path(__file__).resolve().parents[1]
    settings = read_document(root / "configs/sam2.yaml")["backend"]
    settings.update(checkpoint=checkpoint, device=os.environ.get("FUNERIA_SAM2_DEVICE", "cuda"))
    settings["model_config"] = os.environ.get("FUNERIA_SAM2_CONFIG", settings["model_config"])
    backend = CubeSam2(settings, {"grid_stride": 8, "points_per_batch": 2,
                                 "foreground_threshold": 60, "max_area_ratio": 1,
                                 "pred_iou_thresh": 0, "min_area": 1})
    raw = np.zeros((3, 16, 20), np.float32)
    raw[:, 3:13, 4:16] = 100
    window = IntensityWindow(0, 100)
    calls = []
    original = backend.video.propagate

    def inspect(frames, *args):
        calls.append(frames.shape)
        yield from original(frames, *args)

    monkeypatch.setattr(backend.video, "propagate", inspect)
    try:
        assert backend.discovery.predictor.model is backend.video.predictor
        proposals = list(backend.proposals(window.rgb(raw[1]), raw[1]))
        assert all(mask.shape == raw.shape[1:] for mask, _ in proposals)
        region = Crop((0, 3), (0, 16), (0, 20))
        with ObjectMemory(tmp_path / "predictions", region, CubeOptions()) as memory:
            explorer = CubeExplorer(memory, backend, window, CubeOptions(), 60)
            candidate = explorer._candidate(raw, "z", 1, raw[1] > 60)
            assert candidate.shape == raw.shape and candidate.dtype == bool
        assert set(calls) == {(3, 16, 20), (16, 3, 20), (20, 3, 16)}
    finally:
        backend.close()
