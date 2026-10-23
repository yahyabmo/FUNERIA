"""VRAIS tests de modèles, opt-in avec checkpoints locaux. Jamais remplacés par toy."""
import os
import pytest
from funeria.io.json_utils import read_document
from funeria.runner import run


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
