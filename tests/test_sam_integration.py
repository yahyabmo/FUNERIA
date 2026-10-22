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
