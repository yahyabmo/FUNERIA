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
