"""Tests sautés explicitement si l'extra Hydra n'est pas disponible."""
from pathlib import Path
import pytest


def test_hydra_composes_toy():
    hydra=pytest.importorskip('hydra')
    with hydra.initialize_config_module(config_module='funeria.conf',version_base='1.3'):
        cfg=hydra.compose(config_name='predict',overrides=['backend=toy'])
    assert cfg.backend.name=='toy'


def test_hydra_subprocess(demo,tmp_path):
    pytest.importorskip('hydra')
    import subprocess,sys
    manifest,_=demo
    out=tmp_path/'hydra_run'
    subprocess.run([sys.executable,'-m','funeria.hydra_app',f'manifest={manifest}',
                    f'output_dir={out}',f'hydra.run.dir={tmp_path / "hydra_logs"}'],check=True)
    assert (out/'metrics_3d.json').exists()
