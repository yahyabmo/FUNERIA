"""Test facultatif de l'entrée Hydra réelle, pas un double de test."""
from pathlib import Path
import importlib.util
import os
import subprocess
import sys
import pytest
import yaml


@pytest.mark.skipif(importlib.util.find_spec("hydra") is None, reason="Hydra absent : entrée Hydra non exécutée.")
def test_hydra_multirun_uses_same_service(scene):
    root, cfg, *_ = scene
    cfg["action"] = "prepare"
    cfg["hydra"] = {"job": {"chdir": False}, "sweep": {"dir": str(root/"hydra_runs"), "subdir": "${hydra.job.num}"}}
    (root/"configs").mkdir()
    (root/"configs/experiment.yaml").write_text(yaml.safe_dump(cfg))
    package_root=Path(__file__).resolve().parents[2]
    env=dict(os.environ)
    env["PYTHONPATH"]=str(package_root/"src")+os.pathsep+env.get("PYTHONPATH","")
    result=subprocess.run([sys.executable,"-m","funeria.hydra_experiment","-m","region.depth=4,12",
                           "objects.count=4"],cwd=root,env=env,text=True,capture_output=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert len(list((root/"hydra_runs").glob("*/summary.json")))==2
