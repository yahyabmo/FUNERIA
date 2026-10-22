from pathlib import Path
from copy import deepcopy
import json
import os
import subprocess
import sys
import pytest
import yaml
from funeria.experiments.campaign import run_campaign
from funeria.experiments.variants import expand
from funeria.io.json_utils import read_document

PACKAGE_ROOT=Path(__file__).resolve().parents[2]
SOURCE=PACKAGE_ROOT/"src"


def _cli(root, cfg, extra):
    file=root/"experiment.yaml"
    file.write_text(yaml.safe_dump(cfg),encoding="utf-8")
    env=dict(os.environ)
    env["PYTHONPATH"]=str(SOURCE)+os.pathsep+env.get("PYTHONPATH","")
    return subprocess.run([sys.executable,"-m","funeria.experiment","--config",str(file),*extra],
        cwd=root,env=env,text=True,capture_output=True,timeout=120)


def test_six_real_cpu_runs_from_cli(scene):
    root,cfg,*_=scene
    cfg["action"]="run"
    result=_cli(root,cfg,["--sweep","region.depth=4,12,80","objects.count=4,12"])
    assert result.returncode==0, result.stdout+result.stderr
    paths=list((root/"runs").glob("*/summary.json"))
    assert len(paths)==1
    rows=read_document(paths[0])["runs"]
    assert len(rows)==6 and all(r["status"]=="completed" for r in rows)
    assert [r["shape_zyx"][0] for r in rows]==[4,4,12,12,80,80]
    assert [r["object_count"] for r in rows]==[4,12,4,12,4,12]
    assert all(r["query_dice"]==1.0 for r in rows)
    assert len({r["prompt_signature"] for r in rows})==2
    for row in rows:
        assert (Path(row["directory"])/"run/predictions/instances.tif").exists()
        assert (Path(row["directory"])/"inference.log").exists()


def test_failed_case_is_preserved_continue_and_nonzero_exit(scene):
    root,cfg,*_=scene
    cfg["action"]="prepare"
    cfg["continue_on_error"]=True
    cfg["cases"]=[{"name":"bad","overrides":{"region.center_z":1,"region.depth":80}},
                  {"name":"good","overrides":{"region.depth":4}}]
    result=_cli(root,cfg,[])
    assert result.returncode==1
    paths=list((root/"runs").glob("*/summary.json"))
    rows=read_document(paths[0])["runs"]
    assert [r["status"] for r in rows]==["failed","prepared"]
    assert (Path(rows[0]["directory"])/"error.txt").exists()


def test_prepare_and_plan_never_launch_runner(scene,monkeypatch):
    root,cfg,*_=scene
    def fail(*args):
        raise AssertionError("Ne doit pas lancer l'inférence")
    monkeypatch.setattr("funeria.experiments.campaign.run_inference",fail)
    for mode in ("prepare","plan"):
        cfg["action"]=mode
        directory=run_campaign(expand(cfg),root)
        rows=read_document(directory/"summary.json")["runs"]
        assert rows[0]["status"] in ("prepared","planned")
        assert not (Path(rows[0]["directory"])/"run").exists()


def test_no_overwrite_sources_or_named_campaign(scene):
    root,cfg,*_=scene
    before={p.name:p.read_bytes() for p in root.glob("*.*")}
    cfg["output"]["name"]="fixed"
    run_campaign(expand(cfg),root)
    with pytest.raises(FileExistsError):
        run_campaign(expand(cfg),root)
    assert all((root/name).read_bytes()==value for name,value in before.items())


def test_plan_flag_has_priority_over_cases(scene):
    root,cfg,*_=scene
    cfg["cases"]=[{"name":"try_run","overrides":{"action":"run"}}]
    cfg["engine_overrides"]={"backend":{"name":"sam2","checkpoint":"nonexistent.pt"}}
    result=_cli(root,cfg,["--plan"])
    assert result.returncode==0, result.stderr
    summary=read_document(next((root/"runs").glob("*/summary.json")))
    assert summary["runs"][0]["status"]=="planned"


def test_from_src_namespace_cli(scene):
    root,cfg,*_=scene
    file=root/"experiment.yaml"
    file.write_text(yaml.safe_dump(cfg))
    env=dict(os.environ)
    env["PYTHONPATH"]=str(PACKAGE_ROOT)+os.pathsep+str(SOURCE)+os.pathsep+env.get("PYTHONPATH","")
    # Appel identique à celui du dépôt utilisateur, avec moteur réel toy dans un sous-processus.
    result=subprocess.run([sys.executable,"-m","src.funeria.experiment","--config",str(file),
                           "--set","action=run","region.depth=4"],cwd=root,env=env,
                          text=True,capture_output=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
