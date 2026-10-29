from pathlib import Path
import os
import subprocess
import sys
import pytest
import yaml
from funeria.experiments.config import normalize
from funeria.experiments.preparation import prepare_case
from funeria.io.json_utils import read_document


def config(root, engine):
    (root / "engine.yaml").write_text(yaml.safe_dump(engine), encoding="utf-8")
    return normalize({"source": {"manifest": "manifest.yaml"}, "engine_config": "engine.yaml",
        "region": {"mode": "bounds", "z_bounds": [1, 8], "y": [2, 14], "x": [3, 18]},
        "objects": {"mode": "gt_points", "count": None, "min_area": 1, "selection": "largest"},
        "protocol": {"enabled": True, "oracle": True, "persistent_instances": True,
                     "initialization": "per_object_max", "holdout_z": [3, 6]},
        "evaluation": {"mode": "foreground"}, "action": "prepare"})


@pytest.mark.parametrize("mode,ids,zs", [
    ("first", [7], [1]), ("representative", [23], [4]), ("per_object_max", [7, 23], [1, 4])])
def test_oracle_initialization_across_z_and_fixed_holdout(temporal_scene, mode, ids, zs):
    root, engine, _, _ = temporal_scene
    cfg = config(root, engine)
    cfg["protocol"]["initialization"] = mode
    dest = root / "prepared"
    prepare_case(cfg, root, dest)
    prompts = read_document(dest / "inputs/prompts.json")["objects"]
    assert sorted(p["object_id"] for p in prompts) == ids
    assert sorted(p["z"] for p in prompts) == zs
    assert all(p["origin"] == "simulated_from_gt" for p in prompts)
    assert read_document(dest / "inputs/manifest.yaml")["annotation"]["task"] == "foreground"


def test_multi_strategy_cli_campaign_and_seed_aggregates(temporal_scene):
    root, engine, _, _ = temporal_scene
    cfg = config(root, engine)
    cfg.update(action="run", sweep={"protocol.corrections": ["random", "adaptive_area"], "protocol.seed": [0, 1]})
    cfg["protocol"].update(corrections="random", budget=2, period=1)
    path = root / "campaign.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    result = subprocess.run([sys.executable, "-m", "funeria.experiment", "--config", str(path)],
                            cwd=root, env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    folder = next((root / "runs/experiments").iterdir())
    rows = read_document(folder / "summary.json")["runs"]
    assert len(rows) == 4 and all(r["status"] == "completed" for r in rows)
    assert all(r["requested_corrections"] == 2 and r["primary_subset"] == "holdout" for r in rows)
    assert len({r["comparison_key"] for r in rows}) == 1
    groups = read_document(folder / "aggregates.json")["groups"]
    assert len(groups) == 2 and all(g["seeds"] == [0, 1] for g in groups)


def test_oracle_requires_declared_instances_and_manual_requires_no_gt(temporal_scene):
    root, engine, _, _ = temporal_scene
    cfg = config(root, engine)
    cfg["protocol"]["persistent_instances"] = False
    with pytest.raises(ValueError, match="persistent_instances"):
        normalize(cfg)
    cfg["protocol"].update(initialization="existing", oracle=False)
    with pytest.raises(ValueError, match="oracle"):
        prepare_case(cfg, root, root / "bad")
