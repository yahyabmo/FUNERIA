from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys
import numpy as np
import pytest
import yaml
from funeria.experiments.campaign import run_campaign
from funeria.experiments.config import load_config, normalize
from funeria.experiments.engine import native_config
from funeria.experiments.preparation import prepare_case
from funeria.experiments.variants import expand
from funeria.guided_demo import prepare
from funeria.io.json_utils import read_document
from funeria.io.manifest import load_episode
from funeria.prompts import load_prompts
from funeria.runner import run

ROOT = Path(__file__).resolve().parents[2]


def configuration(scene, workflow):
    root, _, manifest, _ = scene
    engine = read_document(root / "engine.yaml")
    engine.update(manifest=str(root / "manifest.yaml"), output_dir="old_output")
    engine["prediction"]["max_frames"] = 100
    if workflow in ("rapid", "cubes", "automatic"):
        engine.pop("prediction")
        engine.pop("tracking")
        engine["backend"] = {"name": "sam2", "checkpoint": "unused.pt"}
        if workflow == "automatic":
            engine["backend"]["name"] = "sam2_automatic"
            engine.update(max_frames=100, z_bounds=[42, 58])
        else:
            engine.update(crop=manifest["crop"], discovery={"foreground_threshold": 60.0},
                          export_tiff=False)
            if workflow == "rapid":
                engine["schedule"] = {"anchors": [40, 52], "max_new_per_anchor": 2, "max_objects": 4}
            else:
                engine["cubes"] = {"size": [16, 24, 32], "overlap": [4, 8, 8],
                                   "initialization": "first_z_layer", "max_cubes": 64}
    path = root / f"{workflow}.yaml"
    path.write_text(yaml.safe_dump(engine))
    data = {"workflow": workflow, "engine_config": str(path), "action": "prepare",
            "output": {"root": str(root / "runs")}}
    if workflow == "guided_masks":
        data["mask_supports"] = {"z": [40, 52], "min_area": 2, "max_objects": 16}
    return normalize(data), engine


@pytest.mark.parametrize("workflow", ["prediction", "rapid", "cubes", "automatic"])
def test_native_configuration_preserves_all_engine_parameters(scene, workflow):
    root = scene[0]
    cfg, original = configuration(scene, workflow)
    engine, _, _, document = native_config(cfg, root, root / "case")
    expected = deepcopy(original)
    expected["output_dir"] = str(root / "case/run")
    if expected["backend"].get("checkpoint"):
        expected["backend"]["checkpoint"] = str(root / expected["backend"]["checkpoint"])
    assert engine == expected
    assert document is None


@pytest.mark.parametrize("workflow", ["prediction", "guided_masks", "rapid", "cubes", "automatic"])
def test_plan_reads_no_pixels_and_does_not_launch_any_model(scene, monkeypatch, workflow):
    cfg, _ = configuration(scene, workflow)
    cfg["action"] = "plan"
    def forbidden(*args, **kwargs):
        raise AssertionError("Pixel read or inference attempted by plan")
    monkeypatch.setattr("funeria.io.tiff.TiffVolume.__init__", forbidden)
    monkeypatch.setattr("funeria.experiments.campaign.run_inference", forbidden)
    destination = run_campaign(expand(cfg), scene[0])
    assert destination.name.startswith(workflow + "_")
    case = destination / "000_case_000"
    plan = read_document(case / "plan.json")
    assert plan["workflow"] == workflow
    assert not (case / "inputs").exists()
    assert not (case / "run").exists()
    if workflow == "cubes":
        assert plan["spatial_cubes"] == 18
        assert plan["total_visits"] == 27


def test_guided_mask_preparation_matches_legacy_and_supports_xy_selection(scene):
    root = scene[0]
    cfg, original = configuration(scene, "guided_masks")
    old = prepare(root / "manifest.yaml", original, root / "old", (40, 60), (40, 52), 2, 16)
    case = root / "case"
    prepare_case(cfg, root, case)
    new = case / "inputs/config.yaml"
    old_config, new_config = read_document(old), read_document(new)
    assert {k: v for k, v in old_config.items() if k not in ("manifest", "output_dir")} == {
        k: v for k, v in new_config.items() if k not in ("manifest", "output_dir")}
    old_prompts = load_prompts(load_episode(old_config["manifest"]), scheduled=True)
    new_prompts = load_prompts(load_episode(new_config["manifest"]), scheduled=True)
    assert [(p.object_id, p.z, p.origin) for p in new_prompts] == [
        (p.object_id, p.z, p.origin) for p in old_prompts]
    for old_prompt, new_prompt in zip(old_prompts, new_prompts):
        np.testing.assert_array_equal(old_prompt.mask, new_prompt.mask)
    cfg["region"]["y"], cfg["region"]["x"] = [0, 16], [0, 16]
    prepare_case(cfg, root, root / "cropped")
    selected = read_document(root / "cropped/inputs/preparation.json")
    assert selected["initial_ids"] == [1]
    assert selected["crop"]["shape_zyx"] == [20, 16, 16]


@pytest.mark.parametrize("workflow", ["prediction", "guided_masks"])
def test_real_cpu_cli_matches_legacy_masks_and_generates_html(scene, workflow):
    pytest.importorskip("matplotlib")
    root = scene[0]
    cfg, original = configuration(scene, workflow)
    if workflow == "guided_masks":
        old_cfg = read_document(prepare(root / "manifest.yaml", original, root / "legacy_inputs",
                                       (40, 60), (40, 52), 2, 16))
    else:
        old_cfg = original
    old_cfg["output_dir"] = str(root / "legacy_run")
    old_run = run(old_cfg)
    cfg.update(action="run", report={"enabled": True, "interactive": True, "slices": 2})
    cfg["output"]["name"] = "unified"
    path = root / "experiment.yaml"
    path.write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run([sys.executable, "-m", "funeria.experiment", "--config", str(path)],
                            cwd=root, env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    campaign = root / "runs/unified"
    new_run = campaign / "000_case_000/run"
    for name in ("union.npy", "instances.npy", "object_masks.npy"):
        np.testing.assert_array_equal(np.load(old_run / "predictions" / name),
                                      np.load(new_run / "predictions" / name))
    assert read_document(old_run / "metrics_3d.json") == read_document(new_run / "metrics_3d.json")
    assert (campaign / "report/index.html").is_file()
    assert (campaign / "report/run_000/viewer.html").is_file()


def test_inheritance_relative_to_profile_and_overrides_share_existing_sweeps(tmp_path):
    parent = tmp_path / "base.yaml"
    parent.write_text(yaml.safe_dump({"workflow": "rapid", "engine_config": "configs/native.yaml",
                                     "engine_overrides": {"schedule": {"max_objects": 8}}}))
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    child = profiles / "child.yaml"
    child.write_text("extends: ../base.yaml\nengine_overrides:\n  schedule:\n    max_new_per_anchor: 2\n")
    cfg = load_config(child)
    assert cfg["engine_config"] == "configs/native.yaml"
    assert cfg["engine_overrides"]["schedule"] == {"max_objects": 8, "max_new_per_anchor": 2}
    variants = expand(cfg, ["engine_overrides.schedule.max_objects=12"],
                      ["engine_overrides.schedule.max_new_per_anchor=2,4"])
    assert [c["engine_overrides"]["schedule"] for _, c in variants] == [
        {"max_objects": 12, "max_new_per_anchor": 2}, {"max_objects": 12, "max_new_per_anchor": 4}]
    parent.write_text("extends: profiles/child.yaml\n")
    with pytest.raises(ValueError, match="cyclique"):
        load_config(child)
    parent.write_text("extends: [one.yaml, two.yaml]\n")
    with pytest.raises(ValueError, match="extends"):
        load_config(parent)


@pytest.mark.parametrize("update", [
    {"workflow": "misspelled"},
    {"workflow": "rapid", "engine_overrides": [],},
    {"workflow": "rapid", "objects": {"count": 2}},
    {"workflow": "rapid", "source": {"mask": "labels.tif"}},
    {"workflow": "automatic", "report": {"interactive": True}},
    {"workflow": "guided_masks", "mask_supports": {"z": []}},
    {"workflow": "guided_masks", "mask_supports": {"z": [4, 2]}},
    {"workflow": "rapid", "report": {"slices": 20}},
    {"workflow": "rapid", "region": {"depth": 12}},
    {"workflow": "rapid", "region": {"anchor_z": 52}},
    {"workflow": "guided_masks", "mask_supports": {"z": [1], "max_objects": 0}},
    {"workflow": "prediction", "mask_supports": {"z": [1]}},
])
def test_invalid_workflow_settings_are_not_silently_ignored(update):
    with pytest.raises(ValueError):
        normalize({"engine_config": "engine.yaml", **update})


def test_report_failure_does_not_relabel_completed_inference(scene, monkeypatch):
    pytest.importorskip("matplotlib")
    root, cfg, *_ = scene
    cfg.update(action="run", report={"enabled": True, "interactive": False, "slices": 1})
    cfg["output"]["name"] = "report_failure"
    def failed_report(*args, **kwargs):
        raise RuntimeError("report failed explicitly")
    monkeypatch.setattr("funeria.reports.build.build_report", failed_report)
    monkeypatch.setattr("funeria.experiments.campaign.run_inference",
                        lambda directory, cwd: run(read_document(directory / "inputs/predict.yaml")))
    with pytest.raises(RuntimeError, match="report failed"):
        run_campaign(expand(cfg), root)
    destination = root / "runs/report_failure"
    assert read_document(destination / "campaign_status.json")["status"] == "completed"
    assert read_document(destination / "000_case_000/run/run_status.json")["status"] == "completed"
    assert not (destination / ".campaign.lock").exists()


@pytest.mark.parametrize("workflow,module", [
    ("prediction", "predict"), ("guided_masks", "predict"),
    ("cubes", "cube_discovery"), ("rapid", "rapid_discovery"), ("automatic", "automatic"),
])
def test_subprocess_dispatch_uses_the_original_engine_and_same_interpreter(scene, monkeypatch, workflow, module):
    from funeria.experiments.execution import run_inference
    root = scene[0]
    cfg, _ = configuration(scene, workflow)
    case = root / "dispatch"
    prepare_case(cfg, root, case)
    captured = []
    class Process:
        stdout = []
        def __init__(self, command, **kwargs):
            captured.append((command, kwargs))
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def wait(self):
            return 0
    monkeypatch.setattr("funeria.experiments.execution.subprocess.Popen", Process)
    run_inference(case, root)
    assert captured[0][0] == [sys.executable, "-u", "-m", f"funeria.{module}",
                              "--config", str(case / "inputs/config.yaml")]
    assert captured[0][1]["cwd"] == root


def test_profile_list_and_positional_launch_need_no_new_dispatcher(scene, monkeypatch, capsys):
    from funeria import experiment
    root, cfg, *_ = scene
    profiles = root / "configs/experiments"
    profiles.mkdir(parents=True)
    (profiles / "sample.yaml").write_text(yaml.safe_dump(cfg))
    (profiles / "_common.yaml").write_text("{}")
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["experiment", "--list"])
    experiment.main()
    output = capsys.readouterr().out
    assert "sample" in output and "_common" not in output
    assert not (root / "runs").exists()
    monkeypatch.setattr(sys, "argv", ["experiment", "sample", "--plan"])
    experiment.main()
    status = read_document(next((root / "runs").glob("*/summary.json")))
    assert status["runs"][0]["status"] == "planned"
    monkeypatch.setattr(sys, "argv", ["experiment", "unknown"])
    with pytest.raises(SystemExit):
        experiment.main()
