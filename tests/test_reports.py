from pathlib import Path
import os
import subprocess
import sys
import numpy as np
import pytest
import tifffile
import yaml
pytest.importorskip("matplotlib")
from funeria.analytics import analyze
from funeria.io.json_utils import read_document, write_json
from funeria.reports.build import build_report
from funeria.reports.data import collect, preview_indices, resolve_source
from funeria.reports.previews import error_colors
from funeria.runner import run


def test_campaign_report_links_primary_and_failed_cases(temporal_scene):
    root, cfg, _, _ = temporal_scene
    campaign = root / "campaign"
    child = campaign / "000_case"
    cfg["output_dir"] = str(child / "run")
    cfg["protocol"]["holdout_z"] = [3, 6]
    destination = run(cfg)
    write_json(campaign / "campaign_status.json", {"status": "completed_with_errors"})
    write_json(campaign / "summary.json", {"runs": [
        {"name": "<script>alert(1)</script>", "directory": str(child), "status": "completed", "comparison_key": "a"},
        {"name": "failed", "directory": str(campaign / "001_failed"), "status": "failed",
         "error": "Poids absents <test>"}]})
    report = build_report(campaign, root / "report", slices=2)
    html = report.read_text()
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "run_000/index.html" in html and "run_001/index.html" in html
    assert "TOY" in html and "holdout" in html
    assert (report.parent / "campaign.png").is_file()
    detail = (report.parent / "run_000/index.html").read_text()
    for expected in ("Qualité primaire — holdout", "ASSD", "Cohérence", "Napari", "0."):
        assert expected in detail
    assert "&lt;test&gt;" in (report.parent / "run_001/index.html").read_text()
    assert len(list((report.parent / "run_000").glob("slice_z*.png"))) == 2
    results, _ = collect(campaign)
    assert set(preview_indices(results[0], 2)) <= {3, 6}
    assert read_document(destination / "run_status.json")["status"] == "completed"
    assert read_document(report.parent / "report_status.json")["status"] == "completed"


def test_run_report_does_not_change_sources_and_legacy_analytics(demo, tmp_path):
    _, cfg = demo
    destination = run(cfg)
    before = {p: p.read_bytes() for p in destination.rglob("*") if p.is_file()}
    report = build_report(destination, tmp_path / "report", slices=1)
    assert report.is_file()
    assert all(p.read_bytes() == content for p, content in before.items())
    assert (report.parent / "scores.png").is_file()
    assert len(list(report.parent.glob("slice_z*.png"))) == 1
    analyze(destination, tmp_path / "legacy")
    assert (tmp_path / "legacy/coherence.csv").is_file()
    with pytest.raises(FileExistsError):
        build_report(destination, tmp_path / "report")


def test_interactive_guided_report_labels_oracle_and_preserves_native_id_codes(temporal_scene):
    import json
    import re
    from PIL import Image
    root, cfg, _, _ = temporal_scene
    cfg["protocol"]["oracle"] = True
    destination = run(cfg)
    report = build_report(destination, root / "interactive", slices=2, interactive=True)
    html = report.read_text()
    assert "GUIDE PAR ANNOTATIONS (ORACLE)" in html
    viewer = (report.parent / "viewer.html").read_text()
    assert "Isoler un ID" in viewer and "pas une detection autonome" in viewer
    payload = re.search(r'id="viewer-data">(.*?)</script>', viewer)
    assert payload is not None
    data = json.loads(payload.group(1))
    labels = np.load(destination / "predictions/instances.npy")
    lookup = np.asarray([0, *data["objectIds"]], np.uint32)
    assert set(data["objectIds"]) == set(read_document(destination / "predictions/metadata.json")["object_ids"])
    assert len(data["frames"]) == len(labels)
    for local, frame in enumerate(data["frames"]):
        with Image.open(report.parent / frame["labels"]) as image:
            codes = np.asarray(image).astype(np.uint32)
            decoded = codes[..., 0] * 65536 + codes[..., 1] * 256 + codes[..., 2]
            np.testing.assert_array_equal(lookup[decoded], labels[local])


def test_interactive_is_incompatible_with_metrics_only(demo, tmp_path):
    _, cfg = demo
    destination = run(cfg)
    with pytest.raises(ValueError, match="incompatibles"):
        build_report(destination, tmp_path / "invalid", interactive=True, metrics_only=True)
    assert not (tmp_path / "invalid").exists()


def test_no_annotation_report_never_invents_quality(demo, tmp_path):
    manifest, cfg = demo
    document = read_document(manifest)
    document["annotation"] = None
    manifest.write_text(yaml.safe_dump(document))
    destination = run(cfg)
    report = build_report(destination, tmp_path / "report", slices=1)
    html = report.read_text()
    assert "qualité est inconnue" in html and "N/D" in html
    assert not (report.parent / "scores.png").exists()
    assert len(list(report.parent.glob("slice_z*.png"))) == 1


def test_missing_tiff_is_explicit_metrics_only_still_works(demo, tmp_path):
    manifest, cfg = demo
    destination = run(cfg)
    (manifest.parent / "volume.tif").unlink()
    with pytest.raises(FileNotFoundError):
        build_report(destination, tmp_path / "bad")
    assert read_document(tmp_path / "bad/report_status.json")["status"] == "failed"
    report = build_report(destination, tmp_path / "metadata", metrics_only=True)
    assert "TIFF et masques non ouverts" in report.read_text()
    assert not list(report.parent.glob("slice_z*.png"))


def test_changed_annotations_cannot_be_presented_as_archived_scores(temporal_scene):
    root, cfg, _, labels = temporal_scene
    destination = run(cfg)
    labels[:] = 0
    tifffile.imwrite(root / "labels.tif", labels, photometric="minisblack", metadata={"axes": "ZYX"})
    with pytest.raises(ValueError, match="pixels actuels"):
        build_report(destination, root / "report")


def test_partial_validity_and_prompted_mapping(temporal_scene):
    root, cfg, manifest, labels = temporal_scene
    # Masquer un objet, sans le transformer en FN dans les aperçus.
    valid = np.ones_like(labels, np.uint8)
    valid[:, 9:12, 11:15] = 0
    tifffile.imwrite(root / "valid.tif", valid, photometric="minisblack", metadata={"axes": "ZYX"})
    manifest["annotation"].update(exhaustive=False, validity={
        "path": "valid.tif", "axes": "ZYX", "shape_zyx": list(labels.shape)})
    (root / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    destination = run(cfg)
    assert build_report(destination, root / "report", slices=2).is_file()
    colors = error_colors(np.array([[True, True, False, True]]),
                          np.array([[True, False, True, False]]),
                          np.array([[True, True, True, False]]))
    np.testing.assert_allclose(colors[0, 0], (.12, .75, .35, .85))
    np.testing.assert_allclose(colors[0, 1], (.95, .2, .15, .9))
    np.testing.assert_allclose(colors[0, 2], (.2, .45, 1., .9))
    np.testing.assert_allclose(colors[0, 3], (.55, .55, .55, .8))


def test_cli_latest_and_no_overwrite(demo, tmp_path):
    _, cfg = demo
    destination = run(cfg)
    parent = tmp_path / "reports"
    parent.mkdir()
    (parent / "newer_unrelated").mkdir()
    assert resolve_source(destination.parent, latest=True) == destination
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    command = [sys.executable, "-m", "funeria.analytics", str(destination.parent),
               "--latest", "--report", "--metrics-only", "--output", str(parent / "generated")]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "file:///" in result.stdout
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode != 0 and "FileExistsError" in result.stderr
    with pytest.raises(ValueError, match="Aucune"):
        resolve_source(parent, latest=True)


def test_worst_excludes_empty_and_unknown_and_uses_global_holdout():
    from funeria.reports.data import Result
    result = Result(Path("."), "example", "completed", metrics={"primary_subset": "holdout"},
                    meta={"holdout_z": [102, 103, 104], "crop_bounds": {"z": [100, 105]}})
    row = {"target": "union", "subset": "query", "evaluated_voxels": "100", "both_empty": "False"}
    result.slices = [
        {**row, "z": "101", "dice": "0.0"},  # pire mais pas dans le holdout
        {**row, "z": "102", "dice": "0.5"},
        {**row, "z": "103", "dice": "1.0", "both_empty": "True"},
        {**row, "z": "104", "dice": "", "evaluated_voxels": "0"}]
    assert preview_indices(result, 3) == [102]


def test_prepared_campaign_and_invalid_shape(temporal_scene):
    root, cfg, _, _ = temporal_scene
    campaign = root / "prepared"
    campaign.mkdir()
    write_json(campaign / "campaign_status.json", {"status": "completed"})
    write_json(campaign / "summary.json", {"runs": [
        {"name": "prepare", "directory": str(campaign / "case"), "status": "prepared"}]})
    report = build_report(campaign, root / "prepared_report", metrics_only=True)
    assert "non exploitable" in (report.parent / "run_000/index.html").read_text()
    destination = run(cfg)
    meta_path = destination / "predictions/metadata.json"
    meta = read_document(meta_path)
    meta["volume_id"] = "wrong"
    write_json(meta_path, meta)
    with pytest.raises(ValueError, match="non alignés"):
        build_report(destination, root / "misaligned")
