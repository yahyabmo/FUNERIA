from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
import tifffile
import yaml
from funeria.geometry import Crop
from funeria.io.comparison import Comparison, disagreement, load_comparison, recorded_overlays, run_directory
from funeria.io.json_utils import read_document, write_json
from funeria import visualize


@pytest.fixture
def scene(tmp_path):
    shape = (7, 6, 8)
    image = tmp_path / "image.tif"
    tifffile.imwrite(image, np.arange(np.prod(shape), dtype=np.uint16).reshape(shape),
                     photometric="minisblack")
    sam = tmp_path / "sam.tiff"
    tifffile.imwrite(sam, np.full(shape, 255, np.uint8), photometric="minisblack")
    run = tmp_path / "run"
    folder = run / "predictions"
    folder.mkdir(parents=True)
    crop = Crop((2, 5), (1, 5), (2, 7))
    np.save(folder / "union.npy", np.ones(crop.shape, np.uint8))
    np.save(folder / "instances.npy", np.full(crop.shape, 7, np.uint32))
    write_json(folder / "metadata.json", {**crop.metadata(), "source_shape_zyx": shape,
                                        "volume_id": "test", "complete": True})
    write_json(run / "run_status.json", {"status": "completed"})
    manifest = tmp_path / "manifest.yaml"
    document = {
        "schema_version": 1, "episode_id": "test", "specimen_id": "test", "volume_id": "test",
        "split": "development", "image": {"path": "image.tif", "axes": "ZYX", "shape_zyx": list(shape)},
        "crop": {"z": [0, 7], "y": [0, 6], "x": [0, 8]}, "anchor_z": 3,
        "prompts": "missing.json", "annotation": None,
    }
    manifest.write_text(yaml.safe_dump(document))
    return image, sam, run, manifest


def test_mixed_run_and_tiff_intersection_and_resources(scene):
    image, sam, run, manifest = scene
    with ExitStack() as stack:
        comparison = load_comparison(stack, [("SAM1", sam), ("SAM2", run)], manifest=manifest)
        assert comparison.crop == Crop((2, 5), (1, 5), (2, 7))
        assert comparison.image.shape == (3, 4, 5)
        np.testing.assert_array_equal(
            comparison.image, tifffile.imread(image)[2:5, 1:5, 2:7])
        assert comparison.predictions[0][1].max() == 255
        assert comparison.predictions[1][1].max() == 1
        mapping = comparison.predictions[1][1]._mmap
        assert not mapping.closed
    assert mapping.closed


@pytest.mark.parametrize("relative", ["predictions", "predictions/union.npy",
                                    "predictions/instances.npy"])
def test_prediction_paths_with_sidecar(scene, relative):
    image, _, run, _ = scene
    with ExitStack() as stack:
        comparison = load_comparison(stack, [("result", run / relative)], image=image)
        assert comparison.crop.z == (2, 5)


def test_bare_files_full_grid_and_explicit_source_axes(scene, tmp_path):
    image, sam, _, _ = scene
    original = tifffile.imread(image)
    path = tmp_path / "xyz.npy"
    np.save(path, original.transpose(2, 1, 0))
    with ExitStack() as stack:
        comparison = load_comparison(stack, [("SAM", sam)], image=path, axes="XYZ")
        np.testing.assert_array_equal(comparison.image, original)
        assert comparison.crop.shape == original.shape


@pytest.mark.parametrize("change,match", [
    ({"complete": False}, "incomplète"), ({"resampling": "resize"}, "rééchantillonnée"),
    ({"source_shape_zyx": [7, 6, 9]}, "Grille"), ({"volume_id": "other"}, "Identité"),
    ({"shape_zyx": [3, 4, 6]}, "bornes"), ({"axes": "XYZ"}, "Grille"),
    ({"crop_bounds": {"z": [6, 9], "y": [1, 5], "x": [2, 7]}}, "hors volume"),
])
def test_incompatible_metadata_rejected(scene, change, match):
    from funeria.io.json_utils import read_document
    _, sam, run, manifest = scene
    path = run / "predictions/metadata.json"
    write_json(path, {**read_document(path), **change})
    with ExitStack() as stack, pytest.raises(ValueError, match=match):
        load_comparison(stack, [("SAM1", sam), ("SAM2", run)], manifest=manifest)


@pytest.mark.parametrize("target", ["run", "predictions", "file"])
def test_failed_run_rejected_even_with_complete_metadata(scene, target):
    image, _, run, _ = scene
    write_json(run / "run_status.json", {"status": "failed"})
    path = {"run": run, "predictions": run / "predictions",
            "file": run / "predictions/union.npy"}[target]
    with ExitStack() as stack, pytest.raises(ValueError, match="non terminé"):
        load_comparison(stack, [("SAM2", path)], image=image)


def test_no_intersection(scene):
    image, _, run, manifest = scene
    document = yaml.safe_load(manifest.read_text())
    document["crop"]["z"] = [5, 7]
    document["anchor_z"] = 5
    manifest.write_text(yaml.safe_dump(document))
    with ExitStack() as stack, pytest.raises(ValueError, match="intersection"):
        load_comparison(stack, [("SAM2", run)], manifest=manifest)


@pytest.mark.parametrize("array,match", [
    (np.zeros((3, 4, 5), np.uint8), "sans métadonnées"),
    (np.zeros((7, 6, 8), np.float32), "entiers"),
    (np.full((7, 6, 8), -1, np.int16), "négatifs"),
    (np.zeros((7, 6, 8, 1), np.uint8), "scalaire 3D"),
])
def test_invalid_bare_prediction(scene, tmp_path, array, match):
    image, _, _, _ = scene
    path = tmp_path / "bare.npy"
    np.save(path, array)
    with ExitStack() as stack, pytest.raises(ValueError, match=match):
        load_comparison(stack, [("test", path)], image=image)


def test_compressed_tiff_explicit_error(scene, tmp_path):
    image, _, _, _ = scene
    path = tmp_path / "compressed.tif"
    tifffile.imwrite(path, np.zeros((7, 6, 8), np.uint8), compression="deflate",
                     photometric="minisblack")
    with ExitStack() as stack, pytest.raises(ValueError, match="non mappable"):
        load_comparison(stack, [("compressed", path)], image=image)


def test_disagreement_255_and_1_are_same_foreground():
    a = np.array([[[0, 255, 255, 0]]], np.uint8)
    b = np.array([[[0, 1, 0, 1]]], np.uint8)
    np.testing.assert_array_equal(disagreement(a, b), [[[0, 0, 1, 2]]])
    with pytest.raises(ValueError, match="même forme"):
        disagreement(a, b[0])


@pytest.mark.parametrize("predictions", [[], [("same", Path("a")), ("same", Path("b"))],
                                        [(" ", Path("a"))]])
def test_invalid_names_rejected(scene, predictions):
    image, _, _, _ = scene
    with ExitStack() as stack, pytest.raises(ValueError):
        load_comparison(stack, predictions, image=image)


def test_show_uses_global_coordinates_and_named_layers(monkeypatch):
    observed = []

    class Viewer:
        def __init__(self, **kwargs):
            self.dims = SimpleNamespace(set_point=lambda *args: observed.append(("z", args)))
        def add_image(self, data, **kwargs):
            observed.append(("image", kwargs))
        def add_labels(self, data, **kwargs):
            observed.append(("labels", kwargs))

    monkeypatch.setitem(sys.modules, "napari", SimpleNamespace(
        Viewer=Viewer, run=lambda: observed.append(("run", {}))))
    array = np.zeros((3, 4, 5), np.uint8)
    comparison = Comparison(array, [("SAM1", array), ("SAM2", array)],
                            Crop((319, 322), (1, 5), (2, 7)))
    visualize.show(comparison, z=320, differences=True)
    assert observed[0][1]["translate"] == (319, 1, 2)
    assert observed[1][1]["name"] == "SAM1" and observed[1][1]["visible"] is True
    assert observed[2][1]["name"] == "SAM2" and observed[2][1]["visible"] is False
    assert "1=SAM1" in observed[3][1]["name"]
    assert ("z", (0, 320)) in observed
    assert observed[-1][0] == "run"


def test_cli_check_only_no_gui(scene, monkeypatch, capsys):
    _, sam, run, manifest = scene
    monkeypatch.setattr(sys, "argv", [
        "visualize", "--manifest", str(manifest), "--prediction", "SAM1", str(sam),
        "--prediction", "SAM2", str(run), "--z", "3", "--disagreement", "--check-only"])
    monkeypatch.setattr(visualize, "show", lambda *args, **kwargs: pytest.fail("GUI interdite"))
    visualize.main()
    assert "forme (3, 4, 5)" in capsys.readouterr().out


@pytest.fixture
def archived(scene):
    image, _, run, manifest = scene
    doc = read_document(manifest)
    doc.update(crop={"z": [2, 5], "y": [1, 5], "x": [2, 7]}, anchor_z=2)
    write_json(run / "manifest_snapshot.json", doc)
    write_json(run / "provenance.json", {"files": {
        "manifest": {"path": str(manifest)}, "prompts": {"path": str(manifest.parent / "prompts.json")},
        "image": {"path": str(image), "size_bytes": image.stat().st_size, "mtime_ns": image.stat().st_mtime_ns}}})
    mask = np.zeros((6, 8), np.uint8)
    mask[2:4, 3:5] = 1
    np.save(manifest.parent / "support.npy", mask)
    write_json(run / "prompts_snapshot.json", {"schema_version": 2, "coordinates": "input_tiff_pixels_xy",
        "objects": [{"object_id": 7, "z": 2, "origin": "simulated_from_gt", "mask_path": "support.npy"},
                    {"object_id": 9, "z": 4, "origin": "manual", "points": [[4, 3]], "labels": [1],
                     "box": [3, 2, 5, 4]}]})
    write_json(run / "preprocessing.json", {"lower": 0, "upper": 100})
    return run, mask


def test_direct_run_uses_archive_without_original_manifest_or_prompts(archived, scene):
    root, mask = archived
    scene[3].unlink()
    with ExitStack() as stack:
        comparison = load_comparison(stack, [("result", root / "predictions/instances.npy")], run=root)
        assert comparison.crop == Crop((2, 5), (1, 5), (2, 7))
        assert comparison.run == root
    prompts, cubes = recorded_overlays(root)
    assert cubes == []  # Never invent a tiling for a guided run.
    assert [(p.object_id, p.z) for p in prompts] == [(7, 0), (9, 2)]
    np.testing.assert_array_equal(prompts[0].mask, mask[1:5, 2:7])
    np.testing.assert_array_equal(prompts[1].points, [[2, 2]])


def test_missing_or_changed_archived_inputs_are_errors(archived, scene):
    root, _ = archived
    with pytest.raises(FileNotFoundError, match="absent"):
        run_directory(root / "predictions/missing.npy")
    (scene[3].parent / "support.npy").unlink()
    with pytest.raises(FileNotFoundError):
        recorded_overlays(root)
    image = scene[0]
    with image.open("ab") as handle:
        handle.write(b"changed")
    with ExitStack() as stack, pytest.raises(ValueError, match="changé"):
        load_comparison(stack, [("result", root / "predictions/instances.npy")], run=root)


def test_archived_cube_bounds_cannot_exceed_prediction(archived):
    root, _ = archived
    write_json(root / "cube_plan.json", {"cubes": [Crop((1, 4), (1, 5), (2, 7)).metadata()]})
    with pytest.raises(ValueError, match="hors"):
        recorded_overlays(root)


@pytest.mark.parametrize("relative", ["", "predictions", "predictions/instances.npy"])
def test_direct_cli_check_only_with_overlays(archived, monkeypatch, capsys, relative):
    root, _ = archived
    monkeypatch.setattr(sys, "argv", ["visualize", str(root / relative), "--overlays", "--z", "2", "--check-only"])
    monkeypatch.setattr(visualize, "show", lambda *args, **kwargs: pytest.fail("GUI interdite"))
    visualize.main()
    output = capsys.readouterr().out
    assert "Aucun pavage" in output and "Z=[2, 4]" in output


def test_real_napari_support_planes_cube_slices_and_visibility(archived, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    napari = pytest.importorskip("napari")
    root, mask = archived
    write_json(root / "cube_plan.json", {"cubes": [
        Crop((2, 4), (1, 5), (2, 6)).metadata(), Crop((3, 5), (1, 5), (3, 7)).metadata()]})
    viewer = napari.Viewer(show=False)
    try:
        viewer.add_image(np.zeros((3, 4, 5)), translate=(2, 1, 2))
        visualize.add_overlays(viewer, root, recorded_overlays(root))
        supports = next(layer for layer in viewer.layers if layer.name.startswith("Supports"))
        np.testing.assert_array_equal(supports.data[0], mask[1:5, 2:7] * 7)
        cubes = viewer.layers["Cubes actifs (coupe Z)"]
        for z, count in ((2, 1), (3, 2), (4, 1)):
            viewer.dims.set_point(0, z)
            supports._slice_dims(viewer.dims)
            assert supports._slice.empty == (z != 2)
            assert len(cubes.data) == count
            assert all(np.all(vertices[:, 0] == z) for vertices in cubes.data)
        cubes.visible = False
        viewer.dims.set_point(0, 3)
        assert not cubes.visible  # Moving Z must not override the user's layer toggle.
    finally:
        viewer.close()


@pytest.mark.parametrize("extra", [["--z", "6"], ["--disagreement"], ["--axes", "XYZ"]])
def test_cli_rejects_invalid_options(scene, monkeypatch, extra):
    _, _, run, manifest = scene
    monkeypatch.setattr(sys, "argv", ["visualize", "--manifest", str(manifest),
                                   "--prediction", "SAM2", str(run), "--check-only", *extra])
    with pytest.raises(SystemExit) as exc:
        visualize.main()
    assert exc.value.code == 2


def test_missing_napari_message(monkeypatch):
    array = np.zeros((1, 2, 3), np.uint8)
    comparison = Comparison(array, [("SAM", array)], Crop((0, 1), (0, 2), (0, 3)))
    monkeypatch.setitem(sys.modules, "napari", None)
    with pytest.raises(RuntimeError, match="Installer Napari"):
        visualize.show(comparison, z=0)
