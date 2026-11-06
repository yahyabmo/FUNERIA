import sys
import numpy as np
import pytest
import tifffile
from funeria import visualize
from funeria.backends.sam2_automatic import point_grid
from funeria.cubes.geometry import CubeOptions, iter_cubes
from funeria.geometry import Crop
from funeria.io.comparison import Comparison
from funeria.io.json_utils import read_document, write_json
from funeria.visualize_grid import CubePointGrid, add_point_grid


@pytest.fixture
def cube_grid_case(tmp_path):
    root = tmp_path / "run"
    region = Crop((10, 22), (20, 28), (30, 38))
    source = np.full((32, 40, 50), 100, np.uint16)
    source[region.slices][:, 2, 2] = 60  # Exactly the threshold: excluded.
    image_path = tmp_path / "image.tif"
    tifffile.imwrite(image_path, source, photometric="minisblack")
    options = CubeOptions(size=(8, 8, 8), overlap=(4, 4, 4), axes=("z",), anchor_stride=4)
    cubes = list(iter_cubes(region, options))
    config = {"crop": region.metadata()["crop_bounds"],
              "cubes": {"size": list(options.size), "overlap": list(options.overlap),
                        "axes": ["z"], "anchor_stride": 4},
              "discovery": {"grid_stride": 4, "foreground_threshold": 60.}}
    write_json(root / "config_resolved.yaml", config)
    write_json(root / "cube_plan.json", {"axes": ["z"], "cubes": [c.metadata() for c in cubes]})
    write_json(root / "predictions/metadata.json", {
        **region.metadata(), "complete": True, "mode": "experimental_cube_memory",
        "source_shape_zyx": list(source.shape), "volume_id": "test"})
    (root / "predictions/observations.jsonl").write_text(
        '{"cube":1,"source":{"kind":"memory","axis":"z","anchor_local":2}}\n')
    np.save(root / "predictions/instances.npy", np.zeros(region.shape, np.uint32))
    write_json(root / "run_status.json", {"status": "completed"})
    write_json(root / "manifest_snapshot.json", {
        "image": {"path": str(image_path), "shape_zyx": list(source.shape), "axes": "ZYX"},
        "crop": region.metadata()["crop_bounds"], "volume_id": "test"})
    write_json(root / "preprocessing.json", {"lower": 0, "upper": 100})
    write_json(root / "provenance.json", {"files": {
        "manifest": {"path": str(tmp_path / "source.yaml")},
        "image": {"size_bytes": image_path.stat().st_size, "mtime_ns": image_path.stat().st_mtime_ns}}})
    return Comparison(source[region.slices], [("prediction", np.zeros(region.shape, np.uint32))], region, root)


def test_shared_grid_keeps_original_predictor_order_and_handles_edges():
    np.testing.assert_array_equal(point_grid((6, 10), 4), [[2, 2], [6, 2]])
    np.testing.assert_array_equal(point_grid((5, 5), 3), [[1, 1], [4, 1], [1, 4], [4, 4]])
    assert point_grid((2, 2), 8).shape == (0, 2)


@pytest.mark.parametrize("shape,stride", [((128, 128), 32), ((7, 11), 3), ((3, 5), 1), ((2, 2), 8)])
def test_shared_grid_is_identical_to_original_generation(shape, stride):
    yy = np.arange(stride // 2, shape[0], stride)
    xx = np.arange(stride // 2, shape[1], stride)
    x, y = np.meshgrid(xx, yy)
    np.testing.assert_array_equal(point_grid(shape, stride), np.column_stack((x.ravel(), y.ravel())))


@pytest.mark.parametrize("shape,stride", [((0, 8), 4), ((8, 8, 8), 4), ((8, 8), 0), ((8, 8), True)])
def test_invalid_point_grid_is_explicit_error(shape, stride):
    with pytest.raises(ValueError):
        point_grid(shape, stride)


def test_global_positions_overlap_deduplication_and_intensity_filter(cube_grid_case):
    grid = CubePointGrid(cube_grid_case)
    points, admissible, submitted = grid.sample(14)
    np.testing.assert_array_equal(points, [[14, 22, 32], [14, 22, 36], [14, 26, 32], [14, 26, 36]])
    np.testing.assert_array_equal(admissible, [False, True, True, True])
    np.testing.assert_array_equal(submitted, admissible)
    assert len(points) == 4  # Not eight when both cubes share these XY positions.
    assert grid.anchors == [{0, 4, 7}, {0, 2, 4, 7}]


def test_all_slice_reference_is_not_a_claim_of_executed_prompts(cube_grid_case):
    grid = CubePointGrid(cube_grid_case)
    points, admissible, submitted = grid.sample(15)
    assert len(points) == 4 and admissible.sum() == 3 and not submitted.any()
    _, _, submitted = grid.sample(16)  # Extra discovery plane from archived memory event.
    assert submitted.sum() == 3
    assert "pas un masque accepte" in grid.note
    with pytest.raises(ValueError):
        grid.sample(22)


def test_initialization_only_does_not_invent_discovery_on_memory_anchors(cube_grid_case):
    root = cube_grid_case.run
    cfg = read_document(root / "config_resolved.yaml")
    cfg["cubes"]["initialization"] = "first_z"
    write_json(root / "config_resolved.yaml", cfg)
    (root / "predictions/observations.jsonl").write_text(
        '{"cube":0,"source":{"kind":"memory","axis":"z","anchor_local":2}}\n')
    grid = CubePointGrid(cube_grid_case)
    assert grid.anchors[0] == {0}
    assert not grid.sample(12)[2].any()


def test_multi_axis_scope_is_explicitly_incomplete(cube_grid_case, capsys):
    root = cube_grid_case.run
    cfg = read_document(root / "config_resolved.yaml")
    cfg["cubes"]["axes"] = ["z", "x"]
    write_json(root / "config_resolved.yaml", cfg)
    plan = read_document(root / "cube_plan.json")
    plan["axes"] = ["z", "x"]
    write_json(root / "cube_plan.json", plan)
    CubePointGrid(cube_grid_case)
    assert "ne pas etre documentes" in capsys.readouterr().out


@pytest.mark.parametrize("event", [
    '{"cube":99,"source":{"kind":"memory","axis":"z","anchor_local":2}}\n',
    '{"cube":1,"source":{"kind":"memory","axis":"z","anchor_local":8}}\n',
    '{"cube":1,"source":{"kind":"memory","axis":"x","anchor_local":2}}\n',
    '{"cube":1,"source":{"kind":"unknown","axis":"z","anchor_local":2}}\n',
])
def test_invalid_archive_cannot_silently_create_grid_points(cube_grid_case, event):
    (cube_grid_case.run / "predictions/observations.jsonl").write_text(event)
    with pytest.raises(ValueError):
        CubePointGrid(cube_grid_case)


def test_missing_observations_do_not_fabricate_complete_discovery_history(cube_grid_case):
    (cube_grid_case.run / "predictions/observations.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        CubePointGrid(cube_grid_case)


def test_no_grid_positions_keeps_empty_coordinate_and_mask_shapes(cube_grid_case):
    root = cube_grid_case.run
    config = read_document(root / "config_resolved.yaml")
    config["discovery"]["grid_stride"] = 64
    write_json(root / "config_resolved.yaml", config)
    points, admissible, submitted = CubePointGrid(cube_grid_case).sample(14)
    assert points.shape == (0, 3) and admissible.shape == submitted.shape == (0,)


def test_guided_run_has_no_automatic_cube_grid(cube_grid_case):
    root = cube_grid_case.run
    meta = read_document(root / "predictions/metadata.json")
    write_json(root / "predictions/metadata.json", {**meta, "mode": "guided"})
    with pytest.raises(ValueError, match="pas de cubes"):
        CubePointGrid(cube_grid_case)


def test_grid_cli_checks_archive_without_opening_napari(cube_grid_case, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["visualize", str(cube_grid_case.run), "--grid", "--z", "16", "--check-only"])
    monkeypatch.setattr(visualize, "show", lambda *args, **kwargs: pytest.fail("No GUI in check-only"))
    visualize.main()
    assert "plans Z reconstitues" in capsys.readouterr().out


def test_real_napari_grid_colors_slice_callbacks_and_eye_toggles(cube_grid_case, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    napari = pytest.importorskip("napari")
    viewer = napari.Viewer(show=False)
    try:
        region = cube_grid_case.crop
        viewer.add_image(cube_grid_case.image, translate=(region.z[0], region.y[0], region.x[0]))
        viewer.dims.set_point(0, 14)
        add_point_grid(viewer, CubePointGrid(cube_grid_case))
        reference = viewer.layers["Grille XY (repere, toutes coupes)"]
        prompts = viewer.layers["Points soumis (reconstitues, plans Z)"]
        for z, count in ((14, 3), (15, 0), (16, 3), (21, 3), (10, 3)):
            viewer.dims.set_point(0, z)
            assert len(reference.data) == 4
            assert np.all(reference.data[:, 0] == z)
            assert len(prompts.data) == count
            assert np.all(prompts.data[:, 0] == z)
        np.testing.assert_allclose(reference.border_color[0], [1., .2, .2, 1.])
        np.testing.assert_allclose(reference.border_color[1], [0., 1., 1., 1.])
        reference.visible = prompts.visible = False
        viewer.dims.set_point(0, 15)
        viewer.dims.set_point(0, 16)
        assert not reference.visible and not prompts.visible
        reference.visible = True
        assert not prompts.visible
        viewer.layers.remove(prompts)
        viewer.dims.set_point(0, 17)
        assert np.all(reference.data[:, 0] == 17)
        viewer.layers.remove(reference)
        viewer.dims.set_point(0, 18)
        config = read_document(cube_grid_case.run / "config_resolved.yaml")
        config["discovery"]["grid_stride"] = 64
        write_json(cube_grid_case.run / "config_resolved.yaml", config)
        add_point_grid(viewer, CubePointGrid(cube_grid_case))
        viewer.dims.set_point(0, 19)
        assert viewer.layers["Grille XY (repere, toutes coupes)"].data.shape == (0, 3)
    finally:
        viewer.close()
