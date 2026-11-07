import numpy as np
import pytest
from funeria.cubes.geometry import (
    CubeFrames, CubeOptions, anchor_indices, best_seed, initialization_count, iter_cubes, oriented,
)
from funeria.geometry import Crop
from funeria.preprocessing import IntensityWindow


def test_tiling_covers_shifted_region_without_gaps_or_duplicate_cubes():
    region = Crop((11, 24), (20, 37), (30, 49))
    options = CubeOptions(size=(6, 8, 9), overlap=(2, 3, 4))
    cubes = list(iter_cubes(region, options))
    coverage = np.zeros(region.shape, np.uint8)
    origins = []
    for cube in cubes:
        origins.append((cube.z[0], cube.y[0], cube.x[0]))
        slices = tuple(slice(getattr(cube, a)[0] - getattr(region, a)[0],
                             getattr(cube, a)[1] - getattr(region, a)[0]) for a in "zyx")
        coverage[slices] += 1
        assert cube.shape == options.size
    assert len(origins) == len(set(origins))
    assert coverage.all() and coverage.max() > 1
    assert cubes[-1].x[1] == region.x[1]


def test_region_smaller_than_cube_and_regular_anchors():
    region = Crop((2, 5), (3, 7), (4, 9))
    assert list(iter_cubes(region, CubeOptions())) == [region]
    assert anchor_indices(10, 4) == [0, 4, 5, 8, 9]
    assert anchor_indices(1, 4) == [0]


@pytest.mark.parametrize("axis,shape", [("z", (4, 5, 6)), ("y", (5, 4, 6)), ("x", (6, 4, 5))])
def test_oriented_frames_preserve_xyz_coordinates(axis, shape):
    raw = np.arange(120).reshape(4, 5, 6)
    frames = CubeFrames(raw, axis, IntensityWindow(0, 119))
    assert frames.shape == shape and len(frames) == shape[0]
    view = oriented(raw, axis)
    assert np.shares_memory(view, raw)
    for index in range(len(frames)):
        np.testing.assert_array_equal(frames[index], frames.window.rgb(view[index]))
    with pytest.raises(IndexError):
        frames[-1]


def test_seed_largest_plane_and_inverse_orientation():
    mask = np.zeros((4, 5, 6), bool)
    mask[1:3, 1:4, 2:6] = True
    axis, index, seed = best_seed(mask, ("z", "y", "x"))
    assert axis == "z" and index == 1 and seed.sum() == 12
    copy = np.zeros_like(mask)
    oriented(copy, "x")[3] = True
    assert copy[:, :, 3].all() and copy.sum() == 20
    with pytest.raises(ValueError):
        best_seed(np.zeros_like(mask), ("z",))


@pytest.mark.parametrize("settings", [
    {"size": (256, 64, 64)}, {"size": (64, 64)}, {"overlap": (0, 1, 1)},
    {"overlap": (64, 16, 16)}, {"axes": []}, {"axes": ("z", "z")},
    {"axes": ("time",)}, {"anchor_stride": 0}, {"max_cubes": True},
    {"max_candidates_per_cube": -1}, {"min_overlap_voxels": 0},
    {"match_iou": float("nan")}, {"duplicate_overlap": 0},
    {"initialization": "unknown"}, {"initialization": "first_z", "axes": ("x",)},
    {"initialization": "first_z_layer", "axes": ("y", "x")},
    {"discovery_period": 0}, {"discovery_period": True}, {"discovery_origin_z": -1},
    {"discovery_period": 4, "initialization": "first_z"},
    {"discovery_period": 4, "axes": ("x",)},
])
def test_reject_invalid_or_unsafe_settings(settings):
    with pytest.raises(ValueError):
        CubeOptions(**settings)


def test_first_layer_visits_all_xy_tiles_before_exploration_and_revisits_first_slab():
    region = Crop((52, 320), (0, 640), (0, 640))
    options = CubeOptions(size=(128, 128, 128), overlap=(32, 32, 32),
                          initialization="first_z_layer", max_cubes=196)
    cubes = list(iter_cubes(region, options))
    count = initialization_count(region, options)
    assert count == 49 and len(cubes) == 196
    assert all(cube.z == (52, 180) for cube in cubes[:count])
    assert cubes[:count] == cubes[count:2 * count]
    assert {cube.z for cube in cubes[count:]} == {(52, 180), (148, 276), (192, 320)}
    covered = np.zeros((640, 640), bool)
    for cube in cubes[:count]:
        covered[slice(*cube.y), slice(*cube.x)] = True
    assert covered.all()
    assert initialization_count(region, CubeOptions()) == 0
    assert initialization_count(region, CubeOptions(initialization="first_z")) == 1


def test_rgb_cache_is_exact_immutable_and_scoped_to_frames():
    raw = np.arange(120).reshape(4, 5, 6)
    window = IntensityWindow(0, 119)
    frames = CubeFrames(raw, "y", window)
    first = frames[2]
    assert frames[2] is first
    assert not first.flags.writeable
    np.testing.assert_array_equal(first, window.rgb(oriented(raw, "y")[2]))
    assert CubeFrames(raw, "y", window)[2] is not first
