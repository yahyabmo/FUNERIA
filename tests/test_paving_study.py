import numpy as np
import pytest
from funeria.cubes.geometry import CubeOptions, iter_cubes
from funeria.geometry import Crop
from funeria.paving_study import axis_intervals, grid, layouts, summarize


def test_dense_study_matches_actual_cube_traversal_exactly():
    region = Crop((52, 320), (0, 640), (0, 640))
    for size, overlap in ((64, 16), (128, 16), (128, 32)):
        options = CubeOptions(size=(size,)*3, overlap=(overlap,)*3)
        assert grid(region, size, overlap) == list(iter_cubes(region, options))
    options = CubeOptions(size=(32, 128, 128), overlap=(8, 32, 32))
    assert grid(region, options.size, options.overlap) == list(iter_cubes(region, options))


def test_large_cube_boundary_overlap_and_truncated_tail_are_explicit():
    assert axis_intervals((52, 320), 256, 64) == [(52, 308), (64, 320)]
    assert axis_intervals((52, 320), 256, 64, True) == [(52, 308), (244, 320)]
    assert axis_intervals((52, 100), 128, 32, True) == [(52, 100)]
    assert axis_intervals((0, 640), 128, 32, True)[-1] == (576, 640)


@pytest.mark.parametrize("size,overlap", [(0, 1), (128, 0), (128, 128), (256.0, 64), (True, 0)])
def test_invalid_interval_parameters_fail(size, overlap):
    with pytest.raises(ValueError):
        axis_intervals((0, 640), size, overlap)


def test_coverage_and_redundancy_count_revisits_not_fake_extra_coverage():
    region = Crop((10, 14), (20, 24), (30, 34))
    column = Crop(region.z, (20, 22), (30, 32))
    stats = summarize("column", region, [column], [column], "test", "test")
    assert stats["coverage_percent"] == 25
    assert stats["voxel_passes_per_source_voxel"] == .5
    assert stats["total_visits"] == 2


def test_empty_background_pruning_is_not_presented_as_bone_detection():
    region = Crop((0, 8), (0, 16), (0, 20))
    foreground = np.zeros(region.shape, bool)
    plans = layouts(region, foreground)
    row, tiles = next((row, tiles) for row, tiles in plans if row["name"] == "128 / fond exclu")
    assert row["total_visits"] == 0 and row["coverage_percent"] == 0
    assert not tiles and "ne distingue pas os" in row["tradeoff"]
