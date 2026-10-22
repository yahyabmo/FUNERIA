import numpy as np
import pytest
from funeria.geometry import Crop


def test_offset_and_index():
    c = Crop((3, 7), (10, 18), (20, 30))
    assert c.shape == (4, 8, 10)
    assert c.local_z(5) == 2
    np.testing.assert_array_equal(c.local_points([[24, 12]]), [[4, 2]])
    np.testing.assert_array_equal(c.local_box([22, 11, 27, 16]), [2, 1, 7, 6])


@pytest.mark.parametrize("bounds", [(-1, 3), (2, 2), (4, 2), (0.2, 3), (True, 3)])
def test_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        Crop(bounds, (0, 2), (0, 2))


@pytest.mark.parametrize("point", [[-1, 2], [4, 2], [2, 4], [float('nan'), 2]])
def test_outside_point(point):
    with pytest.raises(ValueError):
        Crop((0, 4), (0, 4), (0, 4)).local_points([point])


def test_bounds_check():
    with pytest.raises(ValueError):
        Crop((0, 5), (0, 2), (0, 2)).validate_in((4, 2, 2))
