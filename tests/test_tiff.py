import itertools
import numpy as np
import pytest
import tifffile
from funeria.contracts import VolumeSpec
from funeria.io.tiff import TiffVolume
from funeria.geometry import Crop


@pytest.mark.parametrize("axes", [''.join(p) for p in itertools.permutations('ZYX')])
def test_axis_permutations(tmp_path, axes):
    canonical = np.arange(5*6*7, dtype=np.uint16).reshape(5, 6, 7)
    data = canonical.transpose(tuple('ZYX'.index(a) for a in axes))
    path = tmp_path/'v.tif'
    tifffile.imwrite(path, data, photometric='minisblack', metadata={'axes': axes})
    with TiffVolume(VolumeSpec(path, axes, canonical.shape)) as reader:
        np.testing.assert_array_equal(reader.plane(2), canonical[2])
        crop = Crop((1, 4), (2, 5), (1, 6))
        np.testing.assert_array_equal(reader.plane(2, crop), canonical[2, 2:5, 1:6])


def test_compressed_pages(tmp_path):
    array = np.arange(5*6*7, dtype=np.uint16).reshape(5, 6, 7)
    path = tmp_path/'v.tif'
    tifffile.imwrite(path, array, photometric='minisblack', compression='deflate')
    with TiffVolume(VolumeSpec(path, 'ZYX', array.shape)) as reader:
        assert reader._mmap is None
        np.testing.assert_array_equal(reader.plane(3), array[3])


def test_no_guess_from_depth(tmp_path):
    path = tmp_path/'v.tif'
    tifffile.imwrite(path, np.zeros((4, 6, 8), np.uint16), photometric='minisblack')
    with pytest.raises(ValueError, match='Dimensions'):
        TiffVolume(VolumeSpec(path, 'ZYX', (4, 8, 6)))
    with pytest.raises(ValueError, match='permutation'):
        TiffVolume(VolumeSpec(path, 'QYX', (4, 6, 8)))


def test_reject_4d(tmp_path):
    path = tmp_path/'v.tif'
    tifffile.imwrite(path, np.zeros((2, 4, 6, 8), np.uint16), photometric='minisblack')
    with pytest.raises(ValueError, match='3D'):
        TiffVolume(VolumeSpec(path, 'ZYX', (4, 6, 8)))
