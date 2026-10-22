import numpy as np
import pytest
from funeria.preprocessing import IntensityWindow, RGBFrames, fit_window
from funeria.io.manifest import load_episode
from funeria.io.tiff import TiffVolume


def test_window_not_per_slice():
    w = IntensityWindow(0, 100)
    a, b = np.array([[0,50]]), np.array([[25,50]])
    np.testing.assert_array_equal(w.rgb(a)[0,1], w.rgb(b)[0,1])
    assert w.rgb(a).dtype == np.uint8


@pytest.mark.parametrize('lower,upper', [(1,1), (3,1), (float('nan'),3), (1,float('inf'))])
def test_bad_window(lower, upper):
    with pytest.raises(ValueError):
        IntensityWindow(lower, upper)


def test_finite_pixels():
    with pytest.raises(ValueError):
        IntensityWindow(0, 1).rgb(np.array([[np.inf]]))


def test_percentile_repeatable(demo):
    ep = load_episode(demo[0])
    cfg = {'mode':'percentile', 'percentiles':[1,99], 'sample_slices':5, 'pixels_per_slice':40, 'seed':0}
    with TiffVolume(ep.image) as reader:
        a, ma = fit_window(reader, ep.crop, cfg)
        b, mb = fit_window(reader, ep.crop, cfg)
        assert a == b and ma == mb
        frames = RGBFrames(reader, ep.crop, a)
        assert frames[0].shape == (*ep.crop.shape[1:], 3)
