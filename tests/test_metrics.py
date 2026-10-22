import numpy as np
import pytest
from funeria.metrics import Counts, confusion
from funeria.labels import LabelSchema


@pytest.mark.parametrize('pred,target,dice,iou', [
    ([1,1,0,0], [1,0,1,0], .5, 1/3),
    ([0,0], [0,0], 1, 1),
    ([1,1], [1,1], 1, 1),
    ([1,0], [0,1], 0, 0),
    ([0,0], [1,0], 0, 0),
    ([1,0], [0,0], 0, 0),
])
def test_known_counts(pred, target, dice, iou):
    out = confusion(np.array(pred, bool), np.array(target, bool)).scores()
    assert out['dice'] == pytest.approx(dice)
    assert out['iou'] == pytest.approx(iou)


def test_no_valid_voxel_is_not_perfect():
    a = np.zeros((3,3), bool)
    scores = confusion(a, a, a).scores()
    assert scores['dice'] is None and scores['evaluated_voxels'] == 0


def test_undefined_precision_recall():
    assert Counts(tn=3).scores()['precision'] is None
    assert Counts(tn=3).scores()['recall'] is None


def test_accumulation():
    rng = np.random.default_rng(0)
    p, y = rng.random((8, 10)) > .5, rng.random((8, 10)) > .5
    total = sum((confusion(p[z], y[z]) for z in range(8)), Counts())
    assert total == confusion(p, y)


@pytest.mark.parametrize('foreground', [1, 2, 255])
def test_labels_not_intensity(foreground):
    s = LabelSchema.from_dict({'foreground': [foreground], 'background': [0]})
    mask, valid = s.decode(np.array([0, foreground], dtype=np.uint16))
    np.testing.assert_array_equal(mask, [False, True])
    assert valid.all()


def test_ignore_and_unknown():
    schema = LabelSchema.from_dict({'foreground':[1], 'background':[0], 'ignore':[-1]})
    _, valid = schema.decode(np.array([0, 1, -1]))
    np.testing.assert_array_equal(valid, [1,1,0])
    with pytest.raises(ValueError, match='inconnus'):
        schema.decode(np.array([0, 2]))
    schema.decode(np.array([0, 2]), np.array([True, False]))


def test_not_a_probability():
    with pytest.raises(ValueError):
        confusion(np.array([.2]), np.array([True]))
    with pytest.raises(ValueError):
        LabelSchema((1,), (0,)).decode(np.array([0.,1.]))
