import numpy as np
import pytest
import yaml
from funeria.io.manifest import load_episode
from funeria.io.json_utils import read_document, write_json
from funeria.prompts import load_prompts


def test_global_to_local(demo):
    ep = load_episode(demo[0])
    prompts = load_prompts(ep)
    assert prompts[0].z == 6
    np.testing.assert_array_equal(prompts[0].points, [[22,23]])


@pytest.mark.parametrize('change', ['slice', 'duplicate', 'out_of_bounds', 'origin'])
def test_invalid_prompt(demo, change):
    ep = load_episode(demo[0]); d = read_document(ep.prompts_path)
    if change == 'slice': d['objects'][0]['z'] = 7
    if change == 'duplicate': d['objects'][1]['object_id'] = 7
    if change == 'out_of_bounds': d['objects'][0]['points'] = [[0,0]]
    if change == 'origin': d['objects'][0].pop('origin')
    write_json(ep.prompts_path, d)
    with pytest.raises(ValueError): load_prompts(ep)


def test_support_mask_only_2d(demo):
    ep = load_episode(demo[0])
    arr = np.zeros(ep.image.shape_zyx[1:], np.uint8); arr[26:30, 25:30] = 1
    np.save(ep.prompts_path.parent/'support.npy', arr)
    d = read_document(ep.prompts_path)
    d['objects'] = [{'object_id':7,'z':8,'origin':'synthetic','mask_path':'support.npy'}]
    write_json(ep.prompts_path, d)
    p = load_prompts(ep)[0]
    assert p.mask.shape == ep.crop.shape[1:]
    np.save(ep.prompts_path.parent/'support.npy', np.zeros(ep.image.shape_zyx, np.uint8))
    with pytest.raises(ValueError, match='UN plan'): load_prompts(ep)


def test_partial_annotation_requires_validity(demo):
    d = read_document(demo[0]); d['annotation']['exhaustive'] = False
    demo[0].write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError, match='partielle'): load_episode(demo[0])
