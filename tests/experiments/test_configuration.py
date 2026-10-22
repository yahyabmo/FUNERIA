from copy import deepcopy
import pytest
from funeria.experiments.config import normalize
from funeria.experiments.variants import expand, parse_assignment
from funeria.experiments.regions import resolve_region


def test_cartesian(scene):
    root, cfg, *_ = scene
    items = expand(cfg, (), ["region.depth=4,12,80", "objects.count=4,12"])
    assert [(x[1]["region"]["depth"], x[1]["objects"]["count"]) for x in items] == [
        (4,4), (4,12), (12,4), (12,12), (80,4), (80,12)]


def test_named_cases_and_cli_priority(scene):
    _, cfg, *_ = scene
    cfg["cases"] = [{"name": "A", "overrides": {"region.depth": 4, "action": "run"}},
                    {"name": "B", "overrides": {"region.depth": 80}}]
    result = expand(cfg, ["action=plan"])
    assert [x[0] for x in result] == ["A", "B"]
    assert [x[1]["region"]["depth"] for x in result] == [4, 80]
    assert all(x[1]["action"] == "plan" for x in result)


def test_cannot_mix_cases_and_sweep(scene):
    _, cfg, *_ = scene
    cfg["cases"] = [{"name": "A", "overrides": {"region.depth": 4}}]
    with pytest.raises(ValueError, match="OU"):
        expand(cfg, (), ["region.depth=4,12"])


@pytest.mark.parametrize("key,value", [("objects.count", 0), ("objects.count", True),
    ("objects.min_area", -1), ("objects.seed", -1), ("continue_on_error", "true"),
    ("limits.max_output_gb", 0), ("region.mode", "automatic"), ("objects.selection", "unknown")])
def test_invalid_parameters(scene, key, value):
    _, cfg, *_ = scene
    from funeria.experiments.variants import set_value
    set_value(cfg, key, value)
    with pytest.raises(ValueError):
        normalize(cfg)


def test_unknown_parameter_fails(scene):
    _, cfg, *_ = scene
    with pytest.raises(ValueError, match="inconnu"):
        expand(cfg, ["region.dept=12"])
    with pytest.raises(ValueError, match="inconnue"):
        normalize({**cfg, "extra": 1})


def test_nested_override_and_list(scene):
    _, cfg, *_ = scene
    result = expand(cfg, ["region.y=[10,40]", "objects.count=null", "engine_overrides.backend.device=cpu"])[0][1]
    assert result["region"]["y"] == [10,40]
    assert result["objects"]["count"] is None
    assert result["engine_overrides"]["backend"]["device"] == "cpu"


@pytest.mark.parametrize("depth", [1,4,12,80])
def test_exact_depth(scene, depth):
    _, cfg, *_ = scene
    cfg["region"]["depth"] = depth
    crop, anchor = resolve_region(cfg["region"], (100,48,64), 50)
    assert crop.shape == (depth,48,64) and anchor == 50


def test_regions_full_bounds_and_outside(scene):
    _, cfg, *_ = scene
    opts = cfg["region"]
    opts.update(mode="full", anchor_z=50)
    crop, anchor = resolve_region(opts,(100,48,64),50)
    assert crop.z == (0,100)
    opts.update(mode="bounds", z_bounds=[3,18], anchor_z=None, x=[4,30])
    crop, anchor = resolve_region(opts,(100,48,64),50)
    assert crop.shape == (15,48,26) and anchor == 10
    opts.update(mode="centered", center_z=2, depth=80)
    with pytest.raises(ValueError, match="tronquée"):
        resolve_region(opts,(100,48,64),50)


def test_invalid_case_name_and_empty_sweep(scene):
    _, cfg, *_ = scene
    cfg["sweep"] = {"objects.count": []}
    with pytest.raises(ValueError):
        expand(cfg)
    cfg["sweep"] = {}
    cfg["cases"] = [{"name":"A", "overrides":{}}, {"name":"A", "overrides":{}}]
    with pytest.raises(ValueError, match="dupliqué"):
        expand(cfg)
