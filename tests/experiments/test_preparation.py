from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
import tifffile
import yaml
from funeria.experiments.source import build_context
from funeria.experiments.preparation import prepare_case
from funeria.experiments.supports import generate_supports
from funeria.io.json_utils import read_document
from funeria.io.tiff import TiffVolume
from funeria.io.manifest import load_episode
from funeria.prompts import load_prompts


def test_support_reads_only_anchor_and_is_inside(scene, monkeypatch):
    root, cfg, _, raw = scene
    context = build_context(cfg, root)
    calls = []
    original = TiffVolume.plane
    def spy(self, z, crop=None):
        calls.append(z)
        return original(self,z,crop)
    monkeypatch.setattr(TiffVolume,"plane",spy)
    prompts, stats = generate_supports(context,cfg["objects"])
    assert calls == [50]
    for p in prompts["objects"]:
        x,y=p["points"][0]
        assert raw[p["z"],y,x] == p["object_id"]
        assert p["origin"] == "simulated_from_gt"


@pytest.mark.parametrize("method", ["spatial","largest","random"])
def test_nested_budgets_and_seed(scene, method):
    root,cfg,*_=scene
    cfg["objects"].update(selection=method,count=4)
    context=build_context(cfg,root)
    p4,_=generate_supports(context,cfg["objects"])
    cfg["objects"]["count"]=12
    p12,_=generate_supports(context,cfg["objects"])
    assert p4["objects"] == p12["objects"][:4]


def test_boxes_are_valid_and_coordinates_global(scene):
    root,cfg,*_=scene
    cfg["objects"].update(mode="gt_boxes",count=2)
    cfg["region"].update(x=[2,62],y=[2,46])
    prepare_case(cfg,root,root/"prepared")
    episode=load_episode(root/"prepared/inputs/manifest.yaml")
    parsed=load_prompts(episode)
    assert len(parsed)==2 and all(p.box is not None for p in parsed)


def test_masks_unchanged_and_auto_schema(scene):
    root,cfg,doc,raw=scene
    before=(root/"manifest.yaml").read_bytes()
    original_mask=(root/"mask.tif").read_bytes()
    # Simule le vocabulaire incomplet de l'ancien petit crop.
    doc["annotation"]["labels"]["foreground"]=[1,2]
    (root/"manifest.yaml").write_text(yaml.safe_dump(doc))
    before=(root/"manifest.yaml").read_bytes()
    result=prepare_case(cfg,root,root/"prepared")
    output=read_document(root/"prepared/inputs/manifest.yaml")
    engine=read_document(root/"prepared/inputs/predict.yaml")
    assert output["annotation"]["labels"]["foreground"]==list(range(1,13))
    assert output["annotation"]["exhaustive"] is True
    assert len(output["annotation"]["object_labels"])==4
    assert engine["prediction"]["max_frames"]==12 # Ancien réglage moteur:4.
    assert (root/"mask.tif").read_bytes()==original_mask
    assert (root/"manifest.yaml").read_bytes()==before
    assert result["object_count"]==4


def test_existing_prompts_and_mapping_are_preserved(scene):
    root,cfg,*_=scene
    cfg["objects"]["mode"]="existing"
    plan=prepare_case(cfg,root,root/"prepared")
    generated=read_document(root/"prepared/inputs/prompts.json")
    original=read_document(root/"prompts.json")
    assert generated==original
    assert plan["object_count"]==2
    ann=read_document(root/"prepared/inputs/manifest.yaml")["annotation"]
    assert ann["object_labels"]=={101:[1],102:[2]}


def test_changing_anchor_invalidates_existing_prompts(scene):
    root,cfg,*_=scene
    cfg["objects"]["mode"]="existing"
    cfg["region"]["anchor_z"]=51
    with pytest.raises(ValueError,match="anchor_z"):
        prepare_case(cfg,root,root/"prepared")


def test_no_annotation_no_evaluation(scene):
    root,cfg,doc,*_=scene
    doc["annotation"]=None
    (root/"manifest.yaml").write_text(yaml.safe_dump(doc))
    cfg["source"]["mask"]="mask.tif"
    plan=prepare_case(cfg,root,root/"prepared")
    assert not plan["evaluation_enabled"]
    assert read_document(root/"prepared/inputs/manifest.yaml")["annotation"] is None
    cfg["evaluation"]["mode"]="prompted"
    with pytest.raises(ValueError,match="sans annotation"):
        build_context(cfg,root)


def test_counts_cap_all_and_require_exact(scene):
    root,cfg,*_=scene
    context=build_context(cfg,root)
    cfg["objects"]["count"]=40
    _,stats=generate_supports(context,cfg["objects"])
    assert stats["count"]==12 and stats["requested_count"]==40
    cfg["objects"]["count"]=None
    assert len(generate_supports(context,cfg["objects"])[0]["objects"])==12
    cfg["objects"].update(count=40,require_count=True)
    with pytest.raises(ValueError,match="exigés"):
        generate_supports(context,cfg["objects"])


def test_explicit_ids_and_missing_label(scene):
    root,cfg,*_=scene
    cfg["objects"].update(selection="ids",ids=[3,8],count=None)
    context=build_context(cfg,root)
    assert generate_supports(context,cfg["objects"])[1]["selected_ids"]==[3,8]
    cfg["objects"]["ids"]=[999]
    with pytest.raises(ValueError,match="absents"):
        generate_supports(context,cfg["objects"])


def test_plan_does_not_open_tiff_or_model(scene,monkeypatch):
    root,cfg,*_=scene
    cfg["action"]="plan"
    (root/"image.tif").unlink()
    (root/"mask.tif").unlink()
    def fail(*args,**kwargs):
        raise AssertionError("Ne doit pas ouvrir de TIFF en mode plan")
    monkeypatch.setattr(TiffVolume,"__init__",fail)
    result=prepare_case(cfg,root,root/"planned")
    assert result["shape_zyx"]==[12,48,64] and result["selected_ids"] is None


def test_limits_and_no_overwrite(scene):
    root,cfg,*_=scene
    cfg["limits"]["max_frames"]=4
    with pytest.raises(ValueError,match="max_frames"):
        build_context(cfg,root)
    cfg["limits"].update(max_frames=None,max_output_gb=0.000001)
    with pytest.raises(ValueError,match="max_output_gb"):
        prepare_case(cfg,root,root/"prepared")
    with pytest.raises(FileExistsError):
        prepare_case(cfg,root,root/"prepared")
