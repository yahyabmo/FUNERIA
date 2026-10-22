from copy import deepcopy
import numpy as np
import pytest
import tifffile
import yaml
from funeria.experiments.source import build_context
from funeria.experiments.preparation import prepare_case
from funeria.experiments.supports import generate_supports
from funeria.io.json_utils import read_document


def test_partial_reference_keeps_validity_and_no_invalid_support(scene):
    root,cfg,doc,raw=scene
    valid=np.ones(raw.shape,dtype=np.uint8)
    valid[raw==1]=0
    tifffile.imwrite(root/"valid.tif",valid,photometric="minisblack",metadata={"axes":"ZYX"})
    doc["annotation"].update(exhaustive=False,validity={
        "path":"valid.tif","axes":"ZYX","shape_zyx":list(raw.shape)})
    (root/"manifest.yaml").write_text(yaml.safe_dump(doc))
    cfg["objects"]["count"]=None
    prepare_case(cfg,root,root/"prepared")
    ann=read_document(root/"prepared/inputs/manifest.yaml")["annotation"]
    selected=read_document(root/"prepared/selection.json")["selected_ids"]
    assert 1 not in selected and ann["exhaustive"] is False
    assert ann["validity"]["path"]==str(root/"valid.tif")


def test_partial_without_validity_fails(scene):
    root,cfg,doc,*_=scene
    doc["annotation"]["exhaustive"]=False
    (root/"manifest.yaml").write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError,match="validity"):
        build_context(cfg,root)


def test_declared_schema_rejects_unknown_values(scene):
    root,cfg,doc,*_=scene
    doc["annotation"]["labels"]["foreground"]=[1,2]
    (root/"manifest.yaml").write_text(yaml.safe_dump(doc))
    cfg["objects"]["label_policy"]="declared"
    with pytest.raises(ValueError,match="inconnus"):
        generate_supports(build_context(cfg,root),cfg["objects"])


def test_supplied_mask_must_match_annotation(scene):
    root,cfg,*_=scene
    cfg["source"]["mask"]="another.tif"
    with pytest.raises(ValueError,match="diffère"):
        build_context(cfg,root)


def test_query_changes_never_change_prompts(scene):
    root,cfg,doc,raw=scene
    context=build_context(cfg,root)
    first,_=generate_supports(context,cfg["objects"])
    raw[:49]=300
    raw[51:]=400
    tifffile.imwrite(root/"mask.tif",raw,photometric="minisblack",metadata={"axes":"ZYX"})
    second,_=generate_supports(context,cfg["objects"])
    assert first["objects"]==second["objects"]


def test_depth_does_not_change_same_anchor_prompts(scene):
    root,cfg,*_=scene
    cfg["region"]["depth"]=4
    p4,_=generate_supports(build_context(cfg,root),cfg["objects"])
    cfg["region"]["depth"]=80
    p80,_=generate_supports(build_context(cfg,root),cfg["objects"])
    assert p4["objects"]==p80["objects"]


def test_preflight_model_missing_before_reading_data(scene):
    root,cfg,*_=scene
    cfg["action"]="run"
    cfg["engine_overrides"]={"backend":{"name":"sam2","checkpoint":"absent.pt"}}
    with pytest.raises(FileNotFoundError,match="Checkpoint"):
        prepare_case(cfg,root,root/"failed")
