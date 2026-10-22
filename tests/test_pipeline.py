from pathlib import Path
import numpy as np
import pytest
import tifffile
import yaml
from funeria.runner import run
from funeria.analytics import analyze
from funeria.io.json_utils import read_document
from funeria.io.export import restore_to_source_grid


def test_end_to_end_toy(demo, tmp_path):
    _, cfg = demo
    out = run(cfg)
    scores = read_document(out/'metrics_3d.json')
    assert scores['subsets']['query']['union']['dice'] == 1.0
    assert scores['subsets']['query']['object_7']['dice'] == 1.0
    assert read_document(out/'run_status.json')['status'] == 'completed'
    a = np.load(out/'predictions/union.npy')
    np.testing.assert_array_equal(tifffile.imread(out/'predictions/union.tif'), a)
    assert a.shape == (13,56,84)
    analyze(out, tmp_path/'analytics')
    assert (tmp_path/'analytics/coherence.csv').exists()
    restore_to_source_grid(out/'predictions', tmp_path/'restore')
    full = tifffile.imread(tmp_path/'restore/instances.tif')
    coverage = tifffile.imread(tmp_path/'restore/coverage.tif')
    assert full.shape == (17,64,96)
    assert coverage.sum() == 13*56*84
    with pytest.raises(FileExistsError): run(cfg)


def test_partial_validity_ignores_unknown(demo):
    manifest, cfg = demo
    d = read_document(manifest)
    labels = tifffile.imread(manifest.parent/'labels.tif')
    valid = np.ones_like(labels, np.uint8)
    valid[:,:,50:] = 0
    labels[:,:,50:] = 60000  # Hors région connue, pas un nouveau label négatif.
    tifffile.imwrite(manifest.parent/'labels.tif', labels, photometric='minisblack')
    tifffile.imwrite(manifest.parent/'valid.tif', valid, photometric='minisblack')
    d['annotation']['exhaustive'] = False
    d['annotation']['validity'] = {'path':'valid.tif','axes':'ZYX','shape_zyx':list(labels.shape)}
    manifest.write_text(yaml.safe_dump(d))
    out=run(cfg)
    m=read_document(out/'metrics_3d.json')
    assert m['subsets']['query']['union']['dice'] == 1
    assert m['subsets']['all']['union']['evaluated_voxels'] == 13*56*44


def test_without_annotation(demo):
    manifest, cfg=demo
    d=read_document(manifest); d['annotation']=None
    manifest.write_text(yaml.safe_dump(d))
    assert read_document(run(cfg)/'metrics_3d.json')['status'] == 'not_evaluated'


def test_failure_is_not_a_result(demo):
    _,cfg=demo
    cfg['backend']={'name':'does_not_exist'}
    with pytest.raises(ValueError): run(cfg)
    out=Path(cfg['output_dir'])
    assert read_document(out/'run_status.json')['status']=='failed'
    assert not (out/'metrics_3d.json').exists()
    assert not (out/'.funeria.lock').exists()


def test_support_excluded(demo):
    _,cfg=demo
    out=run(cfg)
    m=read_document(out/'metrics_3d.json')['subsets']
    assert m['support']['union']['evaluated_voxels']==56*84
    assert m['query']['union']['evaluated_voxels']==12*56*84


def test_tracking_receives_finished_resources(demo, monkeypatch):
    """Le logger reçoit les artefacts finalisés, sans démarrer de service MLflow."""
    _, cfg = demo
    observed = []

    def inspect(self, output, metrics, backend):
        resources = read_document(output / "resources.json")
        status = read_document(output / "run_status.json")
        provenance = read_document(output / "provenance.json")
        assert resources["wall_seconds"] > 0
        assert resources["phases"]["propagation_and_storage_s"] > 0
        assert status["status"] == "completed"
        assert len(provenance["funeria_sources_sha256"]) == 64
        observed.append(True)

    monkeypatch.setattr("funeria.runner.ExperimentLogger.log", inspect)
    run(cfg)
    assert observed == [True]
