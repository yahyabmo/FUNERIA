import numpy as np
import pytest
from funeria.io.predictions import PredictionStore
from funeria.contracts import PredictionFrame


def test_overlap_and_tie_keeps_individual_masks(tmp_path):
    with PredictionStore(tmp_path/'pred', (1, 2, 2), (9,7), save_logits=True) as store:
        logits = np.array([[[1,-1],[-1,-1]], [[1,-1],[-1,-1]]], np.float32)
        store.write(PredictionFrame(0,(9,7),logits))
        store.finish({})
        assert store.instances[0,0,0] == 7
        assert store.masks[:,0,0,0].tolist() == [1,1]
        assert store.overlaps == 1


def test_missing_slices(tmp_path):
    with PredictionStore(tmp_path/'pred', (2,2,2), (1,)) as store:
        with pytest.raises(RuntimeError, match='absentes'): store.finish({})


@pytest.mark.parametrize('error', ['duplicate','shape','nan','ids'])
def test_invalid_backend_outputs(tmp_path, error):
    with PredictionStore(tmp_path/'pred',(1,2,2),(1,)) as store:
        a = np.ones((1,2,2),np.float32); ids=(1,)
        if error == 'duplicate': store.write(PredictionFrame(0,ids,a))
        if error == 'shape': a = a[:,:,:1]
        if error == 'nan': a[0,0,0]=np.nan
        if error == 'ids': ids=(2,)
        with pytest.raises(ValueError): store.write(PredictionFrame(0,ids,a))
