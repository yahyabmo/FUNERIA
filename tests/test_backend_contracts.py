"""Ces doubles contrôlent les adaptateurs, PAS les réseaux SAM ni leurs performances."""
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from funeria.contracts import Prompt
from funeria.backends.sam2_backend import Sam2Backend
from funeria.backends.sam3_backend import Sam3Backend
from funeria.backends.tensor_frames import TensorFrames


class Frames:
    shape=(3,20,40)
    def __len__(self): return 3
    def __getitem__(self,index): return np.full((20,40,3),128,np.uint8)


class FakeSAM2:
    image_size=8
    device=torch.device('cpu')
    def eval(self): return self
    def _get_image_feature(self,state,frame_idx,batch_size):
        assert state['images'][frame_idx].shape==(3,8,8)
        self.warmed=True
    def add_new_points_or_box(self,**kw):
        self.prompt=kw.copy()
        kw['inference_state']['obj_ids'].append(kw['obj_id'])
    def add_new_mask(self,**kw):
        self.prompt=kw.copy()
        kw['inference_state']['obj_ids'].append(kw['obj_id'])
    def propagate_in_video(self,state,start_frame_idx,max_frame_num_to_track,reverse):
        self.settings=(start_frame_idx,max_frame_num_to_track,reverse)
        h,w=state['video_height'],state['video_width']
        indices=range(start_frame_idx,-1,-1) if reverse else range(start_frame_idx,state['num_frames'])
        for i in indices: yield i,state['obj_ids'],torch.ones((1,1,h,w))


class FakeSAM3(FakeSAM2):
    def init_state(self,**kwargs):
        return {**kwargs,'obj_ids':[]}
    def propagate_in_video(self,state,start_frame_idx,max_frame_num_to_track,reverse,propagate_preflight):
        assert propagate_preflight is True
        for i,ids,logits in super().propagate_in_video(state,start_frame_idx,max_frame_num_to_track,reverse):
            yield i,ids,None,logits,torch.ones((1,1))


def prompt():
    return Prompt(7,1,'synthetic',np.array([[10,5]],np.float32),np.array([1]),np.array([4,2,20,10],np.float32))


def test_sam2_coordinates_and_state():
    fake=FakeSAM2()
    b=Sam2Backend('unused','unused',device='cpu',predictor=fake)
    out=list(b.propagate(Frames(),[prompt()],1,False))
    assert fake.warmed
    np.testing.assert_array_equal(fake.prompt['points'], [[10,5]])
    assert fake.prompt['normalize_coords'] is True
    assert [f.index for f in out]==[1,2]
    assert out[0].logits.shape==(1,20,40)


def test_sam3_relative_coordinates_and_preflight():
    fake=FakeSAM3()
    b=Sam3Backend('unused',device='cpu',precision='float32',predictor=fake)
    out=list(b.propagate(Frames(),[prompt()],1,True))
    np.testing.assert_allclose(fake.prompt['points'], [[.25,.25]])
    np.testing.assert_allclose(fake.prompt['box'], [.1,.1,.5,.5])
    assert fake.prompt['rel_coordinates'] is True
    assert [f.index for f in out]==[1,0]
    assert fake.non_overlap_masks_for_output is False


@pytest.mark.parametrize('backend,fake_cls',[('sam2',FakeSAM2),('sam3',FakeSAM3)])
def test_mask_input(backend,fake_cls):
    fake=fake_cls()
    b=Sam2Backend('x','x',device='cpu',predictor=fake) if backend=='sam2' else Sam3Backend('x',device='cpu',precision='float32',predictor=fake)
    p=Prompt(7,1,'synthetic',mask=np.ones((20,40),bool))
    list(b.propagate(Frames(),[p],1,False))
    assert fake.prompt['mask'].shape==(20,40)


def test_tensor_cache_bounded():
    frames=TensorFrames(Frames(),8,(.5,)*3,(.5,)*3,cache_size=2)
    a=frames[0]
    frames[1];frames[2]
    assert len(frames.cache)==2 and 0 not in frames.cache
    torch.testing.assert_close(a, torch.full_like(a,(128/255-.5)/.5))


def test_cuda_prefetch_is_explicitly_inactive_on_cpu():
    with pytest.warns(RuntimeWarning, match="inactif sur CPU"):
        backend = Sam2Backend("unused", "unused", device="cpu", predictor=FakeSAM2(),
                              prefetch_features=True)
    assert backend.describe()["prefetch_features"] is False
    assert [frame.index for frame in backend.propagate(Frames(), [prompt()], 1, False)] == [1, 2]


@pytest.mark.parametrize("value", ["true", 1, None])
def test_cuda_prefetch_requires_a_boolean(value):
    with pytest.raises(ValueError, match="prefetch_features"):
        Sam2Backend("unused", "unused", predictor=FakeSAM2(), prefetch_features=value)
