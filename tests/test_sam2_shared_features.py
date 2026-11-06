"""Exact reuse, bounded storage and ownership without requiring a CUDA device."""
from contextlib import nullcontext
import gc
import weakref
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from funeria.backends.sam2_backend import Sam2Backend
from funeria.backends.sam2_features import Sam2FeatureBank
from funeria.contracts import Prompt
from test_backend_contracts import FakeSAM2, Frames
from test_sam2_features import Stream, Event


def entry(value=1, position=0):
    image = torch.full((1, 3, 2, 2), value, dtype=torch.float32)
    feature = torch.full((1, 2, 2, 2), value, dtype=torch.float32)
    positions = torch.full_like(feature, position)
    return image, {"backbone_fpn": [feature, feature], "vision_pos_enc": [positions]}, object()


def test_bank_counts_unique_storage_and_keeps_reusable_entries_when_full():
    bank = Sam2FeatureBank(192)
    source = Frames()
    first, second = entry(), entry(2)
    bank.add(source, 0, first)
    retained = bank.add(source, 1, second)
    assert retained[1]["vision_pos_enc"] is first[1]["vision_pos_enc"]
    assert second[1]["vision_pos_enc"] is not first[1]["vision_pos_enc"]
    assert bank.bytes == 192  # two 48-byte images, two 32-byte features, one position
    for index in range(2, 20):
        bank.add(source, index, entry(index))
        assert bank.bytes <= bank.max_bytes
    assert set(bank.cache) == {(id(source), 0), (id(source), 1)}
    assert bank.get(source, 0)[0] is first[0]
    assert bank.get(source, 2) is None
    assert bank.hits == 1 and bank.encodes == 20
    ref = weakref.ref(source)
    del source
    gc.collect()
    assert ref() is not None
    bank.clear()
    gc.collect()
    assert ref() is None and bank.bytes == 0
    assert not bank.cache and not bank.storages and bank.positions is None


def test_bank_never_shares_different_positions_or_frame_sources():
    bank = Sam2FeatureBank(1024)
    first, second = Frames(), Frames()
    a = bank.add(first, 0, entry())
    b = bank.add(second, 0, entry(2, position=3))
    assert a[1]["vision_pos_enc"] is not b[1]["vision_pos_enc"]
    assert bank.bytes == 224
    assert bank.get(first, 0)[0].mean() == 1
    assert bank.get(second, 0)[0].mean() == 2
    assert bank.get(Frames(), 0) is None


def test_undersized_bank_recomputes_without_retaining_over_budget():
    bank = Sam2FeatureBank(1)
    source = Frames()
    actual = bank.add(source, 0, entry())
    assert actual[0].mean() == 1
    assert bank.get(source, 0) is None and bank.bytes == 0 and bank.positions is None


@pytest.fixture
def simulated_cuda(monkeypatch):
    current = Stream()
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: current)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)

    class Predictor(FakeSAM2):
        def __init__(self):
            self.calls, self.states = 0, []

        def forward_image(self, image):
            self.calls += 1
            return {"backbone_fpn": [image + 1], "vision_pos_enc": [torch.zeros_like(image)]}

        def _get_image_feature(self, state, frame_idx, batch_size):
            result = state["cached_features"].get(frame_idx)
            if result is None:
                image = state["images"][frame_idx].unsqueeze(0)
                result = image, self.forward_image(image)
                state["cached_features"] = {frame_idx: result}
            return result

        def propagate_in_video(self, state, **kwargs):
            self.states.append(state)
            for index, ids, logits in super().propagate_in_video(state, **kwargs):
                _, features = self._get_image_feature(state, index, 1)
                yield index, ids, logits * features["backbone_fpn"][0].mean()

    return Predictor()


@pytest.mark.parametrize("prefetch", [False, True])
def test_reuse_across_directions_candidates_and_early_close(simulated_cuda, prefetch):
    predictor = simulated_cuda
    backend = Sam2Backend("x", "x", predictor=predictor, prefetch_features=prefetch,
                          shared_feature_cache_mb=1)
    source = Frames()
    prompt = Prompt(1, 1, "test", mask=np.ones(source.shape[1:], bool))
    try:
        with backend.reuse_features():
            bank = backend._feature_bank
            outputs = list(backend.propagate(source, [prompt], 1, False))
            outputs += list(backend.propagate(source, [prompt], 1, True))
            assert predictor.calls == len(source)
            for reverse in (False, True):
                stream = backend.propagate(source, [prompt], 1, reverse)
                next(stream)
                stream.close()
            assert predictor.calls == len(source)
            assert len(bank.cache) == len(source)
            assert all(not state for state in predictor.states)
            assert len({id(state) for state in predictor.states}) == 4
            np.testing.assert_array_equal(outputs[0].logits, outputs[-1].logits)
            with pytest.raises(RuntimeError, match="deja active"):
                with backend.reuse_features():
                    pass
        assert backend._feature_bank is None and not bank.cache
        assert backend.describe()["shared_feature_cache"]["encodes"] == 3
        with backend.reuse_features():
            list(backend.propagate(source, [prompt], 1, False))
        assert predictor.calls > len(source)
    finally:
        backend.close()


def test_encoding_failure_clears_scope_and_state_then_allows_retry(simulated_cuda, monkeypatch):
    predictor = simulated_cuda
    backend = Sam2Backend("x", "x", predictor=predictor, shared_feature_cache_mb=1)
    source = Frames()
    prompt = Prompt(1, 0, "test", mask=np.ones(source.shape[1:], bool))
    original = predictor.forward_image

    def fail(image):
        raise RuntimeError("encoder failure")

    monkeypatch.setattr(predictor, "forward_image", fail)
    try:
        with pytest.raises(RuntimeError, match="encoder failure"):
            with backend.reuse_features():
                bank = backend._feature_bank
                list(backend.propagate(source, [prompt], 0, False))
        assert not bank.cache and backend._feature_bank is None
        assert backend.feature_stream().synchronized
        monkeypatch.setattr(predictor, "forward_image", original)
        with backend.reuse_features():
            assert len(list(backend.propagate(source, [prompt], 0, False))) == 3
    finally:
        backend.close()


def test_populated_bank_is_released_even_if_cuda_cleanup_fails(simulated_cuda, monkeypatch):
    backend = Sam2Backend("x", "x", predictor=simulated_cuda, shared_feature_cache_mb=1)
    source = Frames()
    prompt = Prompt(1, 0, "test", mask=np.ones(source.shape[1:], bool))

    def fail():
        raise RuntimeError("CUDA synchronization failure")

    try:
        with pytest.raises(RuntimeError, match="CUDA synchronization failure"):
            with backend.reuse_features():
                list(backend.propagate(source, [prompt], 0, False))
                bank = backend._feature_bank
                assert bank.cache
                monkeypatch.setattr(backend.feature_stream(), "synchronize", fail)
        assert backend._feature_bank is None and not bank.cache and not bank.sources
    finally:
        monkeypatch.setattr(backend.feature_stream(), "synchronize", lambda: None)
        backend.close()


@pytest.mark.parametrize("value", [-1, True, 2.5, "4096", None])
def test_shared_cache_budget_is_a_nonnegative_integer(value):
    with pytest.raises(ValueError, match="shared_feature_cache_mb"):
        Sam2Backend("x", "x", predictor=FakeSAM2(), shared_feature_cache_mb=value)


def test_cpu_warns_and_zero_budget_keeps_the_legacy_path():
    with pytest.warns(RuntimeWarning, match="inactif sur CPU"):
        backend = Sam2Backend("x", "x", device="cpu", predictor=FakeSAM2(),
                              shared_feature_cache_mb=1)
    try:
        with backend.reuse_features():
            assert backend._feature_bank is None and backend.feature_stream() is None
        assert backend.describe()["shared_feature_cache_mb"] == 0
    finally:
        backend.close()
