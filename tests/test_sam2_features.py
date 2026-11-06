"""CUDA scheduling contracts exercised without a GPU or a model checkpoint."""
from contextlib import nullcontext
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
from funeria.backends.sam2_features import Sam2FeatureCache
from funeria.backends.sam2_state import clear_state


class Tensor:
    def __init__(self, index):
        self.index, self.readers = index, []

    def pin_memory(self):
        return self

    def to(self, device, *, non_blocking):
        assert non_blocking
        return self

    def float(self):
        return self

    def unsqueeze(self, dimension):
        assert dimension == 0
        return self

    def record_stream(self, stream):
        self.readers.append(stream)


class Stream:
    def __init__(self, **kwargs):
        self.waits, self.synchronized = [], False

    def wait_stream(self, stream):
        self.waits.append(stream)

    def wait_event(self, event):
        self.waits.append(event)

    def synchronize(self):
        self.synchronized = True


class Event:
    def record(self, stream):
        self.producer = stream


@pytest.fixture
def scheduling(monkeypatch):
    current = Stream()
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: current)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    calls = []

    def forward(image):
        calls.append(image.index)
        return {"backbone_fpn": [image], "vision_pos_enc": [image]}

    predictor = SimpleNamespace(device="cuda", forward_image=forward)
    return predictor, [Tensor(i) for i in range(4)], calls, current


def test_forward_cache_is_bounded_and_encodes_each_image_separately(scheduling):
    predictor, images, calls, current = scheduling
    initial = {0: (images[0], predictor.forward_image(images[0]))}
    cache = Sam2FeatureCache(predictor, images, initial)
    for index in range(4):
        image, features = cache.get(index)
        assert image is images[index]
        assert features["backbone_fpn"] == [image]
        assert current in image.readers
        assert len(cache.cache) <= 2
        assert all(event.producer in (current, cache.stream)
                   for _, _, event in cache.cache.values())
        cache.get(index)
    assert calls == [0, 1, 2, 3]
    assert list(cache.cache) == [2, 3]
    sentinel = object()
    assert cache.get(-1, sentinel) is sentinel
    assert cache.get(4, sentinel) is sentinel
    cache.clear()
    assert cache.stream.synchronized and not cache.cache


def test_reverse_lookahead_and_direction_change(scheduling):
    predictor, images, calls, _ = scheduling
    cache = Sam2FeatureCache(predictor, images, {
        2: (images[2], predictor.forward_image(images[2]))}, reverse=True)
    for index in (2, 1, 0):
        assert cache.get(index)[0].index == index
    assert calls == [2, 1, 0]
    cache.reverse = False
    assert cache.get(0)[0].index == 0
    assert cache.get(1)[0].index == 1
    assert calls == [2, 1, 0, 2]
    cache.clear()


def test_state_cleanup_waits_for_prefetch_and_releases_all_references(scheduling):
    predictor, images, _, _ = scheduling
    cache = Sam2FeatureCache(predictor, images, {})
    cache.get(0)
    state = {"cached_features": cache, "images": images}
    clear_state(state)
    assert not state and not cache.cache and cache.stream.synchronized


def test_prefetch_errors_are_not_hidden_and_cleanup_still_clears_state(scheduling):
    predictor, images, _, _ = scheduling
    cache = Sam2FeatureCache(predictor, images, {})

    def fail(image):
        raise RuntimeError("encoder failure")

    predictor.forward_image = fail
    with pytest.raises(RuntimeError, match="encoder failure"):
        cache.get(0)

    def synchronize_failure():
        raise RuntimeError("CUDA failure")

    cache.stream.synchronize = synchronize_failure
    state = {"cached_features": cache, "images": images}
    with pytest.raises(RuntimeError, match="CUDA failure"):
        clear_state(state)
    assert not cache.cache and not state


def test_backend_reuses_prefetch_stream_between_propagations(scheduling):
    from funeria.backends.sam2_backend import Sam2Backend
    predictor, images, _, _ = scheduling
    predictor.image_size = 8
    predictor.eval = lambda: None
    backend = Sam2Backend("unused", "unused", prefetch_features=True, predictor=predictor)
    shared = backend.feature_stream()
    for _ in range(3):
        cache = Sam2FeatureCache(predictor, images, {}, stream=backend.feature_stream())
        assert cache.stream is shared
        cache.get(0)
        cache.clear()
    assert backend.feature_stream() is shared
    backend.close()
    assert backend._feature_stream is None
