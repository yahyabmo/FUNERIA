from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest
from funeria.contracts import PredictionFrame, Prompt
from funeria.io.json_utils import read_document, write_json
from funeria.io.manifest import load_episode
from funeria.prompts import load_prompts
from funeria.propagation.config import normalize_protocol
from funeria.propagation.diagnostics import cycle
from funeria.propagation.requests import eligible_requests, select_requests
from funeria.propagation.streams import initializations
from funeria.runner import run


def test_scheduled_prompts_coordinates_and_legacy_gate(temporal_scene):
    root, cfg, _, _ = temporal_scene
    episode = load_episode(cfg["manifest"])
    with pytest.raises(ValueError, match="schema_version"):
        load_prompts(episode)
    ps = load_prompts(episode, scheduled=True)
    assert [p.z for p in ps] == [1, 3]
    np.testing.assert_array_equal(ps[1].points, [[9, 8]])
    doc = read_document(root / "prompts.json")
    doc["objects"].append({**doc["objects"][0], "action": "correct", "z": 5, "box": [5, 4, 7, 6]})
    write_json(root / "prompts.json", doc)
    assert load_prompts(episode, scheduled=True)[2].action == "correct"
    doc["objects"][-1]["action"] = "initialize"
    write_json(root / "prompts.json", doc)
    with pytest.raises(ValueError, match="deux fois"):
        load_prompts(episode, scheduled=True)


@pytest.mark.parametrize("direction", ["forward", "backward", "bidirectional"])
def test_late_objects_disappear_and_reappear(temporal_scene, direction):
    root, cfg, _, _ = temporal_scene
    cfg["protocol"]["direction"] = direction
    result = run(cfg)
    meta = read_document(result / "predictions/metadata.json")
    masks = np.load(result / "predictions/object_masks.npy")
    assert meta["object_ids"] == [7, 23]
    if direction != "backward":
        assert masks[1, 3].any() and not masks[1, :3].any()
        assert not masks[:, 6].any()
        assert masks[0, 5].any()  # Réapparition de 7, sans nouvelle identité.
    metrics = read_document(result / "instance_metrics.json")
    assert metrics["status"] == "evaluated"
    assert next(o for o in metrics["gt_instances"] if o["gt_label"] == 7)["visible_runs"] == 2
    assert not list(root.glob("run/.protocol-*"))


def test_copy_baseline_persistence_and_napari_geometry(temporal_scene):
    from contextlib import ExitStack
    from funeria.io.comparison import load_comparison
    _, cfg, _, _ = temporal_scene
    cfg["protocol"].update(method="copy", direction="forward")
    result = run(cfg)
    metrics = read_document(result / "instance_metrics.json")
    assert all(o["predicted_slices_after_last_visible"] > 0 for o in metrics["objects"])
    with ExitStack() as stack:
        comparison = load_comparison(stack, [("copy", result)], manifest=load_episode(cfg["manifest"]).manifest_path)
        assert comparison.crop.z == (1, 8)
        assert comparison.image.shape == (7, 12, 15)


@pytest.mark.parametrize("policy", ["periodic", "random", "adaptive_area", "adaptive_cycle"])
def test_correction_budgets_holdout_and_reproducibility(temporal_scene, policy):
    root, cfg, _, _ = temporal_scene
    cfg["protocol"].update(oracle=True, corrections=policy, budget=2, period=1,
                           holdout_z=[3, 6], cycle_distance=1, cycle_stride=1, seed=19)
    result = run(cfg)
    requests = read_document(result / "annotation_requests.json")["requests"]
    assert len(requests) == 2
    assert not {r["z"] for r in requests} & {3, 6}
    summary = read_document(result / "protocol_summary.json")
    assert summary["annotation_requests_total"] == 4
    assert read_document(result / "metrics_3d.json")["primary_subset"] == "holdout"
    cfg["output_dir"] = str(root / "repeat")
    repeated = run(cfg)
    assert read_document(repeated / "annotation_requests.json")["requests"] == requests
    np.testing.assert_array_equal(np.load(result / "predictions/instances.npy"),
                                  np.load(repeated / "predictions/instances.npy"))


def test_selection_is_prediction_only_and_exact_budget():
    initial = {7: Prompt(7, 0, "manual"), 23: Prompt(23, 2, "manual")}
    cfg = normalize_protocol({"enabled": True, "corrections": "random", "budget": 3,
                              "holdout_z": [3], "responses": "manual.json"})
    eligible = eligible_requests(initial, 8, cfg, 0)
    first = select_requests(eligible, initial, cfg)
    assert first == select_requests(eligible, initial, cfg)
    assert first != select_requests(eligible, initial, {**cfg, "seed": 1})
    with pytest.raises(ValueError, match="impossible"):
        select_requests(eligible, initial, {**cfg, "budget": 100})


def test_cycle_inverse_gets_only_endpoint_not_source():
    class ShiftBackend:
        def __init__(self):
            self.inputs = []

        def propagate(self, frames, prompts, anchor, reverse):
            self.inputs.append((deepcopy(prompts), reverse))
            mask = prompts[0].mask.copy()
            for z in (range(anchor, -1, -1) if reverse else range(anchor, 3)):
                if z != anchor:
                    mask = np.roll(mask, 1, axis=1)
                yield PredictionFrame(z, (7,), np.where(mask[None], 10., -10.).astype(np.float32))
    backend = ShiftBackend()
    source = np.zeros((5, 8), bool)
    source[1:3, 1:3] = True
    result = cycle(backend, None, 7, 0, 2, source)
    assert result["dice"] == 0
    assert len(backend.inputs) == 2
    inverse, reverse = backend.inputs[1]
    assert reverse and len(inverse) == 1 and inverse[0].z == 2
    np.testing.assert_array_equal(inverse[0].mask, np.roll(source, 2, axis=1))
    assert not np.array_equal(inverse[0].mask, source)


def test_no_oracle_claim_and_holdout_leak_rejected(temporal_scene):
    root, cfg, _, _ = temporal_scene
    cfg["protocol"]["holdout_z"] = [4]
    with pytest.raises(ValueError, match="holdout"):
        run(cfg)
    assert read_document(root / "run/run_status.json")["status"] == "failed"
    with pytest.raises(ValueError, match="oracle"):
        normalize_protocol({"enabled": True, "initialization": "per_object_max"})


def test_not_visible_request_counts_without_inventing_an_object(temporal_scene):
    from funeria.propagation.requests import annotation_responses
    _, cfg, _, _ = temporal_scene
    options = normalize_protocol({"oracle": True, "persistent_instances": True})
    prompts, records = annotation_responses(load_episode(cfg["manifest"]), [(7, 4)], options)
    assert prompts == []
    assert records[0]["status"] == "not_visible" and records[0]["request_cost"] == 1


def test_missing_manual_answers_preserve_requests(temporal_scene):
    root, cfg, _, _ = temporal_scene
    cfg["protocol"].update(corrections="periodic", budget=2, period=1, holdout_z=[3, 6],
                           responses=str(root / "missing.json"))
    with pytest.raises(FileNotFoundError):
        run(cfg)
    requests = read_document(root / "run/annotation_requests.json")
    assert requests["status"] == "awaiting_responses" and len(requests["requests"]) == 2
    assert read_document(root / "run/run_status.json")["status"] == "failed"
    assert not list((root / "run").glob(".protocol-*"))


def test_scratch_disk_reservation_is_checked(tmp_path, monkeypatch):
    from collections import namedtuple
    from funeria.io.predictions import PredictionStore
    usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr("funeria.io.predictions.shutil.disk_usage", lambda path: usage(100, 0, 100))
    with pytest.raises(OSError, match="Espace disque"):
        PredictionStore(tmp_path / "pred", (1, 2, 2), (7,), extra_bytes=200)


def test_real_session_contract_dynamic_ids_and_corrections():
    torch = pytest.importorskip("torch")
    from funeria.backends.sam2_backend import Sam2Backend
    class Frames:
        shape = (4, 8, 12)
        def __len__(self): return 4
        def __getitem__(self, i): return np.zeros((8, 12, 3), np.uint8)
    class Predictor:
        image_size, device = 8, torch.device("cpu")
        def eval(self): pass
        def _get_image_feature(self, *args, **kwargs): pass
        def add_new_points_or_box(self, inference_state, frame_idx, obj_id, **kwargs):
            if obj_id not in inference_state["obj_ids"]:
                inference_state["obj_ids"].append(obj_id)
        def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track, reverse):
            step = -1 if reverse else 1
            for z in range(start_frame_idx, start_frame_idx+step*(max_frame_num_to_track+1), step):
                yield z, state["obj_ids"], torch.ones(len(state["obj_ids"]), 1, 8, 12)
    backend = Sam2Backend("unused", "unused", device="cpu", predictor=Predictor())
    p = Prompt(7, 0, "synthetic", points=np.array([[2., 3.]]), labels=np.array([1]))
    with backend.session(Frames()) as session:
        session.add(p)
        assert list(session.segment(0, 1))[-1].object_ids == (7,)
        session.add(replace(p, object_id=23, z=2))
        session.add(replace(p, z=2, action="correct"))
        assert list(session.segment(2, 3))[-1].object_ids == (7, 23)
