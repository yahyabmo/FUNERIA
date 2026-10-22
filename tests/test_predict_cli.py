import sys

import pytest

from funeria import predict


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_override(device, monkeypatch):
    config = {"backend": {"name": "sam2", "device": "cuda", "precision": "float32"}}
    observed = []
    monkeypatch.setattr(predict, "read_document", lambda path: config)
    monkeypatch.setattr(predict, "run", lambda cfg: observed.append(cfg))
    monkeypatch.setattr(sys, "argv", ["funeria-predict", "--config", "model.yaml",
                                    "--device", device, "--manifest", "episode.yaml",
                                    "--output", "run"])
    predict.main()
    assert observed[0]["backend"] == {
        "name": "sam2", "device": device, "precision": "float32"}
    assert observed[0]["manifest"] == "episode.yaml"
    assert observed[0]["output_dir"] == "run"


def test_device_from_yaml_is_preserved(monkeypatch):
    config = {"backend": {"name": "sam2", "device": "cpu"}}
    observed = []
    monkeypatch.setattr(predict, "read_document", lambda path: config)
    monkeypatch.setattr(predict, "run", lambda cfg: observed.append(cfg))
    monkeypatch.setattr(sys, "argv", ["funeria-predict", "--config", "model.yaml"])
    predict.main()
    assert observed[0]["backend"]["device"] == "cpu"


@pytest.mark.parametrize("backend,device", [("toy", "cpu"), ("sam2", "invalid")])
def test_invalid_device_request_fails(backend, device, monkeypatch, capsys):
    monkeypatch.setattr(predict, "read_document", lambda path: {"backend": {"name": backend}})
    monkeypatch.setattr(predict, "run", lambda cfg: pytest.fail("Ne doit pas lancer le moteur"))
    monkeypatch.setattr(sys, "argv", ["funeria-predict", "--config", "model.yaml",
                                    "--device", device])
    with pytest.raises(SystemExit) as exc:
        predict.main()
    assert exc.value.code == 2
    assert capsys.readouterr().err
