from pathlib import Path
import pytest
from funeria.demo import create_demo
from funeria.io.json_utils import read_document


@pytest.fixture
def demo(tmp_path):
    manifest = create_demo(tmp_path / "data")
    root = Path(__file__).resolve().parents[1]
    cfg = read_document(root / "configs/demo.yaml")
    cfg["manifest"] = str(manifest)
    cfg["output_dir"] = str(tmp_path / "run")
    return manifest, cfg
