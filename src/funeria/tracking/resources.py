"""RSS échantillonnée, temps mural et mémoire CUDA si PyTorch est chargé."""
from __future__ import annotations
import sys
import threading
import time
import psutil
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from pathlib import Path
import random
import numpy as np
import yaml
from ..io.json_utils import read_document, write_json
from .provenance import file_identity, software_provenance


class ResourceMonitor:
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.stop_event = threading.Event()
        self.process = psutil.Process()
        self.peak = 0
        self.result = {}

    def _sample(self):
        self.peak = max(self.peak, self.process.memory_info().rss)

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self._sample()

    def __enter__(self):
        self.start = time.perf_counter()
        self._sample()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        torch = sys.modules.get("torch")
        if torch and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self.thread.join()
        self._sample()
        self.result = {"wall_seconds": time.perf_counter()-self.start,
                       "peak_rss_sampled_bytes": self.peak, "rss_sample_interval_seconds": self.interval,
                       "scope": "current_process; excludes child processes", "cuda": None}
        torch = sys.modules.get("torch")
        if torch and torch.cuda.is_available():
            torch.cuda.synchronize()
            self.result["cuda"] = {"device": torch.cuda.get_device_name(),
                                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


@contextmanager
def discovery_run(config: dict, episode, reason: str, *, experimental: bool = True):
    """Cycle commun des découvertes ; le moteur conserve son algorithme et ses sorties."""
    out = Path(config["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    state = {"experimental": experimental, "started_utc": datetime.now(timezone.utc).isoformat()}
    summary, monitor = {}, ResourceMonitor()
    write_json(out / "run_status.json", {**state, "status": "running"})
    try:
        import torch
        seed = config.get("seed", 0)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with monitor, ExitStack() as cleanup:
            (out / "config_resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            write_json(out / "manifest_snapshot.json", read_document(episode.manifest_path))
            write_json(out / "provenance.json", {**software_provenance(), "files": {
                "manifest": file_identity(episode.manifest_path),
                "image": file_identity(episode.image.path, digest=False),
                "checkpoint": file_identity(config["backend"]["checkpoint"])}})
            yield out, summary, cleanup
        write_json(out / "metrics_3d.json", {"status": "not_evaluated", "reason": reason})
        write_json(out / "run_status.json", {**state, **summary, "status": "completed",
                                            "finished_utc": datetime.now(timezone.utc).isoformat()})
    except BaseException as exc:
        write_json(out / "run_status.json", {**state, "status": "failed",
                                            "exception": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        write_json(out / "resources.json", monitor.result)
