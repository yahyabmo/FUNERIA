"""Mesures et progression persistantes d'un traitement U-Net + SAM2."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import os
import time
import torch
from ..io.json_utils import write_json
from ..tracking.resources import ResourceMonitor


@contextmanager
def measured_run(folder, parameters):
    monitor = ResourceMonitor()
    started = time.perf_counter()
    state = {"started_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid()}
    write_json(folder / "parameters.json", parameters)
    write_json(folder / "run_status.json", {**state, "status": "running"})

    def progress(update):
        memory = {"rss_bytes": monitor.process.memory_info().rss,
                  "peak_rss_sampled_bytes": monitor.peak}
        if parameters["device"].startswith("cuda"):
            memory["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            memory["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(folder / "progress.json", {**state, **update, **memory,
                                              "wall_seconds": time.perf_counter() - started})

    try:
        with monitor:
            yield progress
    except BaseException as exc:
        write_json(folder / "run_status.json", {**state, "status": "failed",
                                                "exception": type(exc).__name__, "message": str(exc)})
        raise
    else:
        write_json(folder / "run_status.json", {**state, "status": "completed",
                    "finished_utc": datetime.now(timezone.utc).isoformat()})
    finally:
        write_json(folder / "resources.json", monitor.result)
