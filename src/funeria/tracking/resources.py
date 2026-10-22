"""RSS échantillonnée, temps mural et mémoire CUDA si PyTorch est chargé."""
from __future__ import annotations
import sys
import threading
import time
import psutil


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
