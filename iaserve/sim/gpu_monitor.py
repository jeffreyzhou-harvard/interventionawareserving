"""Poll nvidia-smi in a background thread to record peak memory and GPU-seconds for a run."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class GpuSample:
    t: float
    mem_used_mib: Dict[int, float]
    util_pct: Dict[int, float]


@dataclass
class GpuSummary:
    available: bool
    wall_s: float
    num_gpus: int
    peak_mem_mib: Dict[int, float] = field(default_factory=dict)
    mean_mem_mib: Dict[int, float] = field(default_factory=dict)
    mean_util_pct: Dict[int, float] = field(default_factory=dict)
    # wall-clock seconds times number of monitored GPUs (the "GPU-seconds" the plan reports)
    gpu_seconds: float = 0.0
    # utilisation-weighted GPU-seconds (sum over gpus of integral of util/100 dt)
    busy_gpu_seconds: float = 0.0
    samples: int = 0


class GpuMonitor:
    def __init__(self, interval_s: float = 0.5, gpu_ids: Optional[List[int]] = None):
        self.interval_s = interval_s
        self.gpu_ids = gpu_ids
        self._samples: List[GpuSample] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0
        self._t1 = 0.0
        self.available = shutil.which("nvidia-smi") is not None

    def _query(self) -> Optional[GpuSample]:
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout
        except Exception:
            return None
        mem: Dict[int, float] = {}
        util: Dict[int, float] = {}
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            idx = int(parts[0])
            if self.gpu_ids is not None and idx not in self.gpu_ids:
                continue
            mem[idx] = float(parts[1])
            util[idx] = float(parts[2])
        return GpuSample(time.perf_counter(), mem, util)

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = self._query()
            if s is not None:
                self._samples.append(s)
            self._stop.wait(self.interval_s)

    def start(self) -> "GpuMonitor":
        self._t0 = time.perf_counter()
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> GpuSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._t1 = time.perf_counter()
        return self.summary()

    def summary(self) -> GpuSummary:
        wall = (self._t1 or time.perf_counter()) - self._t0
        if not self._samples:
            return GpuSummary(available=self.available, wall_s=wall, num_gpus=0)
        gpus = sorted({g for s in self._samples for g in s.mem_used_mib})
        peak = {g: max(s.mem_used_mib.get(g, 0.0) for s in self._samples) for g in gpus}
        mean_mem = {
            g: sum(s.mem_used_mib.get(g, 0.0) for s in self._samples) / len(self._samples)
            for g in gpus
        }
        mean_util = {
            g: sum(s.util_pct.get(g, 0.0) for s in self._samples) / len(self._samples) for g in gpus
        }
        busy = 0.0
        for a, b in zip(self._samples, self._samples[1:]):
            dt = b.t - a.t
            busy += sum(a.util_pct.get(g, 0.0) / 100.0 for g in gpus) * dt
        return GpuSummary(
            available=True,
            wall_s=wall,
            num_gpus=len(gpus),
            peak_mem_mib=peak,
            mean_mem_mib=mean_mem,
            mean_util_pct=mean_util,
            gpu_seconds=wall * len(gpus),
            busy_gpu_seconds=busy,
            samples=len(self._samples),
        )

    def __enter__(self) -> "GpuMonitor":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()
