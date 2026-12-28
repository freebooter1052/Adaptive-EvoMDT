"""A6 live resources: request pacing, deadlines, and VRAM/RAM sampling for Tier 1.

``RequestPacer`` moved here from scripts/run_paper_eval.py (blueprint A6) so one instance can be shared per
account: the hosted limit applies across models, and judges compete with runs.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


class RequestPacer:
    """Spaces request starts, and adapts: each 429 widens the gap, and each success narrows it again.

    Hosted limits here change with load and are not published, so a fixed rate either wastes capacity or
    sets off a retry storm in which retries themselves keep the limit tripped.
    """

    # Requests queue on these slots, so the cap must stay small or a burst of 429s becomes a long backlog.
    MAX_INTERVAL = 5.0

    def __init__(self, per_minute: float, *, clock=time.monotonic, sleep=asyncio.sleep):
        self.floor = 60.0 / per_minute
        self.interval = self.floor
        self.next_slot = 0.0
        self.lock = asyncio.Lock()
        self._clock = clock
        self._sleep = sleep
        self.statuses: dict[int, int] = {}

    async def wait(self) -> None:
        async with self.lock:
            now = self._clock()
            delay = max(0.0, self.next_slot - now)
            self.next_slot = max(now, self.next_slot) + self.interval
        if delay:
            await self._sleep(delay)

    def record(self, status: int) -> None:
        self.statuses[status] = self.statuses.get(status, 0) + 1
        if status == 429:
            self.interval = min(self.MAX_INTERVAL, self.interval * 1.2)
        elif status < 400:
            self.interval = max(self.floor, self.interval * 0.85)


class Deadline:
    """Wall-clock deadline for one case. Expiry ends the run DEFERRED, never released without Safety."""

    def __init__(self, seconds: float, *, clock=time.monotonic):
        self._clock = clock
        self.started = clock()
        self.seconds = seconds

    @property
    def remaining(self) -> float:
        return self.seconds - (self._clock() - self.started)

    @property
    def expired(self) -> bool:
        return self.remaining <= 0

    def elapsed(self) -> float:
        return self._clock() - self.started


@dataclass
class ResourceSample:
    ram_free_mb: float | None
    vram_free_mb: float | None
    source: dict[str, str] = field(default_factory=dict)

    def meets(self, ram_floor_mb: float, vram_floor_mb: float) -> bool:
        """Unknown counts as not meeting the floor, so an unmeasurable machine never silently passes."""
        if self.ram_free_mb is None or self.ram_free_mb < ram_floor_mb:
            return False
        if self.vram_free_mb is None or self.vram_free_mb < vram_floor_mb:
            return False
        return True


class ResourceMonitor:
    """Samples free RAM (psutil) and free VRAM (pynvml) before each Tier 1 dispatch."""

    def __init__(self, gpu_index: int = 0):
        self.gpu_index = gpu_index

    def sample(self) -> ResourceSample:
        source: dict[str, str] = {}
        ram = vram = None
        try:
            import psutil

            ram = psutil.virtual_memory().available / 2**20
            source["ram"] = "psutil"
        except Exception as exc:  # psutil missing or blocked: report unknown, never assume free memory.
            source["ram"] = f"unavailable: {type(exc).__name__}"
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            vram = pynvml.nvmlDeviceGetMemoryInfo(handle).free / 2**20
            source["vram"] = "pynvml"
        except Exception as exc:
            source["vram"] = f"unavailable: {type(exc).__name__}"
        return ResourceSample(ram_free_mb=ram, vram_free_mb=vram, source=source)
