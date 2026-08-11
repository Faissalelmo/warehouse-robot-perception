"""Latency measurement for the exported inference backends.

Getting these numbers right matters more than getting them low. GPU work
is asynchronous, so a naive `time.perf_counter()` around a forward pass
measures queue submission, not execution. Every timing here brackets the
call with `torch.cuda.synchronize()` and discards warmup iterations, so
what is reported is real end-to-end latency.

Percentiles are reported rather than a bare mean: for a robot perception
loop the tail is what determines whether a frame deadline is missed.
"""

from __future__ import annotations

import statistics as st
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class LatencyResult:
    backend: str
    precision: str
    iterations: int
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    fps: float
    peak_vram_mb: float | None = None

    def as_dict(self) -> dict:
        d = {
            "backend": self.backend,
            "precision": self.precision,
            "iterations": self.iterations,
            "mean_ms": round(self.mean_ms, 2),
            "p50_ms": round(self.p50_ms, 2),
            "p90_ms": round(self.p90_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "p99_ms": round(self.p99_ms, 2),
            "min_ms": round(self.min_ms, 2),
            "max_ms": round(self.max_ms, 2),
            "std_ms": round(self.std_ms, 2),
            "fps": round(self.fps, 1),
        }
        if self.peak_vram_mb is not None:
            d["peak_vram_mb"] = round(self.peak_vram_mb, 1)
        return d


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def time_calls(
    fn,
    backend: str,
    precision: str,
    iterations: int = 200,
    warmup: int = 30,
) -> LatencyResult:
    """Time `fn` accurately on the GPU.

    `warmup` iterations are run and thrown away first: the first calls
    pay for CUDA context setup, kernel autotuning and TensorRT engine
    deserialisation, none of which recur in steady state.
    """
    import torch

    cuda = torch.cuda.is_available()

    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    samples: list[float] = []
    for _ in range(iterations):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()   # do not stop the clock on an async queue
        samples.append((time.perf_counter() - t0) * 1000.0)

    peak = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if cuda else None
    mean = st.mean(samples)

    return LatencyResult(
        backend=backend,
        precision=precision,
        iterations=iterations,
        mean_ms=mean,
        p50_ms=percentile(samples, 50),
        p90_ms=percentile(samples, 90),
        p95_ms=percentile(samples, 95),
        p99_ms=percentile(samples, 99),
        min_ms=min(samples),
        max_ms=max(samples),
        std_ms=st.pstdev(samples),
        fps=1000.0 / mean if mean > 0 else 0.0,
        peak_vram_mb=peak,
    )


def speedup_table(results: list[LatencyResult]) -> list[dict]:
    """Annotate each result with its speedup over the slowest backend."""
    if not results:
        return []
    baseline = max(r.mean_ms for r in results)
    rows = []
    for r in results:
        d = r.as_dict()
        d["speedup_vs_slowest"] = round(baseline / r.mean_ms, 2) if r.mean_ms else None
        rows.append(d)
    return rows
