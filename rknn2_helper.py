# -*- coding: utf-8 -*-
"""Thin helpers around official rknn_toolkit_lite2 (RKNNLite).

On-device RK3576 NPU via the official Python package (no ctypes binding).
This module provides: platform checks, model load, and timed inference.
"""
from __future__ import annotations

import os
import platform
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

DEVICE_COMPATIBLE_NODE = "/proc/device-tree/compatible"


def get_host() -> str:
    """Return SoC name on aarch64 Linux, else ``system-machine`` string."""
    system = platform.system()
    machine = platform.machine()
    os_machine = f"{system}-{machine}"
    if os_machine != "Linux-aarch64":
        return os_machine
    try:
        with open(DEVICE_COMPATIBLE_NODE, "r", encoding="utf-8", errors="ignore") as f:
            compat = f.read()
    except OSError as e:
        raise RuntimeError(f"cannot read {DEVICE_COMPATIBLE_NODE}: {e}") from e
    if "rk3576" in compat:
        return "RK3576"
    if "rk3588" in compat:
        return "RK3588"
    if "rk3562" in compat:
        return "RK3562"
    if "rk3566" in compat or "rk3568" in compat:
        return "RK3566_RK3568"
    return "UNKNOWN_AARCH64"


def require_rk3576() -> str:
    """Ensure we are on RK3576; return host name."""
    host = get_host()
    if host != "RK3576":
        raise RuntimeError(
            f"This notebook targets RK3576 onboard NPU, current host={host}. "
            "Check /proc/device-tree/compatible."
        )
    return host


def require_rknnlite():
    """Import RKNNLite or raise a clear error."""
    try:
        from rknnlite.api import RKNNLite
    except ImportError as e:
        raise ImportError(
            "rknn_toolkit_lite2 is not installed. "
            "On the board: pip install the matching "
            "rknn_toolkit_lite2-*-cp311-*-aarch64.whl "
            "(align with librknnrt, e.g. v2.5.0)."
        ) from e
    return RKNNLite


class Rknn2Model:
    """Context-manager wrapper around RKNNLite for notebooks.

    Usage::

        with Rknn2Model("model.rknn") as m:
            outs, ms = m.infer_timed([x], runs=3)
    """

    def __init__(
        self,
        model_path: str,
        core_mask: Optional[int] = None,
        verbose: bool = False,
    ):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        RKNNLite = require_rknnlite()
        self._RKNNLite = RKNNLite
        self.path = model_path
        self.rknn = RKNNLite(verbose=verbose)
        ret = self.rknn.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError(f"load_rknn({model_path}) failed: {ret}")
        if core_mask is None:
            # RK3576 / RK3588: pick core0 by default (same as lite2 official demos)
            core_mask = getattr(RKNNLite, "NPU_CORE_0", None)
        if core_mask is not None:
            ret = self.rknn.init_runtime(core_mask=core_mask)
        else:
            ret = self.rknn.init_runtime()
        if ret != 0:
            self.rknn.release()
            raise RuntimeError(f"init_runtime failed: {ret}")

    def infer(
        self,
        inputs: Sequence[np.ndarray],
        data_format: Optional[Sequence[str]] = None,
    ) -> List[np.ndarray]:
        # Default NHWC for the usual vision uint8/float NHWC tensors in these notebooks.
        if data_format is None:
            data_format = ["nhwc"] * len(inputs)
        outs = self.rknn.inference(
            inputs=list(inputs),
            data_format=list(data_format),
        )
        if outs is None:
            raise RuntimeError("inference returned None")
        return outs

    def infer_timed(
        self,
        inputs: Sequence[np.ndarray],
        runs: int = 1,
        warmup: int = 1,
        report: bool = True,
        name: Optional[str] = None,
        data_format: Optional[Sequence[str]] = None,
    ) -> Tuple[List[np.ndarray], float]:
        """Run inference ``runs`` times after ``warmup``; return (last_outs, best_ms).

        When ``report`` is True, print a short latency summary (best / avg / FPS).
        """
        for _ in range(max(warmup, 0)):
            self.infer(inputs, data_format=data_format)
        times: List[float] = []
        outs: List[np.ndarray] = []
        for _ in range(max(runs, 1)):
            t0 = time.perf_counter()
            outs = self.infer(inputs, data_format=data_format)
            times.append((time.perf_counter() - t0) * 1000.0)
        best = min(times) if times else float("inf")
        if report:
            print_npu_perf(name or os.path.basename(self.path), times)
        return outs, best

    def release(self) -> None:
        if getattr(self, "rknn", None) is not None:
            self.rknn.release()
            self.rknn = None

    def close(self) -> None:
        self.release()

    def __enter__(self) -> "Rknn2Model":
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:  # noqa: BLE001
            pass


def print_npu_perf(name: str, times_ms: Sequence[float], extra: str = "") -> None:
    """Print a short inference latency summary for demo output."""
    times = [float(t) for t in times_ms]
    if not times:
        print(f"latency ({name}): no runs")
        return
    best = min(times)
    avg = sum(times) / len(times)
    worst = max(times)
    fps = 1000.0 / avg if avg > 0 else 0.0
    print(f"latency ({name}): best {best:.2f} ms | avg {avg:.2f} ms | "
          f"worst {worst:.2f} ms | ~{fps:.1f} FPS  (n={len(times)})")
    if extra:
        print(f"  {extra}")


def check_env(expect_host: str = "RK3576") -> dict:
    """Print / return a small env summary for notebook step 0."""
    RKNNLite = require_rknnlite()
    host = get_host()
    info = {
        "host": host,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "rknnlite": getattr(RKNNLite, "__module__", "rknnlite.api"),
    }
    print(f"host={host}  python={info['python']}  machine={info['machine']}")
    print("rknn_toolkit_lite2: OK (RKNNLite importable)")
    if expect_host and host != expect_host:
        raise RuntimeError(f"expected host={expect_host}, got {host}")
    return info
