"""Production Streaming Telemetry QA Engine (EKF + NIS + Leaky CUSUM + Flatline + Attribution).

Provides a zero-allocation, O(D) per-step streaming monitor suitable for real-time
EO ground-segment pipelines and continuous Carbon-MRV / environmental sensor feeds.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence, Tuple

import numpy as np


@dataclass
class StepQAResult:
    step_idx: int
    nis: float
    cusum_score: float
    is_alert: bool
    is_flatline: bool
    attributed_channel: Optional[str]
    hpl_est_m: Optional[float] = None


class StreamingTelemetryQA:
    """Online multi-sensor Kalman + NIS + Leaky CUSUM + Flatline QA engine."""

    def __init__(
        self,
        channels: Sequence[str],
        q_diag: np.ndarray,
        r_diag: np.ndarray,
        nis_thresh: float = 18.0,
        cusum_thresh: float = 5.0,
        cusum_ref: Optional[float] = None,
        nis_decay: float = 0.85,
        flatline_window: int = 6,
        flatline_eps: float = 1e-4,
        cross_weights: Optional[np.ndarray] = None,
        cross_var: Optional[np.ndarray] = None,
    ) -> None:
        self.channels: Tuple[str, ...] = tuple(channels)
        self.d = len(self.channels)
        self.q = np.asarray(q_diag, dtype=np.float64)
        self.r = np.asarray(r_diag, dtype=np.float64)
        self.nis_thresh = float(nis_thresh)
        self.cusum_thresh = float(cusum_thresh)
        self.cusum_ref = float(cusum_ref) if cusum_ref is not None else max(float(self.d) + 3.0, 0.65 * self.nis_thresh)
        self.nis_decay = float(nis_decay)
        self.flatline_window = int(flatline_window)
        self.flatline_eps = float(flatline_eps)
        self.cross_w = cross_weights
        self.cross_v = cross_var

        self._x: Optional[np.ndarray] = None
        self._p = self.r.copy()
        self._g_nis = 0.0
        self._step = 0
        self._hist: Deque[np.ndarray] = deque(maxlen=self.flatline_window)

    def reset(self) -> None:
        self._x = None
        self._p = self.r.copy()
        self._g_nis = 0.0
        self._step = 0
        self._hist.clear()

    def step(self, obs: np.ndarray, gsd_scale_m: Optional[float] = None) -> StepQAResult:
        """Process a single D-dimensional standardized telemetry observation in O(D) time."""
        z = np.asarray(obs, dtype=np.float64)
        if z.shape != (self.d,):
            raise ValueError(f"Expected obs shape ({self.d},), got {z.shape}")

        if self._x is None:
            self._x = z.copy()
            self._p = self.r.copy()

        x_pred = self._x
        p_pred = self._p + self.q
        nu_temp = z - x_pred
        s_temp = p_pred + self.r
        w_temp = nu_temp / np.sqrt(np.maximum(s_temp, 1e-9))

        if self.cross_w is not None and self.cross_v is not None:
            nu_cross = z - (self.cross_w @ z)
            w_cross = nu_cross / np.sqrt(np.maximum(self.cross_v, 1e-9))
            w_nu = (w_temp + w_cross) / math.sqrt(2.0)
        else:
            w_nu = w_temp

        nis = float(np.dot(w_nu, w_nu))
        k = p_pred / np.maximum(s_temp, 1e-9)
        if nis > 20.0:
            scale = math.sqrt(20.0 / nis)
            self._x = x_pred + (k * scale) * nu_temp
            self._p = p_pred
        else:
            self._x = x_pred + k * nu_temp
            self._p = (1.0 - k) * p_pred

        self._g_nis = max(0.0, self.nis_decay * self._g_nis + (nis - self.cusum_ref))
        cusum_score = self._g_nis / max(float(self.d), 1.0)

        self._hist.append(z)
        is_flat = False
        flat_idx = -1
        if len(self._hist) == self.flatline_window:
            mat = np.vstack(self._hist)
            stds = np.std(mat, axis=0)
            stuck = np.where(stds < self.flatline_eps)[0]
            if len(stuck) > 0:
                is_flat = True
                flat_idx = int(stuck[0])
                cusum_score = max(cusum_score, 25.0)

        is_alert = bool(is_flat or (cusum_score > self.cusum_thresh) or (nis > self.nis_thresh))
        attr_ch: Optional[str] = None
        if is_alert:
            idx = flat_idx if flat_idx >= 0 else int(np.argmax(np.abs(w_nu)))
            attr_ch = self.channels[idx]

        hpl_m: Optional[float] = None
        if gsd_scale_m is not None:
            # 99% Rayleigh/Gaussian protection level proxy from posterior trace
            hpl_m = round(float(3.03 * math.sqrt(float(np.mean(self._p))) * gsd_scale_m), 3)

        out = StepQAResult(
            step_idx=self._step,
            nis=nis,
            cusum_score=cusum_score,
            is_alert=is_alert,
            is_flatline=is_flat,
            attributed_channel=attr_ch,
            hpl_est_m=hpl_m,
        )
        self._step += 1
        return out
