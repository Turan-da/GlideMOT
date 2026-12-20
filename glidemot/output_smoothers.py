# -*- coding: utf-8 -*-
"""Output smoothers used as controls: EMA and One Euro.

They answer the question why the tracker output is not simply filtered. Both
smoothers run on exactly the same tracker output and are measured with the
same RJ. The difference to GlideMOT is where they act:

    GlideMOT        changes R inside the Kalman filter
    this module     adds a second filter after the Kalman output, which adds lag

This is the jitter-lag trade-off described for the One Euro filter: less
jitter costs more lag.

Design
------
1. The four box parameters (cx, cy, w, h) are filtered independently and
   converted back to xyxy. Filtering xyxy directly would treat the two
   strongly correlated corners separately and distort width and height. One
   filter per degree of freedom is also the standard use of One Euro, and
   GSI filters (x, y, w, h) too (`boxmot/postprocessing/gsi.py`).

2. A track is reset when it breaks. When an ID reappears after being lost,
   the frame numbers are not consecutive; smoothing across the gap would drag
   the old position towards the new one. Beyond `max_gap` the filter restarts
   from the new observation.

3. Strictly causal: both use only the current and past frames, as online MOT
   requires (unlike GSI, which needs the whole track).

Calibration
-----------
The smoothers are not run at recommended settings; their parameters are swept
until they give the same jitter reduction as GlideMOT, and then the accuracy
and lag are compared at that matched jitter.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

__all__ = ["EMASmoother", "OneEuroSmoother", "make_smoother"]


def _xyxy_to_cxcywh(b: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1],
                    dtype=np.float64)


def _cxcywh_to_xyxy(v: np.ndarray) -> np.ndarray:
    cx, cy, w, h = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h],
                    dtype=np.float64)


class _BaseSmoother:
    """Online smoother with state per track id.

    Subclasses implement `_step(state, x, dt) -> (y, new_state)`.
    """

    def __init__(self, fps: float = 30.0, max_gap: int = 1):
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"fps must be finite and positive, got {fps!r}")
        if max_gap < 1:
            raise ValueError(f"max_gap must be >= 1, got {max_gap!r}")
        self.fps = float(fps)
        self.max_gap = int(max_gap)
        self._state: Dict[int, dict] = {}
        self._last_frame: Dict[int, int] = {}

    def reset(self) -> None:
        self._state.clear()
        self._last_frame.clear()

    def _step(self, state: Optional[dict], x: np.ndarray,
              dt: float) -> Tuple[np.ndarray, dict]:
        raise NotImplementedError

    def smooth(self, frame_id: int, track_id: int,
               box_xyxy: np.ndarray) -> np.ndarray:
        """Return the smoothed xyxy. The first frame of a track, or a break longer than max_gap, returns the input."""
        x = _xyxy_to_cxcywh(box_xyxy)
        prev_f = self._last_frame.get(track_id)
        gap = None if prev_f is None else (frame_id - prev_f)
        if gap is None or gap < 1 or gap > self.max_gap:
            state = None                      # new track or a break: restart
        else:
            state = self._state.get(track_id)
        dt = 1.0 / self.fps if gap is None else max(gap, 1) / self.fps
        y, new_state = self._step(state, x, dt)
        self._state[track_id] = new_state
        self._last_frame[track_id] = int(frame_id)
        return _cxcywh_to_xyxy(y)


class EMASmoother(_BaseSmoother):
    """Exponential moving average: `s_t = α·x_t + (1−α)·s_{t−1}`.

    α = 1 means no smoothing (used as a check); a smaller α smooths more and lags
    more.
    """

    def __init__(self, alpha: float, fps: float = 30.0, max_gap: int = 1):
        super().__init__(fps=fps, max_gap=max_gap)
        if not math.isfinite(alpha) or not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
        self.alpha = float(alpha)

    def _step(self, state, x, dt):
        if state is None:
            return x.copy(), {"s": x.copy()}
        s = self.alpha * x + (1.0 - self.alpha) * state["s"]
        return s, {"s": s}


class OneEuroSmoother(_BaseSmoother):
    """1€ filter (Casiez, Roussel & Vogel, CHI 2012).

    Adaptive low-pass: a low cutoff (strong smoothing) for slow targets and a
    higher cutoff (less lag) for fast ones.

        dx_hat_t = LowPass(dx_t, α(d_cutoff))
        cutoff   = min_cutoff + β·|dx_hat_t|
        x_hat_t  = LowPass(x_t, α(cutoff))
        α(c)     = 1 / (1 + τ/Δt),   τ = 1/(2π·c)

    A smaller `min_cutoff` smooths more; `beta` sets how much the smoothing drops
    when the target moves. Following the paper: tune min_cutoff with β = 0 first,
    then raise β to reduce lag.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0,
                 d_cutoff: float = 1.0, fps: float = 30.0, max_gap: int = 1):
        super().__init__(fps=fps, max_gap=max_gap)
        for name, v in (("min_cutoff", min_cutoff), ("d_cutoff", d_cutoff)):
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {v!r}")
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError(f"beta must be finite and non-negative, got {beta!r}")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def _step(self, state, x, dt):
        if state is None:
            # first frame: no derivative yet, return the input and keep it as the initial value
            return x.copy(), {"x": x.copy(), "dx": np.zeros_like(x)}
        dx = (x - state["x"]) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * state["dx"]
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = np.array([self._alpha(float(c), dt) for c in cutoff],
                     dtype=np.float64)
        x_hat = a * x + (1.0 - a) * state["x"]
        return x_hat, {"x": x_hat, "dx": dx_hat}


def make_smoother(kind: str, fps: float = 30.0, **kwargs) -> _BaseSmoother:
    """Build a smoother by name: `ema` / `oneeuro` / `none`."""
    k = kind.lower()
    if k == "ema":
        return EMASmoother(fps=fps, **kwargs)
    if k in ("oneeuro", "one_euro", "1euro"):
        return OneEuroSmoother(fps=fps, **kwargs)
    if k == "none":
        return EMASmoother(alpha=1.0, fps=fps)      # α = 1 is the identity (used as a check)
    raise KeyError(f"unknown smoother '{kind}'; available: ema / oneeuro / none")
