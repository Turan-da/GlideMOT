# -*- coding: utf-8 -*-
"""Response lag: the second axis next to jitter.

RJ penalises jitter but not delay. Any low-pass filter lowers RJ at the cost
of an output that trails the true motion; this is the jitter-lag trade-off
described for the 1€ filter (Casiez et al., CHI 2012). Reporting RJ alone
would not separate smoothing from sluggishness, so this module adds a second
axis.

Definition
----------
For each matched track segment: which time of the ground truth does the
output of this frame resemble most?

    E(τ) = mean_t ‖ c_pred(t) − c_gt(t − τ) ‖
    τ*   = argmin_τ E(τ)

`c_gt` is linearly interpolated at non-integer times. τ* > 0 means the output
lags the ground truth by τ* frames (multiply by 1000/fps for milliseconds).

Two thresholds
--------------
1. There must be motion. For a still target E(τ) is flat and the argmin is
   noise, so the mean ground-truth displacement in the segment must be at
   least `min_speed` (default 0.5 px/frame).
2. The segment must be long enough: at least `min_len` consecutive frames
   (default 20).

Segments removed by the thresholds are counted and returned with the result.

Expected difference from output smoothers
-----------------------------------------
* An EMA `s_t = αx_t + (1−α)s_{t−1}` is a first-order low-pass without a
  motion model; its low-frequency group delay is (1−α)/α frames.
* The Kalman filter has a velocity state. A larger R makes it rely more on
  the prediction, which extrapolates the velocity, so constant-velocity motion
  gives no steady-state lag.

Implementation
--------------
Kept separate from `stability_mot`, so adding this metric does not touch the
RJ code. The matching reuses its `match_all_frames` / `admissible_pairs`, so
Lag and RJ use the same identity correspondence.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .stability_mot import match_all_frames

__all__ = ["sequence_lag", "aggregate_lag"]

DEFAULT_TAUS = np.round(np.arange(-2.0, 3.0 + 1e-9, 0.05), 4)


def _center(b: np.ndarray) -> np.ndarray:
    return np.array([0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])],
                    dtype=np.float64)


def _segments(frames: List[int]) -> List[List[int]]:
    """Split a list of frame numbers into consecutive runs (frame numbers must increase by 1)."""
    out: List[List[int]] = []
    cur: List[int] = []
    for f in frames:
        if cur and f != cur[-1] + 1:
            out.append(cur)
            cur = []
        cur.append(f)
    if cur:
        out.append(cur)
    return out


def _best_tau(cp: np.ndarray, gt_f: np.ndarray, gt_c: np.ndarray,
              frames: np.ndarray, taus: np.ndarray
              ) -> Optional[Tuple[float, float]]:
    """Search the τ grid for the smallest mean distance. Returns (τ*, E(τ*)), or None without valid samples.

    Only times where `t − τ` lies inside the ground-truth frame range are used,
    so that np.interp does not extend the end values as constants (that would
    lower E at both ends).
    """
    lo, hi = float(gt_f[0]), float(gt_f[-1])
    best = None
    for tau in taus:
        q = frames - tau
        m = (q >= lo) & (q <= hi)
        if m.sum() < 5:
            continue
        gx = np.interp(q[m], gt_f, gt_c[:, 0])
        gy = np.interp(q[m], gt_f, gt_c[:, 1])
        e = float(np.mean(np.hypot(cp[m, 0] - gx, cp[m, 1] - gy)))
        if best is None or e < best[1]:
            best = (float(tau), e)
    return best


def sequence_lag(pred: Dict[int, Dict[int, np.ndarray]],
                 gt: Dict[int, Dict[int, np.ndarray]],
                 iou_thr: float = 0.5,
                 min_len: int = 20,
                 min_speed: float = 0.5,
                 taus: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Response lag of one sequence.

    pred / gt: {frame_id: {id: [x1, y1, x2, y2]}}
    Returns a flat dict with the weighted mean, the median, and the number of
    segments removed by the thresholds.
    """
    taus = DEFAULT_TAUS if taus is None else np.asarray(taus, dtype=float)
    pairs_by_frame = match_all_frames(pred, gt, iou_thr)

    # collect the (tid, gid) correspondence per frame and keep runs with a stable identity
    link: Dict[Tuple[int, int], List[int]] = {}
    for f, m in pairs_by_frame.items():
        for tid, gid in m.items():
            link.setdefault((int(tid), int(gid)), []).append(int(f))

    lags: List[float] = []
    weights: List[float] = []
    n_seg_total = n_seg_short = n_seg_slow = n_seg_nofit = 0

    for (tid, gid), fs in link.items():
        for seg in _segments(sorted(fs)):
            n_seg_total += 1
            if len(seg) < min_len:
                n_seg_short += 1
                continue
            frames = np.asarray(seg, dtype=float)
            cp = np.asarray([_center(pred[f][tid]) for f in seg])
            cg = np.asarray([_center(gt[f][gid]) for f in seg])

            step = np.hypot(*(np.diff(cg, axis=0).T))
            if float(step.mean()) < min_speed:
                n_seg_slow += 1              # almost still: the time shift cannot be identified
                continue

            got = _best_tau(cp, frames, cg, frames, taus)
            if got is None:
                n_seg_nofit += 1
                continue
            lags.append(got[0])
            weights.append(float(len(seg)))

    out: Dict[str, float] = {
        "n_seg_total": float(n_seg_total),
        "n_seg_used": float(len(lags)),
        "n_seg_short": float(n_seg_short),
        "n_seg_slow": float(n_seg_slow),
        "n_seg_nofit": float(n_seg_nofit),
    }
    if lags:
        a = np.asarray(lags, dtype=float)
        w = np.asarray(weights, dtype=float)
        out["Lag_mean"] = float(np.average(a, weights=w))   # weighted by segment length
        out["Lag_median"] = float(np.median(a))
        out["Lag_p95"] = float(np.percentile(a, 95))
    else:
        out["Lag_mean"] = out["Lag_median"] = out["Lag_p95"] = float("nan")
    return out


def aggregate_lag(per_seq: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Aggregate over sequences: unweighted mean of the lag over sequences (as for RJ), counts as sums."""
    out: Dict[str, float] = {}
    for k in ("Lag_mean", "Lag_median", "Lag_p95"):
        vals = [v[k] for v in per_seq.values()
                if k in v and np.isfinite(v[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
        out[f"n_seqs_{k}"] = float(len(vals))
    for k in ("n_seg_total", "n_seg_used", "n_seg_short",
              "n_seg_slow", "n_seg_nofit"):
        out[k] = float(sum(v.get(k, 0.0) for v in per_seq.values()))
    return out
