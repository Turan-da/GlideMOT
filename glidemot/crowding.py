# -*- coding: utf-8 -*-
"""Crowding signals used for offline validation and ablation studies.

The existing ``baseline_proxies`` module intentionally contains only the
cheap detection-vs-detection proxies used by the historical experiments.  This
module keeps literature-aligned signals separate so that an experiment cannot
silently call a proxy an AMN or MapTrack reproduction.

The functions here are pure NumPy helpers.  They do not know anything about a
tracker, Kalman state, confidence thresholds, or ground truth.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def _boxes(value: np.ndarray, name: str) -> np.ndarray:
    """Validate and return an ``N x 4`` ``float64`` box view."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"{name} must have shape (N, >=4), got {arr.shape}")
    if not np.all(np.isfinite(arr[:, :4])):
        raise ValueError(f"{name} contains non-finite coordinates")
    return arr[:, :4]


def _areas(boxes: np.ndarray) -> np.ndarray:
    return np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1], 0.0, None
    )


def pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Return the pairwise IoU matrix with rows from ``boxes_a``."""
    a = _boxes(boxes_a, "boxes_a")
    b = _boxes(boxes_b, "boxes_b")
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
    union = _areas(a)[:, None] + _areas(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)


def pairwise_ioi(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Return intersection-over-the-area-of-the-row-box (IoI).

    IoI is intentionally asymmetric.  It is the convention used by MapTrack
    when it asks how much of a candidate/track box is covered by another box.
    """
    a = _boxes(boxes_a, "boxes_a")
    b = _boxes(boxes_b, "boxes_b")
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
    return np.divide(
        inter,
        _areas(a)[:, None],
        out=np.zeros_like(inter),
        where=_areas(a)[:, None] > 0.0,
    )


def max_prediction_overlap(
    pred_boxes: np.ndarray,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """AMN Eq. (3): max IoU of each prediction with another prediction.

    The optional valid mask excludes stale or tentative tracks from the
    neighborhood while retaining a value for every input row.
    """
    p = _boxes(pred_boxes, "pred_boxes")
    if len(p) < 2:
        return np.zeros(len(p), dtype=np.float64)
    if valid is None:
        mask = np.ones(len(p), dtype=bool)
    else:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != (len(p),):
            raise ValueError("valid must have shape (N,)")
    out = pairwise_iou(p, p)
    out[:, ~mask] = 0.0
    out[~mask, :] = 0.0
    np.fill_diagonal(out, 0.0)
    return out.max(axis=1)


def sum_prediction_occupancy(
    pred_boxes: np.ndarray,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Return continuous prediction-map occupancy from *other* tracks.

    MapTrack builds a raster map by adding one for every predicted track and
    divides the values inside each track box by that box's area.  This is the
    exact axis-aligned continuous analogue, except that the target track's
    self-contribution is removed here so that an isolated track has score
    zero.  Overlap is counted with multiplicity (unlike ``union_occupancy``),
    which preserves the semantics of a count map while avoiding raster
    resolution and boundary-rounding artifacts.
    """
    p = _boxes(pred_boxes, "pred_boxes")
    n = len(p)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    if valid is None:
        mask = np.ones(n, dtype=bool)
    else:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != (n,):
            raise ValueError("valid must have shape (N,)")
    pair = pairwise_ioi(p, p)
    pair[:, ~mask] = 0.0
    pair[~mask, :] = 0.0
    np.fill_diagonal(pair, 0.0)
    return pair.sum(axis=1)


def maptrack_prediction_occupancy(
    pred_boxes: np.ndarray,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Continuous reference for MapTrack's self-inclusive prediction map.

    MapTrack rasterizes every normal/predicted track, so an isolated valid
    track contributes one unit inside its own box.  Our tracker uses the
    self-excluded excess occupancy from sum_prediction_occupancy; this helper
    keeps the original convention available for an explicit reference
    comparison (isolated valid box -> 1.0).
    """
    p = _boxes(pred_boxes, "pred_boxes")
    values = sum_prediction_occupancy(p, valid)
    if len(p) == 0:
        return values
    if valid is None:
        mask = np.ones(len(p), dtype=bool)
    else:
        mask = np.asarray(valid, dtype=bool)
        if mask.shape != (len(p),):
            raise ValueError("valid must have shape (N,)")
    values = values.copy()
    values[mask & (_areas(p) > 0.0)] += 1.0
    return values


def deformation_risk(
    pred_box: np.ndarray,
    det_box: np.ndarray,
    *,
    tau: float = 0.25,
    mode: str = "symmetric",
) -> float:
    """Return a bounded detection-shape deformation score in ``[0, 1]``.

    ``pred_box`` is the KF prediction and ``det_box`` is its matched
    detection.  The symmetric mode uses ``abs(log(A_det/A_pred))`` so equal
    relative enlargement and shrinkage have the same risk.  ``shrink`` only
    responds when the detection is smaller than the prediction, matching the
    common occlusion/truncation case.  ``tau`` is the log-area change that
    reaches a score of one.

    This is deliberately a bounded smoothing proxy, not a claim to reproduce
    MapTrack's piecewise coefficients.  Keeping it here makes the geometry
    independently testable and prevents a zero/invalid-area box from
    producing NaNs in the Kalman update.
    """
    t = float(tau)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError("tau must be finite and positive")
    if mode not in ("symmetric", "shrink"):
        raise ValueError("mode must be 'symmetric' or 'shrink'")
    p = _boxes(np.asarray(pred_box).reshape(1, -1), "pred_box")[0]
    d = _boxes(np.asarray(det_box).reshape(1, -1), "det_box")[0]
    ap = float(_areas(p[None, :])[0])
    ad = float(_areas(d[None, :])[0])
    if ap <= 0.0 or ad <= 0.0:
        return 0.0
    ratio = ad / ap
    log_ratio = float(np.log(max(ratio, 1e-12)))
    if mode == "shrink" and ratio >= 1.0:
        return 0.0
    return float(np.clip(abs(log_ratio) / t, 0.0, 1.0))


def shape_deformation_risk(
    pred_box: np.ndarray,
    det_box: np.ndarray,
    *,
    tau: float = 0.25,
    mode: str = "symmetric",
) -> float:
    """Return a bounded width/height deformation score.

    The area-only score can miss a shape change when one side grows while the
    other shrinks, because their area ratios cancel.  This variant measures
    the two log side ratios separately and combines them by RMS.  It is a
    proposed smoothing proxy, not a reproduction of MapTrack coefficients.
    """
    t = float(tau)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError("tau must be finite and positive")
    if mode not in ("symmetric", "shrink"):
        raise ValueError("mode must be 'symmetric' or 'shrink'")
    p = _boxes(np.asarray(pred_box).reshape(1, -1), "pred_box")[0]
    d = _boxes(np.asarray(det_box).reshape(1, -1), "det_box")[0]
    pw = float(p[2] - p[0])
    ph = float(p[3] - p[1])
    dw = float(d[2] - d[0])
    dh = float(d[3] - d[1])
    if min(pw, ph, dw, dh) <= 0.0:
        return 0.0
    log_w = float(np.log(dw / pw))
    log_h = float(np.log(dh / ph))
    if mode == "shrink":
        log_w = max(-log_w, 0.0)
        log_h = max(-log_h, 0.0)
    magnitude = float(np.sqrt(0.5 * (log_w * log_w + log_h * log_h)))
    return float(np.clip(magnitude / t, 0.0, 1.0))


def amn_reference_scale(
    confidence: float,
    overlap: float,
    *,
    cap: float | None = None,
) -> float:
    """Numerically safe reference implementation of AMN Eq. (18).

    AMN writes the measurement-noise multiplier as (1-c)/(1-o).  This helper
    is intentionally separate from the smoothing tracker: the raw formula
    can be below one or approach infinity as o approaches one, while this
    project uses only multiplicative factors greater than or equal to one.
    """
    c = float(confidence)
    o = float(overlap)
    if not np.isfinite(c) or not np.isfinite(o):
        raise ValueError("confidence and overlap must be finite")
    c = float(np.clip(c, 0.0, 1.0))
    o = float(np.clip(o, 0.0, 1.0))
    if cap is not None:
        cap_value = float(cap)
        if not np.isfinite(cap_value) or cap_value <= 0.0:
            raise ValueError("cap must be finite and positive")
    else:
        cap_value = None
    value = (1.0 - c) / max(1.0 - o, np.finfo(np.float64).tiny)
    if cap_value is not None:
        value = min(value, cap_value)
    return float(value)


def maptrack_deformation_factor(
    area_ratio: float,
    *,
    coefficients: tuple[float, float, float] = (15.0, 9.0, 6.0),
) -> float:
    """Return MapTrack's reference piecewise deformation coefficient.

    The ratio is A_det / A_pred.  Explicit endpoint rules are used:
    [0,.6) -> c1, [.6,.7) -> c2, [.7,.8) -> c3, [.8,1.2] -> 1,
    (1.2,1.3] -> c3, (1.3,1.4] -> c2, (1.4,+inf) -> c1.

    The default coefficients (15, 9, 6) are the reported detection values.
    Passing (9, 6, 3) gives the reported prediction values.  This is a
    reference function only; production smoothing uses bounded risks.
    """
    d = float(area_ratio)
    if not np.isfinite(d) or d < 0.0:
        raise ValueError("area_ratio must be finite and non-negative")
    if len(coefficients) != 3:
        raise ValueError("coefficients must contain three values")
    c1, c2, c3 = (float(x) for x in coefficients)
    if any(not np.isfinite(x) or x < 0.0 for x in (c1, c2, c3)):
        raise ValueError("coefficients must be finite and non-negative")
    if d < 0.6 or d > 1.4:
        return c1
    if d < 0.7 or d > 1.3:
        return c2
    if d < 0.8 or d > 1.2:
        return c3
    return 1.0


def selective_crowding_risk(
    crowding: float,
    deformation: float,
    *,
    crowd_threshold: float = 0.0,
    crowd_cap: float = 1.0,
) -> float:
    """Combine crowding and deformation into a bounded smoothing risk.

    A crowded scene alone is not enough to distrust every detection.  The
    product gates crowding risk by the matched detection's deformation.
    Crowding may exceed one for a multiplicity occupancy map, so the
    threshold-to-cap transform is used instead of an IoU odds transform.
    """
    c = thresholded_fraction_risk(
        crowding, threshold=float(crowd_threshold), cap=float(crowd_cap)
    )
    d = float(deformation)
    if not np.isfinite(d):
        return 0.0
    return float(c * np.clip(d, 0.0, 1.0))


def map_prediction_overlap(
    pred_boxes: np.ndarray,
    det_boxes: np.ndarray,
    *,
    require_positive_match: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map AMN's prediction overlap to detections.

    AMN first computes one overlap value per KF prediction, then assigns the
    value to each detection whose IoU with that prediction is maximal.  The
    returned tuple is ``(overlap_per_detection, matched_prediction_index)``.
    With ``require_positive_match=True`` (the safer online default), a
    detection with zero IoU to every prediction receives zero and index ``-1``;
    this avoids treating an unrelated detection as the first prediction merely
    because ``argmax`` has to return something.
    """
    p = _boxes(pred_boxes, "pred_boxes")
    d = _boxes(det_boxes, "det_boxes")
    if len(d) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    if len(p) == 0:
        return np.zeros(len(d), dtype=np.float64), np.full(len(d), -1, dtype=np.int64)

    pred_overlap = max_prediction_overlap(p)
    det_pred_iou = pairwise_iou(d, p)
    indices = np.argmax(det_pred_iou, axis=1).astype(np.int64)
    best = det_pred_iou[np.arange(len(d)), indices]
    mapped = pred_overlap[indices].copy()
    if require_positive_match:
        unmatched = best <= 0.0
        mapped[unmatched] = 0.0
        indices[unmatched] = -1
    return np.clip(mapped, 0.0, 1.0), indices


def _union_area(rects: np.ndarray) -> float:
    """Exact area of a small axis-aligned rectangle union.

    A sweep over x intervals is sufficient here and avoids raster-resolution
    artifacts in the proposed continuous occupancy signal.
    """
    r = _boxes(rects, "rects")
    if len(r) == 0:
        return 0.0
    valid = (r[:, 2] > r[:, 0]) & (r[:, 3] > r[:, 1])
    r = r[valid]
    if len(r) == 0:
        return 0.0
    xs = np.unique(r[:, [0, 2]].reshape(-1))
    total = 0.0
    for left, right in zip(xs[:-1], xs[1:]):
        dx = float(right - left)
        if dx <= 0.0:
            continue
        active = r[(r[:, 0] < right) & (r[:, 2] > left)]
        if len(active) == 0:
            continue
        covered = 0.0
        # Reconstruct intervals directly; there are only 2*N endpoints.
        intervals = sorted((float(row[1]), float(row[3])) for row in active)
        cur_lo, cur_hi = intervals[0]
        for lo, hi in intervals[1:]:
            if lo > cur_hi:
                covered += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
            else:
                cur_hi = max(cur_hi, hi)
        covered += cur_hi - cur_lo
        total += dx * covered
    return float(total)


def union_occupancy(pred_boxes: np.ndarray) -> np.ndarray:
    """Continuous local crowding: area covered by other predictions / own area.

    Unlike a sum of pairwise IoUs, overlap from two neighbors is counted once.
    The result is bounded by one and is therefore suitable for a bounded R
    modulation.  This is a proposed variant, not a claim of reproducing
    MapTrack's raster prediction map.
    """
    p = _boxes(pred_boxes, "pred_boxes")
    out = np.zeros(len(p), dtype=np.float64)
    for i, target in enumerate(p):
        area = float(_areas(target[None, :])[0])
        if area <= 0.0 or len(p) < 2:
            continue
        others = p[np.arange(len(p)) != i].copy()
        # Clip neighbors to the target before taking their union.
        others[:, 0] = np.maximum(others[:, 0], target[0])
        others[:, 1] = np.maximum(others[:, 1], target[1])
        others[:, 2] = np.minimum(others[:, 2], target[2])
        others[:, 3] = np.minimum(others[:, 3], target[3])
        out[i] = np.clip(_union_area(others) / area, 0.0, 1.0)
    return out


def map_prediction_occupancy(
    pred_boxes: np.ndarray,
    det_boxes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map ``union_occupancy`` from predictions to detections by IoU."""
    p = _boxes(pred_boxes, "pred_boxes")
    d = _boxes(det_boxes, "det_boxes")
    if len(d) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    if len(p) == 0:
        return np.zeros(len(d), dtype=np.float64), np.full(len(d), -1, dtype=np.int64)
    values = union_occupancy(p)
    scores = pairwise_iou(d, p)
    indices = np.argmax(scores, axis=1).astype(np.int64)
    best = scores[np.arange(len(d)), indices]
    values = values[indices].copy()
    values[best <= 0.0] = 0.0
    indices[best <= 0.0] = -1
    return values, indices


def area_deformation(pred_boxes: np.ndarray, det_boxes: np.ndarray) -> np.ndarray:
    """Symmetric area deformation ``abs(log(A_det / A_pred))`` after IoU map."""
    p = _boxes(pred_boxes, "pred_boxes")
    d = _boxes(det_boxes, "det_boxes")
    if len(d) == 0:
        return np.zeros(0, dtype=np.float64)
    if len(p) == 0:
        return np.zeros(len(d), dtype=np.float64)
    scores = pairwise_iou(d, p)
    indices = np.argmax(scores, axis=1)
    best = scores[np.arange(len(d)), indices]
    ap = _areas(p)[indices]
    ad = _areas(d)
    out = np.zeros(len(d), dtype=np.float64)
    valid = (best > 0.0) & (ap > 0.0) & (ad > 0.0)
    out[valid] = np.abs(np.log(np.maximum(ad[valid], 1e-12) /
                               np.maximum(ap[valid], 1e-12)))
    return out


def selective_occupancy_signal(
    pred_boxes: np.ndarray,
    det_boxes: np.ndarray,
    *,
    deformation_tau: float = 0.25,
) -> np.ndarray:
    """Crowding signal active only when the matched detection is deformed.

    ``rho`` describes the local crowding context; the clipped deformation term
    prevents every clean detection in a crowded scene from being down-weighted.
    This is a proposed smoothing-oriented signal, not a literature formula.
    """
    tau = float(deformation_tau)
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError("deformation_tau must be finite and positive")
    rho, _ = map_prediction_occupancy(pred_boxes, det_boxes)
    deformation = area_deformation(pred_boxes, det_boxes)
    return rho * np.clip(deformation / tau, 0.0, 1.0)


def normalized_overlap_risk(overlap: float, cap: float = 0.8) -> float:
    """Bounded monotone version of the AMN overlap factor."""
    c = float(cap)
    if not np.isfinite(c) or not (0.0 < c < 1.0):
        raise ValueError("cap must be finite and in (0, 1)")
    o = float(overlap)
    if not np.isfinite(o):
        return 0.0
    o = min(max(o, 0.0), c)
    odds = o / max(1.0 - o, 1e-12)
    cap_odds = c / (1.0 - c)
    return float(np.clip(odds / cap_odds, 0.0, 1.0))


def thresholded_overlap_risk(
    overlap: float,
    *,
    threshold: float = 0.0,
    cap: float = 0.8,
) -> float:
    """Bounded overlap risk with a zero-risk crowding threshold.

    The raw AMN-like odds transform is useful for ranking, but mild overlap
    is common even in ordinary scenes.  This helper maps values at or below
    ``threshold`` to zero and ``cap`` to one while preserving monotonicity in
    between.  It is continuous at the threshold and remains finite at all
    valid inputs.
    """
    c = float(cap)
    t = float(threshold)
    if not np.isfinite(t) or not (0.0 <= t < c):
        raise ValueError("threshold must be finite and satisfy 0 <= threshold < cap")
    raw = normalized_overlap_risk(overlap, c)
    floor = normalized_overlap_risk(t, c)
    if raw <= floor:
        return 0.0
    return float(np.clip((raw - floor) / max(1.0 - floor, 1e-12), 0.0, 1.0))


def thresholded_fraction_risk(
    value: float,
    *,
    threshold: float = 0.0,
    cap: float = 1.0,
) -> float:
    """Bounded linear risk for occupancy values that may exceed one.

    Unlike IoU, a prediction-map occupancy is a sum of covering tracks and
    can legitimately be greater than one.  This helper therefore uses a
    linear threshold-to-cap mapping instead of an odds transform.
    """
    t = float(threshold)
    c = float(cap)
    if (not np.isfinite(t) or not np.isfinite(c)
            or t < 0.0 or c <= t):
        raise ValueError("require finite 0 <= threshold < cap")
    v = float(value)
    if not np.isfinite(v) or v <= t:
        return 0.0
    return float(np.clip((v - t) / (c - t), 0.0, 1.0))


def ema_log_scale(
    previous_log: float | None,
    target_scale: float,
    alpha: float,
    gap: int = 1,
) -> float:
    """Smooth a positive scale in log space; alpha is the update weight."""
    a = float(alpha)
    if not np.isfinite(a) or not (0.0 < a <= 1.0):
        raise ValueError("alpha must be finite and in (0, 1]")
    target = float(target_scale)
    if not np.isfinite(target) or target < 1.0:
        raise ValueError("target_scale must be finite and >= 1")
    target_log = float(np.log(target))
    if previous_log is None or not np.isfinite(previous_log):
        return target_log
    steps = max(int(gap), 1)
    effective = 1.0 - (1.0 - a) ** steps
    return float((1.0 - effective) * float(previous_log)
                 + effective * target_log)


__all__ = [
    "amn_reference_scale",
    "area_deformation",
    "deformation_risk",
    "ema_log_scale",
    "map_prediction_occupancy",
    "map_prediction_overlap",
    "maptrack_prediction_occupancy",
    "maptrack_deformation_factor",
    "max_prediction_overlap",
    "normalized_overlap_risk",
    "pairwise_ioi",
    "pairwise_iou",
    "selective_crowding_risk",
    "selective_occupancy_signal",
    "shape_deformation_risk",
    "sum_prediction_occupancy",
    "thresholded_fraction_risk",
    "thresholded_overlap_risk",
    "union_occupancy",
]
