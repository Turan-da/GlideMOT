# -*- coding: utf-8 -*-
"""Candidate-cluster dispersion: the source of signal ① (computed offline, separate from tracking).

What it measures
----------------
A detector produces several candidate boxes for the same person, and NMS
reduces them to one. With a looser NMS (the loose pool of the paper:
conf >= 0.01, NMS 0.95) the near-duplicate boxes are kept. How far their
centres spread is the detector's own disagreement about where the person is:

    spread out  ->  unclear boundary (occlusion, blur, truncation)  ->  the box position is likely off
    tight       ->  clear boundary                                  ->  the box can be trusted

Measured on MOT17 / MOT20 half-val against ground truth (owned clusters,
error normalised by box height), the median centre error of the box rises
with the dispersion bin: MOT17 1.7 -> 3.3 -> 5.3 -> 5.0 %, MOT20
2.8 -> 3.4 -> 6.3 -> 8.8 -> 13.3 % (`experiments/signal_probes.py`,
Fig. 3 of the paper).

Why offline and separate
------------------------
The dispersion depends only on the detections, not on the track state, so it
is computed once per sequence and can be checked without a tracker.

Only the raw dispersion d in pixels is returned, without normalisation: the
denominator must be the height of the Kalman-predicted box (ByteTrack's R0 is
`0.05 * mean[3]`, see `xyah_kf._get_measurement_noise_std`), which is only
known while tracking. Normalising by the detection height here would give a
second, different scale.

Cluster definitions (none uses ground truth)
--------------------------------------------
  raw       all loose boxes with IoU >= 0.5 to the selected box. In crowds,
            box A and box B may both overlap the selected box but belong to
            two people, and d then measures the distance between two people.

  guarded   two safeguards without ground truth:
            1) clique constraint: members must also overlap each other with
               IoU >= 0.5, not only the selected box;
            2) confidence floor: members need conf >= min_conf, which removes
               the many conf ≈ 0.01 boxes of the loose pool.
            Members are taken in descending confidence, so the boxes cut by
            the size limit are always the weakest.

  owned     the two guarded safeguards plus ownership: each loose candidate
            belongs only to the main box it overlaps most, and the cluster of
            box i uses only the candidates owned by i. Without it, when two
            people overlap heavily (IoI >= 0.6) their boxes also have
            IoU >= 0.5, the clique constraint does not separate them, and the
            neighbour's box and its near-duplicates enter the cluster of i.
            Ownership uses no ground truth, only the detector's own decision
            (the boxes kept by the main NMS are different people).
            This is the definition used in the paper.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

CLUSTER_IOU = 0.5        # IoU threshold of cluster membership
DEFAULT_MIN_CONF = 0.1   # confidence floor of guarded/owned members (= threshold of the main pool)
DEFAULT_MAX_N = 8        # maximum cluster size of guarded/owned (limits the tail)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: Nx4, b: Mx4 (xyxy) -> NxM IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    ar_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = ar_a[:, None] + ar_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _members_guarded(cand: np.ndarray, order: np.ndarray, sub: np.ndarray,
                     max_n: int) -> list:
    """Greedy clique: accept candidates in descending confidence if they overlap every member accepted so far.

    `sub` is the IoU sub-matrix of the candidates (in the order of `order`).
    Greedy rather than a maximum clique (NP-hard): the goal is one tight clique
    around the strongest candidate, and accepting in descending confidence does
    exactly that.
    """
    picked = []
    for i in order:
        if len(picked) >= max_n:
            break
        if all(sub[i, p] >= CLUSTER_IOU for p in picked):
            picked.append(i)
    return picked


def frame_dispersion(main_boxes: np.ndarray, loose_boxes: np.ndarray,
                     mode: str = "guarded",
                     min_conf: float = DEFAULT_MIN_CONF,
                     max_n: int = DEFAULT_MAX_N,
                     return_members: bool = False):
    """Dispersion of one frame.

    main_boxes:  Nx5 [x1, y1, x2, y2, conf], the detections used for association
    loose_boxes: Mx5 the same, the loose pool used only for the dispersion
    Returns (d, n): d is the centre dispersion (pixels, 0 without a cluster), n the
    number of cluster members (including the box itself).
    With `return_members=True`, also returns the member indices of each main box
    (in loose-pool indices); only the cluster-purity check needs them.

    d is reduced to one number:
        d = sqrt((var_x + var_y) / 2)
    with the population variance (ddof=0).
    """
    n_main = len(main_boxes)
    d = np.zeros(n_main, dtype=np.float64)
    n = np.ones(n_main, dtype=np.int32)      # at least the box itself
    empty = [np.zeros(0, dtype=np.int64) for _ in range(n_main)]
    if n_main == 0 or len(loose_boxes) == 0:
        return (d, n, empty) if return_members else (d, n)

    if mode not in ("raw", "guarded", "owned"):
        raise ValueError(f"unknown dispersion mode: {mode!r}")
    guard = mode in ("guarded", "owned")

    lb = loose_boxes
    keep = np.arange(len(lb))                # filtered index -> index in the original loose pool
    if guard and min_conf > 0:
        keep = np.flatnonzero(lb[:, 4] >= min_conf)
        lb = lb[keep]
        if len(lb) == 0:
            return (d, n, empty) if return_members else (d, n)

    M = iou_matrix(main_boxes[:, :4], lb[:, :4])
    cx = 0.5 * (lb[:, 0] + lb[:, 2])
    cy = 0.5 * (lb[:, 1] + lb[:, 3])

    sub_all = iou_matrix(lb[:, :4], lb[:, :4]) if guard else None
    # owned: each candidate belongs only to the main box it overlaps most
    owner = M.argmax(axis=0) if mode == "owned" else None

    members = [] if return_members else None
    for i in range(n_main):
        mem = np.zeros(0, dtype=np.int64)
        hit = M[i] >= CLUSTER_IOU
        if owner is not None:
            hit &= owner == i
        cand = np.flatnonzero(hit)
        if len(cand) >= 2:
            if guard:
                # descending confidence, so max_n always cuts the weakest
                order = cand[np.argsort(-lb[cand, 4], kind="mergesort")]
                mem = np.asarray(_members_guarded(cand, order, sub_all, max_n),
                                 dtype=np.int64)
            else:
                mem = cand
            if len(mem) >= 2:
                d[i] = float(np.sqrt(0.5 * (np.var(cx[mem]) + np.var(cy[mem]))))
                n[i] = len(mem)
            else:
                mem = np.zeros(0, dtype=np.int64)
        if members is not None:
            members.append(keep[mem])        # back to indices in the original loose pool
    return (d, n, members) if return_members else (d, n)


def sequence_dispersion(main_by_frame: Dict[int, np.ndarray],
                        loose_by_frame: Dict[int, np.ndarray],
                        mode: str = "guarded",
                        min_conf: float = DEFAULT_MIN_CONF,
                        max_n: int = DEFAULT_MAX_N
                        ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Dispersion of every frame of a sequence: {frame: (d, n)}, aligned with that frame's main detections."""
    out = {}
    for f, mb in main_by_frame.items():
        lb = loose_by_frame.get(f)
        if lb is None or len(lb) == 0:
            out[f] = (np.zeros(len(mb)), np.ones(len(mb), dtype=np.int32))
        else:
            out[f] = frame_dispersion(mb, lb, mode, min_conf, max_n)
    return out


def normalize(d: float, h_pred: float, r_min_weight: float = 1 / 20,
              s_max: Optional[float] = None) -> float:
    """Convert the pixel dispersion to the dimensionless s = d / (r_min_weight * h_pred), optionally capped.

    The denominator must be the predicted box height: ByteTrack's R0 std is
    `0.05 * mean[3]` (h of the predicted state, `xyah_kf._get_measurement_noise_std`).
    The detection height would put numerator and denominator on different boxes.

    s_max: the dispersion has a long tail; without a cap a few extreme values
    would make R very large.
    """
    denom = max(r_min_weight * float(h_pred), 1e-6)
    s = float(d) / denom
    if s_max is not None:
        s = min(s, float(s_max))
    return s
