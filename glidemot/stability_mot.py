# -*- coding: utf-8 -*-
"""Temporal stability metrics for multi-object tracking.

Residual jitter (RJ) and the related measures (NRJ, RSJ, Accel, Coverage),
extended from single-object to multi-object tracking by identity matching:

  single object: prediction of frame t vs ground truth of frame t.
  multiple objects: first match tracks to ground truth by IoU (Hungarian),
                    giving (track_id, gt_id) pairs; a frame pair counts
                    towards jitter only if the same pair is kept in both
                    frames.

This condition
  1. counts only frames where the target is actually tracked, so losing a
     target smoothly cannot lower the jitter;
  2. excludes the frame pair at an ID switch (the "displacement" across a
     switch is not jitter);
  3. makes the denominator explicit: the numbers of counted and excluded
     frame pairs are reported.

Two comparisons
---------------
  system level:    each method is matched to ground truth separately. This
                   shows the end-to-end difference, but the two methods may
                   be scored on different frame pairs.
  mechanism level: only frame pairs where both methods keep the same ground
                   truth match. The samples are identical, so the difference
                   is due only to the output box.

Accel / MeanDisp do not use ground truth, and a frozen output would drive them
to 0. Report them only together with Coverage.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - greedy fallback without scipy
    _HAS_SCIPY = False

PairKey = Tuple[int, int, int]      # (prev_frame, track_id, gt_id)
GTRecord = Tuple[int, np.ndarray, int, int]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: Nx4, b: Mx4, both [x1, y1, x2, y2]; returns the NxM IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def _match_frame(pred: Dict[int, np.ndarray], gt: Dict[int, np.ndarray],
                 iou_thr: float) -> Dict[int, int]:
    """One-to-one matching of one frame; returns {track_id: gt_id}.

    Pairs below the threshold are masked before the Hungarian step (as in
    TrackEval's CLEAR / HOTA). Maximising the raw IoU sum first and thresholding
    afterwards can lose valid matches:

        IoU = [[0.50, 0.90],        threshold 0.5
               [0.45, 0.60]]
        Hungarian first: 0.90 + 0.45 = 1.35 -> 1 pair left after thresholding
        mask first:      0.45 is not allowed -> 0.50 + 0.60 -> 2 pairs

    Masked entries are filled with 0 (not -inf, which makes scipy fail on fully
    masked rows), and the real IoU is checked again after assignment.
    """
    if not pred or not gt:
        return {}
    tids, gids = list(pred.keys()), list(gt.keys())
    P = np.stack([pred[t] for t in tids])
    G = np.stack([gt[g] for g in gids])
    M = iou_matrix(P, G)
    M_gated = np.where(M >= iou_thr, M, 0.0)

    pairs: Dict[int, int] = {}
    if _HAS_SCIPY:
        ri, ci = linear_sum_assignment(-M_gated)
        for r, c in zip(ri, ci):
            if M[r, c] >= iou_thr:          # re-check: masked (zero) entries may have been assigned
                pairs[tids[r]] = gids[c]
    else:
        # greedy fallback: the threshold is applied first, so the order does not matter
        used_g: Set[int] = set()
        order = sorted(((r, c) for r in range(M.shape[0])
                        for c in range(M.shape[1])),
                       key=lambda rc: -M[rc[0], rc[1]])
        for r, c in order:
            if M[r, c] < iou_thr:
                break
            if tids[r] in pairs or gids[c] in used_g:
                continue
            pairs[tids[r]] = gids[c]
            used_g.add(gids[c])
    return pairs


def match_all_frames(pred: Dict[int, Dict[int, np.ndarray]],
                     gt: Dict[int, Dict[int, np.ndarray]],
                     iou_thr: float = 0.5) -> Dict[int, Dict[int, int]]:
    """Match every frame; returns {frame: {track_id: gt_id}}."""
    return {f: _match_frame(pred.get(f, {}), gt[f], iou_thr)
            for f in sorted(gt.keys())}


def filter_trackeval_distractors(
        pred: Dict[int, Dict[int, np.ndarray]],
        raw_gt: Dict[int, List[GTRecord]],
        iou_thr: float = 0.5,
        benchmark: str = "MOT17",
        ) -> Tuple[Dict[int, Dict[int, np.ndarray]], Dict[str, object]]:
    """Apply the MOTChallenge distractor-removal step used by TrackEval.

    TrackEval first matches *all* GT rows (including non-pedestrian,
    zero-marked and distractor rows) to tracker boxes at IoU 0.5.  It removes
    a tracker box only when that matched GT belongs to a distractor class,
    then removes unwanted GT rows for the actual metric.  The custom
    stability path historically skipped the first step; this helper makes
    the difference explicit without changing the original result dicts.

    Returns a deep-enough copy of ``pred`` (boxes are copied) and auditable
    counts.  MOT17 distractor classes are 2, 7, 8 and 9; MOT20 additionally
    treats class 6 as a distractor, matching TrackEval's implementation.
    """
    if not (0.0 < float(iou_thr) <= 1.0):
        raise ValueError("iou_thr must be in (0, 1]")
    benchmark = benchmark.upper()
    if benchmark == "MOT17":
        distractor_classes = {2, 7, 8, 9}
    elif benchmark == "MOT20":
        distractor_classes = {2, 6, 7, 8, 9}
    else:
        raise ValueError(f"unsupported benchmark: {benchmark}")

    filtered: Dict[int, Dict[int, np.ndarray]] = {}
    stats: Dict[str, object] = {
        "input_boxes": 0,
        "removed_boxes": 0,
        "frames_with_removed": 0,
        "removed_by_class": {},
        "iou_thr": float(iou_thr),
        "distractor_classes": sorted(distractor_classes),
    }
    eps = np.finfo(float).eps

    # TrackEval processes every timestep, but only frames with predictions can
    # contribute to the removal count here.
    for frame in sorted(pred):
        frame_pred = pred.get(frame, {})
        items = list(frame_pred.items())
        stats["input_boxes"] = int(stats["input_boxes"]) + len(items)
        if not items:
            filtered[frame] = {}
            continue

        records = raw_gt.get(frame, [])
        remove_rows: Set[int] = set()
        if records:
            pboxes = np.stack([np.asarray(box, dtype=np.float64)
                               for _, box in items])
            gboxes = np.stack([np.asarray(rec[1], dtype=np.float64)
                               for rec in records])
            scores = iou_matrix(gboxes, pboxes)
            # Same thresholding order as TrackEval: mask first, then solve
            # Hungarian, then reject zero/invalid assignments.
            gated = np.where(scores < float(iou_thr) - eps, 0.0, scores)
            if _HAS_SCIPY:
                rows, cols = linear_sum_assignment(-gated)
                assignments = zip(rows.tolist(), cols.tolist())
            else:  # deterministic fallback for minimal environments
                candidates = sorted(
                    ((float(gated[r, c]), r, c)
                     for r in range(gated.shape[0])
                     for c in range(gated.shape[1])
                     if gated[r, c] > eps),
                    reverse=True,
                )
                used_r: Set[int] = set()
                used_c: Set[int] = set()
                assignments = []
                for score, r, c in candidates:
                    if r not in used_r and c not in used_c:
                        assignments.append((r, c))
                        used_r.add(r)
                        used_c.add(c)

            for gr, pr in assignments:
                if gated[gr, pr] <= eps:
                    continue
                cls_id = int(records[gr][3])
                if cls_id in distractor_classes:
                    remove_rows.add(pr)
                    by_class = stats["removed_by_class"]
                    assert isinstance(by_class, dict)
                    key = str(cls_id)
                    by_class[key] = int(by_class.get(key, 0)) + 1

        if remove_rows:
            stats["removed_boxes"] = int(stats["removed_boxes"]) + len(remove_rows)
            stats["frames_with_removed"] = int(stats["frames_with_removed"]) + 1
        filtered[frame] = {
            tid: np.asarray(box, dtype=np.float64).copy()
            for index, (tid, box) in enumerate(items)
            if index not in remove_rows
        }

    stats["removed_fraction"] = (
        float(stats["removed_boxes"]) / float(stats["input_boxes"])
        if int(stats["input_boxes"]) else 0.0
    )
    return filtered, stats


def admissible_pairs(pairs_by_frame: Dict[int, Dict[int, int]]) -> Set[PairKey]:
    """Frame pairs where the same (track_id, gt_id) is kept in two consecutive frames."""
    frames = sorted(pairs_by_frame.keys())
    out: Set[PairKey] = set()
    for prev_f, cur_f in zip(frames[:-1], frames[1:]):
        if cur_f != prev_f + 1:
            continue                        # frame numbers not consecutive: no difference
        p_prev, p_cur = pairs_by_frame[prev_f], pairs_by_frame[cur_f]
        for tid, gid in p_prev.items():
            if p_cur.get(tid) == gid:
                out.add((prev_f, tid, gid))
    return out


def _center(b: np.ndarray) -> np.ndarray:
    return np.array([0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])])


def _scale(b: np.ndarray) -> float:
    w, h = max(b[2] - b[0], 0.0), max(b[3] - b[1], 0.0)
    return float(np.sqrt(w * h))


def _stat(v: List[float], name: str) -> Dict[str, float]:
    if not v:
        return {f"{name}_mean": float("nan"), f"{name}_p95": float("nan")}
    a = np.asarray(v)
    return {f"{name}_mean": float(a.mean()),
            f"{name}_p95": float(np.percentile(a, 95))}


def evaluate_sequence(pred: Dict[int, Dict[int, np.ndarray]],
                      gt: Dict[int, Dict[int, np.ndarray]],
                      iou_thr: float = 0.5,
                      restrict: Optional[Set[PairKey]] = None,
                      pairs_by_frame: Optional[Dict[int, Dict[int, int]]] = None,
                      ) -> Dict[str, float]:
    """Stability metrics of one sequence.

    pred / gt: {frame_id: {id: [x1, y1, x2, y2]}}
    restrict:  if given, only frame pairs in this set are counted (mechanism
               level). None = system level.
    pairs_by_frame: precomputed per-frame matches, to avoid matching again.

    Returns a flat dict that includes the sample sizes, so denominators can be
    compared across methods.
    """
    frames = sorted(gt.keys())
    if pairs_by_frame is None:
        pairs_by_frame = match_all_frames(pred, gt, iou_thr)
    own = admissible_pairs(pairs_by_frame)
    used = own if restrict is None else (own & restrict)

    n_gt = sum(len(gt[f]) for f in frames)
    n_matched = sum(len(pairs_by_frame[f]) for f in frames)

    rj: List[float] = []
    nrj: List[float] = []
    rsj: List[float] = []
    for prev_f, tid, gid in sorted(used):
        cur_f = prev_f + 1
        dp = _center(pred[cur_f][tid]) - _center(pred[prev_f][tid])
        dg = _center(gt[cur_f][gid]) - _center(gt[prev_f][gid])
        r = float(np.linalg.norm(dp - dg))
        rj.append(r)
        s_gt_cur = _scale(gt[cur_f][gid])
        if s_gt_cur > 0:
            nrj.append(r / s_gt_cur)
        s_pp, s_pc = _scale(pred[prev_f][tid]), _scale(pred[cur_f][tid])
        s_gp = _scale(gt[prev_f][gid])
        if min(s_pp, s_pc, s_gp, s_gt_cur) > 0:
            rsj.append(abs(np.log(s_pc / s_gt_cur) - np.log(s_pp / s_gp)))

    # without ground truth: first and second differences of each output track
    tracks: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for f in sorted(pred.keys()):
        for tid, box in pred[f].items():
            tracks.setdefault(tid, []).append((f, _center(box)))
    accel: List[float] = []
    disp: List[float] = []
    for seq_pts in tracks.values():
        for i in range(1, len(seq_pts)):
            if seq_pts[i][0] == seq_pts[i - 1][0] + 1:
                disp.append(float(np.linalg.norm(seq_pts[i][1] - seq_pts[i - 1][1])))
        for i in range(2, len(seq_pts)):
            if seq_pts[i][0] == seq_pts[i - 1][0] + 1 == seq_pts[i - 2][0] + 2:
                d2 = seq_pts[i][1] - 2 * seq_pts[i - 1][1] + seq_pts[i - 2][1]
                accel.append(float(np.linalg.norm(d2)))

    out: Dict[str, float] = {}
    out.update(_stat(rj, "RJ"))
    out.update(_stat(nrj, "NRJ"))
    out.update(_stat(rsj, "RSJ"))
    out.update(_stat(accel, "Accel"))
    out.update(_stat(disp, "MeanDisp"))
    out["Coverage"] = float(n_matched / n_gt) if n_gt else float("nan")
    out["n_gt_boxes"] = float(n_gt)
    out["n_matched"] = float(n_matched)
    out["n_pairs_own"] = float(len(own))          # frame pairs kept by this method
    out["n_pairs_used"] = float(len(used))        # frame pairs counted
    out["n_output_boxes"] = float(sum(len(v) for v in pred.values()))
    out["n_tracks"] = float(len(tracks))
    return out


def aggregate(per_seq: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Aggregate over sequences: jitter measures as an unweighted mean over sequences, counts as sums.

    The mean uses the number of sequences where the measure is defined, which is
    also returned (n_seqs_*), because it can differ between methods.
    """
    mean_keys = ["RJ_mean", "RJ_p95", "NRJ_mean", "NRJ_p95",
                 "RSJ_mean", "RSJ_p95", "Accel_mean", "Accel_p95",
                 "MeanDisp_mean", "MeanDisp_p95", "Coverage"]
    sum_keys = ["n_gt_boxes", "n_matched", "n_pairs_own",
                "n_pairs_used", "n_output_boxes", "n_tracks"]
    out: Dict[str, float] = {}
    for k in mean_keys:
        vals = [v[k] for v in per_seq.values()
                if k in v and not np.isnan(v[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
        out[f"n_seqs_{k}"] = float(len(vals))
    for k in sum_keys:
        out[k] = float(sum(v.get(k, 0.0) for v in per_seq.values()))
    out["n_sequences"] = float(len(per_seq))
    return out
