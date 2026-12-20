# -*- coding: utf-8 -*-
# Extends BoxMOT 16.0.8 by Mikel Broström and contributors (AGPL-3.0).
# GlideMOT adds per-match noise scaling to ByteTrack.
# Attribution updated 2026-12-13. See NOTICE and LICENSE.
"""GlideMOT on the BoxMOT ByteTrack host.

The host's measurement noise does not depend on the detection
------------------------------------------------------------
In ByteTrack, `xyah_kf.py:_get_measurement_noise_std` sets R from the box
height alone:

    std = [0.05*h, 0.05*h, 0.1, 0.05*h]

A detection scored 0.99 and one scored 0.46 get the same R.

BoxMOT 16.0.8's native XYAH filter scales each standard deviation by (1-c)
in `BaseKalmanFilter.project` before squaring it. Thus R = (1-c)^2 R0 when
confidence c is supplied (0.25 R0 at c=0.5). Stock ByteTrack omits this
argument on update and reactivation, so c defaults to 0 and R stays R0.

The paper's rule-level NSA control (`experiments/control_rules_smoothers.py`)
uses PA-U with beta=1. Its variance multiplier is linear, max(1-c, 1e-6),
giving 0.5 R0 at c=0.5. GlideMOT instead multiplies R0 by the product below.
Its XYAH filter applies the square root of that product to each standard
deviation so the variance is scaled exactly once.

The R rule
----------
For a matched detection, GlideMOT multiplies the host's R0 by three factors:

    R_t = R_0 · (1 + λ·s) · (1 + k·(1 - c)·IoU(pred, det)) · (1 + μ·o)

  ①  s  candidate-cluster dispersion of the detection (`glidemot.dispersion`)
  ②  c  detection confidence, gated by the IoU between the predicted box and
        the detection: with no overlap (IoU -> 0) the factor is 1, so a
        re-acquired track after a long loss follows the detection
  ③  o  overlap with neighbouring detections (`glidemot.baseline_proxies`)

Every factor is >= 1, so R is only ever enlarged, and with all gains at 0 the
tracker is bit-identical to the host ByteTrack. The paper's gains are
λ = 6.4, μ = 1.0, k = 2.2 (`glidemot.PAPER_GAINS`, the same values as
`experiments._shared.WORK_POINT`). The class defaults stay at 0;
`glidemot.config.load_config().tracker_kwargs("bytetrack")`
supplies constructor settings. The full method also needs fresh dispersion
and overlap signals for each frame (see `GatedByteTrack.update`).

The class also implements the controls of the paper (rules transplanted from
other trackers, learned and residual-based R, flat R); see `GatedSTrack.r_mode`.
Two optional terms are off by default and were not used for the paper's
results: an EMA of the confidence (`conf_ema`) and a competition term
(`compete_gain`) that suppresses the enlargement when another track competes
for the same detection.

Implementation: BoxMOT is not modified
--------------------------------------
`ByteTrack.update()` builds tracks through the module-level name `STrack`
(`bytetrack.py:210`). During `update()` of this tracker the module-level
`STrack` is temporarily replaced by the subclass below and restored in a
try/finally block, so a host run and a GlideMOT run in the same process do not
affect each other.

`STrack.shared_kalman` is deliberately not overridden: it only serves
`multi_predict` (prediction only, R is not used), so prediction stays
bit-identical to the host.

The competition term needs the IoU matrix that the host computes inside
`super().update()`. The module-level `iou_distance` and `linear_assignment`
are therefore wrapped for the same period; the wrappers only keep a copy of
their inputs and outputs and do not change association.
"""
from __future__ import annotations

import contextlib
import math
from typing import List, Optional, Tuple

import numpy as np

from .boxmot_bridge import ensure_boxmot_importable
from . import crowding as pc

ensure_boxmot_importable()

import boxmot.trackers.bytetrack.bytetrack as _bt          # noqa: E402
from boxmot.motion.kalman_filters.aabb.xyah_kf import \
    KalmanFilterXYAH                                        # noqa: E402
from boxmot.trackers.bytetrack.bytetrack import (ByteTrack,  # noqa: E402
                                                 STrack)


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two [x1, y1, x2, y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    if inter <= 0.0:
        return 0.0
    area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


class GatedNSAKalmanFilterXYAH(KalmanFilterXYAH):
    """Kalman filter whose `project()` takes an R scale instead of a confidence.

    The parent signature is `project(mean, covariance, confidence=0.0)` with
    `std = [(1-confidence)*x ...]`. Here the third argument is the scale of R:

        std <- std * sqrt(r_scale)      =>      R = diag(std^2) = R0 * r_scale

    The scale acts on the variance, so the standard deviation is multiplied by
    sqrt(r_scale). The default is `r_scale=1.0`; the parent default 0.0 has the
    confidence meaning and would set R to zero in calls without the argument,
    such as `gating_distance()`.
    """

    # Controls that shrink R below R0 (NCT, SNSA, UTrack-style) set this; the GlideMOT rule always has R >= R0.
    # Set by GatedByteTrack from r_mode; off by default, so the enlarge-only check stays active.
    allow_shrink: bool = False

    def project(self, mean: np.ndarray, covariance: np.ndarray,
                r_scale=1.0) -> Tuple[np.ndarray, np.ndarray]:
        std = self._get_measurement_noise_std(mean, 0.0)
        # r_scale is a scalar (the same scale on all four measurement dimensions) or a
        # 4-vector (UTrack-style control: per-dimension cluster variance instead of R0).
        r = np.asarray(r_scale, dtype=np.float64)
        if r.ndim == 0:
            r = np.full(4, float(r))
        if r.shape != (4,) or not np.all(np.isfinite(r)) or np.any(r <= 0.0):
            raise ValueError(f"r_scale must be finite and positive (scalar or 4-vector), got {r_scale!r}")
        if not self.allow_shrink and np.any(r < 1.0 - 1e-12):
            raise ValueError(f"r_scale must be >= 1 (R is only enlarged), got {r_scale!r}")
        std = np.asarray(std, dtype=np.float64) * np.sqrt(r)

        innovation_cov = np.diag(np.square(std))
        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot(
            (self._update_mat, covariance, self._update_mat.T))
        return mean, covariance + innovation_cov


class GatedSTrack(STrack):
    """STrack that computes r_scale before the Kalman update and passes it on.

    The class variables are set by `GatedByteTrack` before tracks are built (only
    one tracker runs while the module is patched, so there are no concurrent
    writes).
    """

    r_gain: float = 0.0                 # k; 0 = the host ByteTrack
    r_flat: float = 0.0                 # > 0: ignore conf/IoU and multiply R by this constant (flat-R control)
    conf_ema_alpha: float = 0.0         # EMA weight of the confidence; 0 = single-frame confidence
    compete_gain: float = 0.0           # g; 0 = competition term off, 1 = full suppression
    compete_gated: bool = True          # True = only tracks that can actually take the detection count as rivals
    disp_gain: float = 0.0              # λ; signal ① (candidate-cluster dispersion), 0 = off
    disp_s_max: float = 4.0             # upper bound on s (numerical safeguard)
    ovl_gain: float = 0.0               # μ; signal ③ (overlap with neighbouring detections), 0 = off
    disp_gate_lo: float = 0.0           # optional crowding gate of signal ①: fully on for o <= lo
    disp_gate_hi: float = 0.0           # off for o >= hi; <= 0 disables the gate
    r_total_max: float = 0.0            # upper bound on the product of the factors, 0 = no bound
    # r_mode selects the R rule; all values except 'tri' are controls:
    #   tri          GlideMOT (default)
    #   gate_only    ② without the confidence: 1 + k·IoU
    #   conf_only    ② without the gate: 1 + k·(1−c)
    #   nct          NCT's SG-Kalman: R = exp(−(c−1)²/2)/(√(2π)·σ)·R0, σ = 3 (Eq. 4 of the paper)
    #   nct_code     NCT as in its official code (kalman_filter.py:158): the factor exp(−(1−c)²/2)/√(2π)
    #                scales the std, σ = 1 -> on R: exp(−(1−c)²)/(2π), in [0.07, 0.16]
    #   snsa         SNSA: R = α·e^(1−c)·R0 (Eq. 3 of the paper, α = snsa_alpha)
    #   utrack       UTrack-style: per-dimension cluster variance (R0 without a cluster); may be < R0
    #   maxvar       R = max(R0, Var_cluster) per dimension; always >= R0
    # The four rules above replace ② and need ① and ③ off (the caller sets their gains to 0).
    #   nsa_x_glide  NSA combined with GlideMOT: R = (1−c)·r(①②③)·R0; the NSA factor is the
    #                PA-U factor of pakf_baseline (beta = 1) with the same floor 1e-6; may be < R0
    # Residual-based and learned controls (control_residual_r / control_learned_r):
    #   residual     residual-based adaptive R (windowed Sage-Husa / Akhlaghi 2017 type):
    #                each track keeps (z − H x⁺)² + diag(H P⁺ Hᵀ) of its last residual_window updates;
    #                their mean is R_hat, the per-dimension multiple is R_hat / σ0² (may shrink or
    #                enlarge), bounded below by residual_floor; the first update (no history) uses R0.
    #                Only past residuals are used (no dummy update with the current residual).
    #   learned_free learned r: 4 inputs (s, c, o, IoU) -> MLP -> r = exp(out); may shrink or enlarge,
    #                bounded by learned_floor and learned_cap (trained by control_learned_r, weights in learned_model)
    #   learned_amp  as learned_free but enlarge-only: r = max(1, r_hat)
    r_mode: str = "tri"
    snsa_alpha: float = 1.0
    nct_sigma: float = 3.0
    utrack_floor: float = 1e-3          # lower bound of the utrack multiple relative to R0 (avoids R -> 0)
    residual_window: int = 5
    residual_floor: float = 1e-3
    learned_model: Optional[dict] = None    # {"W1","b1","W2","b2","W3","b3","mu","sd"}, numpy arrays
    learned_floor: float = 1e-3
    learned_cap: float = 36.0
    learned_gain: float = 1.0               # overall scale α of r_hat (control_learned_r:
                                            # learned ordering with a matched magnitude)
    _frame_disp: Optional[np.ndarray] = None   # per-detection dispersion of this frame (pixels)
    _frame_ovl: Optional[np.ndarray] = None    # per-detection overlap of this frame (in [0, 1])
    _frame_var: Optional[np.ndarray] = None    # per-detection cluster variance in (x, y, a, h); NaN = no cluster
    _last_r_scale: float = 1.0          # last scale, for statistics
    _conf_ema: Optional[float] = None   # class default; becomes an instance attribute on first assignment

    # Association context of this frame, filled by the wrapped iou_distance / linear_assignment:
    # _ctx_ious    IoU before fuse_score; rows = predicted track boxes, columns = detections
    # _ctx_cost    the cost matrix ByteTrack assigns on (includes fuse_score in rounds 1 and 3)
    # _ctx_thresh  the matching threshold of the round; only cost <= thresh can be assigned
    # _ctx_tracked row mask: the track is Tracked (not LOST)
    _ctx_ious: Optional[np.ndarray] = None
    _ctx_cost: Optional[np.ndarray] = None
    _ctx_thresh: Optional[float] = None
    _ctx_tracked: Optional[np.ndarray] = None
    _ctx_rows: dict = {}                # {id(track): row}
    _ctx_cols: dict = {}                # {id(det): column}

    # Log of the R scale (one entry per Kalman update). Comparisons at matched
    # mean R scale use this log.
    # Class variables: only one tracker runs while the module is patched, and
    # `GatedByteTrack.__init__` clears them, so nothing carries over between trackers.
    r_scale_log: List[float] = []
    compete_log: List[float] = []       # competition c of each update (diagnostics)
    disp_log: List[float] = []          # normalised dispersion s of each update (diagnostics)
    ovl_log: List[float] = []           # overlap o of each update (diagnostics)

    # Per-update log (update_log): read-only hook, off by default. When on, each Kalman update adds a row
    #   (frame, track_id, det_ind, pred_x1,y1,x2,y2, det_x1,y1,x2,y2, conf, s_raw, o_raw, iou, r, reactivated)
    # s_raw / o_raw are recorded even when a gain is 0, so host runs log the signals too.
    # The hook only appends to the log and changes no computation (update_log checks this with md5).
    detail_log_enabled: bool = False
    detail_log: List[tuple] = []

    # Prediction-track crowding is a separate experimental signal. It is
    # disabled by default so historical experiments remain reproducible.
    pred_crowd_gain: float = 0.0
    pred_crowd_cap: float = 0.8
    pred_crowd_threshold: float = 0.0
    pred_crowd_metric: str = "max_iou"
    pred_crowd_mode: str = "agreement"
    pred_crowd_deform_tau: float = 0.25
    pred_crowd_deform_metric: str = "area"
    pred_crowd_min_iou: float = 0.1
    pred_crowd_ema_alpha: float = 0.0
    pred_crowd_tracked_only: bool = True
    pred_crowd_match_gate: bool = True

    # One frame-level snapshot captured immediately after multi_predict.
    # Later association rounds must read this same snapshot.
    _frame_pred_boxes: Optional[np.ndarray] = None
    _frame_pred_rows: dict = {}
    _frame_pred_tracked: Optional[np.ndarray] = None
    pred_crowd_log: List[float] = []
    pred_crowd_scale_log: List[float] = []

    @staticmethod
    def multi_predict(stracks):
        """Run the original prediction and save a read-only frame snapshot."""
        STrack.multi_predict(stracks)
        if not stracks:
            GatedSTrack._frame_pred_boxes = np.zeros((0, 4), dtype=np.float64)
            GatedSTrack._frame_pred_rows = {}
            GatedSTrack._frame_pred_tracked = np.zeros(0, dtype=bool)
            return
        boxes = np.asarray([np.asarray(t.xyxy, dtype=np.float64).copy()
                            for t in stracks], dtype=np.float64)
        GatedSTrack._frame_pred_boxes = boxes
        GatedSTrack._frame_pred_rows = {id(t): i for i, t in enumerate(stracks)}
        GatedSTrack._frame_pred_tracked = np.asarray(
            [t.state == _bt.TrackState.Tracked for t in stracks], dtype=bool)

    def _conf_smoothed(self, raw: float) -> Optional[float]:
        """Clamp the confidence to [0, 1], update its EMA and return the EMA.

        Returns None when the confidence is not finite; the confidence factor is then
        skipped for this update (no EMA update, no enlargement), which keeps a NaN
        from poisoning the EMA. With `conf_ema_alpha=0` the single-frame confidence is
        returned.
        """
        c = float(raw)
        if not math.isfinite(c):
            return None
        c = min(1.0, max(0.0, c))
        a = self.conf_ema_alpha
        if a <= 0.0:
            return c
        if self._conf_ema is None:
            self._conf_ema = c          # first value: no averaging
        else:
            self._conf_ema = (1.0 - a) * self._conf_ema + a * c
        return self._conf_ema

    @classmethod
    def _ctx_clear(cls) -> None:
        cls._ctx_ious = cls._ctx_cost = None
        cls._ctx_thresh = cls._ctx_tracked = None
        # drop the object indices so references to old tracks are not kept
        cls._ctx_rows = {}
        cls._ctx_cols = {}

    def _competition(self, new_track: "STrack") -> float:
        """Competition c = IoU of the strongest rival / IoU of this track, in [0, 1].

        Only used when `compete_gain > 0` (off in the paper). A rival must be able to
        take this detection (`compete_gated=True`):

          1) it passes ByteTrack's own association gate, `cost[r', j] <= thresh`
             (in the first and third rounds the cost includes `fuse_score`,
             1 - IoU*conf, matching.py:130);
          2) it is in the Tracked state (the prediction of a LOST track has drifted).

        `compete_gated=False` counts every track with IoU > 0 as a rival.

        The denominator is this track's own IoU because the question is which track
        has the better claim to the detection. With missing context (no matrix, a
        single track, or the objects are not in this round's matrix) the result is 0,
        i.e. no suppression.
        """
        M = GatedSTrack._ctx_ious
        if M is None or M.shape[0] < 2:
            return 0.0
        r = GatedSTrack._ctx_rows.get(id(self))
        j = GatedSTrack._ctx_cols.get(id(new_track))
        if r is None or j is None:
            return 0.0
        mine = float(M[r, j])
        if mine <= 1e-6:
            # this track does not overlap the detection: the gate is closed and c has no meaning
            return 0.0

        if self.compete_gated:
            C, thr, tracked = (GatedSTrack._ctx_cost, GatedSTrack._ctx_thresh,
                               GatedSTrack._ctx_tracked)
            if C is None or thr is None or tracked is None:
                return 0.0              # no association-gate information: do not suppress
            ok = (C[:, j] <= thr) & tracked
        else:
            ok = M[:, j] > 0.0          # ungated definition: any overlap counts
        ok = np.asarray(ok).copy()
        ok[r] = False                   # exclude this track
        if not ok.any():
            return 0.0
        rival = float(np.max(M[ok, j]))
        return float(np.clip(rival / mine, 0.0, 1.0))

    def _disp_gate(self, j: int) -> float:
        """Optional crowding gate g(o) in [0, 1] for the dispersion signal.

        Off by default (`disp_gate_hi <= 0`) and not used for the paper's results.
        When on, the dispersion signal is switched off in crowded places: fully on
        for o <= lo, linearly reduced on [lo, hi], off for o >= hi; `hi <= lo` gives
        a hard step. Without overlap information the gate returns 1.0.
        """
        hi = self.disp_gate_hi
        if hi <= 0.0:
            return 1.0
        O = GatedSTrack._frame_ovl
        if O is None or not (0 <= j < len(O)):
            return 1.0
        o = float(O[j])
        if not math.isfinite(o):
            return 1.0
        lo = self.disp_gate_lo
        if hi <= lo:                       # hard gate: step
            return 1.0 if o < hi else 0.0
        return float(np.clip((hi - o) / (hi - lo), 0.0, 1.0))

    def _disp_scale(self, new_track: "STrack") -> float:
        """Signal ①, candidate-cluster dispersion: factor (1 + λ·s).

            s = d / (0.05 · h_pred)

        d is the centre dispersion of the near-duplicate boxes in the loose detection
        pool (NMS 0.95). It is computed offline by `glidemot.dispersion` and passed
        per frame through `set_dispersion()`, in the same row order as the detections
        given to `update()` (`det_ind` is that row index; see bytetrack.py:192,
        `np.hstack([dets, np.arange(len(dets))])`).

        The denominator uses the predicted box height `mean[3]` and the filter's own
        position weight, because ByteTrack's R0 standard deviation is
        `_std_weight_position * mean[3]` (xyah_kf.py:57-62). s is therefore measured
        in units of the host's own measurement noise.

        No cluster (d = 0) gives 1.0, i.e. the host behaviour.
        """
        if self.disp_gain <= 0.0 or self.mean is None:
            return 1.0
        D = GatedSTrack._frame_disp
        if D is None:
            return 1.0
        j = int(new_track.det_ind)
        if not (0 <= j < len(D)):
            return 1.0
        d = float(D[j])
        if not math.isfinite(d) or d <= 0.0:
            return 1.0
        w = float(self.kalman_filter._std_weight_position)
        h = float(self.mean[3])
        if not math.isfinite(h) or h <= 0.0:
            return 1.0
        s = d / max(w * h, 1e-6)
        s = min(s, self.disp_s_max)
        s *= self._disp_gate(j)         # optional crowding gate (off by default)
        GatedSTrack.disp_log.append(s)
        return 1.0 + self.disp_gain * s

    def _var_scale(self, new_track: "STrack"):
        """Control: use the per-dimension cluster variance as the measurement variance.

        `_frame_var[j]` is the population variance of the detection's cluster members
        in measurement space (x, y, a, h); NaN means no cluster (fewer than 2
        members), in which case both modes fall back to R0 (scale 1). The result is a
        per-dimension multiple of the host's sigma0^2, applied by `project()`.

        utrack: multiple = Var / sigma0^2, with the lower bound `utrack_floor`
                (avoids a singular R); may be < 1.
        maxvar: multiple = max(Var / sigma0^2, 1); always >= 1.
        """
        if self.mean is None:
            return 1.0
        V = GatedSTrack._frame_var
        if V is None:
            return 1.0
        j = int(new_track.det_ind)
        if not (0 <= j < len(V)):
            return 1.0
        var = np.asarray(V[j], dtype=np.float64)
        if var.shape != (4,) or not np.all(np.isfinite(var)):
            return 1.0
        std0 = np.asarray(self.kalman_filter._get_measurement_noise_std(self.mean, 0.0), dtype=np.float64)
        mult = var / np.maximum(np.square(std0), 1e-12)
        if self.r_mode == "maxvar":
            mult = np.maximum(mult, 1.0)
        else:
            mult = np.maximum(mult, self.utrack_floor)
        return mult

    def _ovl_scale(self, new_track: "STrack") -> float:
        """Signal ③, overlap with neighbouring detections: factor (1 + μ·o).

        o is the largest IoU or IoI between this detection and the other detections
        (`glidemot.baseline_proxies`); it only needs the main detection pool. The
        factor uses the same multiplicative form as signal ①, so in the comparisons
        the signal source is the only thing that changes.
        """
        if self.ovl_gain <= 0.0 or self.mean is None:
            return 1.0
        O = GatedSTrack._frame_ovl
        if O is None:
            return 1.0
        j = int(new_track.det_ind)
        if not (0 <= j < len(O)):
            return 1.0
        o = float(O[j])
        if not math.isfinite(o) or o <= 0.0:
            return 1.0
        GatedSTrack.ovl_log.append(o)
        return 1.0 + self.ovl_gain * o

    def _pred_crowd_scale(self, new_track: "STrack") -> float:
        """Prediction-overlap crowding factor for a matched update.

        AMN defines crowding from the maximum IoU between KF prediction boxes.
        We use the same input geometry, but apply a bounded transform and an
        optional per-track EMA so the measurement covariance changes smoothly.
        ``agreement`` is the conservative legacy response (crowding times
        prediction/detection IoU).  ``deformation`` is the MapTrack-inspired
        response for this paper: crowding only matters when the matched
        detection's area is visibly deformed.  Both modes use an optional hard
        IoU gate to prevent a stale prediction from modifying an unrelated
        detection.  Neither mode changes association.
        """
        if self.pred_crowd_gain <= 0.0:
            return 1.0

        boxes = GatedSTrack._frame_pred_boxes
        rows = GatedSTrack._frame_pred_rows
        row = rows.get(id(self)) if rows is not None else None
        overlap = 0.0
        if boxes is not None and row is not None and len(boxes) >= 2:
            valid = GatedSTrack._frame_pred_tracked
            if valid is None:
                if self.pred_crowd_tracked_only:
                    valid = np.zeros(len(boxes), dtype=bool)
                else:
                    valid = np.ones(len(boxes), dtype=bool)
            else:
                valid = np.asarray(valid, dtype=bool).copy()
            if not self.pred_crowd_tracked_only:
                valid[:] = True
            # The track being updated may be LOST during re-activation; it is
            # still a valid center for measuring its neighboring predictions.
            valid[row] = True
            if self.pred_crowd_metric == "max_iou":
                values = pc.max_prediction_overlap(boxes, valid)
            else:
                values = pc.sum_prediction_occupancy(boxes, valid)
            overlap = float(values[row])

        agreement = 1.0
        if self.pred_crowd_match_gate:
            agreement = _iou_xyxy(self.xyxy, new_track.xyxy)

        if self.pred_crowd_metric == "max_iou":
            risk = pc.thresholded_overlap_risk(
                overlap,
                threshold=self.pred_crowd_threshold,
                cap=self.pred_crowd_cap,
            )
        else:
            risk = pc.thresholded_fraction_risk(
                overlap,
                threshold=self.pred_crowd_threshold,
                cap=self.pred_crowd_cap,
            )
        mode = self.pred_crowd_mode
        if mode == "agreement":
            response = agreement if self.pred_crowd_match_gate else 1.0
        else:
            # A deformation response is deliberately bounded.  The hard
            # agreement gate is only a validity check; unlike the legacy mode
            # it does not shrink the response for a genuinely deformed box.
            valid_match = (
                (not self.pred_crowd_match_gate)
                or agreement >= self.pred_crowd_min_iou
            )
            deformation_fn = (
                pc.shape_deformation_risk
                if self.pred_crowd_deform_metric == "shape"
                else pc.deformation_risk
            )
            response = (
                deformation_fn(
                    self.xyxy,
                    new_track.xyxy,
                    tau=self.pred_crowd_deform_tau,
                    mode="shrink" if mode == "shrink" else "symmetric",
                )
                if valid_match else 0.0
            )
            if mode == "deformation_soft" and self.pred_crowd_match_gate:
                response *= agreement
        target = 1.0 + self.pred_crowd_gain * risk * response

        alpha = self.pred_crowd_ema_alpha
        if alpha <= 0.0:
            scale = target
        else:
            previous = getattr(self, "_pred_crowd_log_ema", None)
            last_frame = getattr(self, "_pred_crowd_last_frame", None)
            current_frame = int(getattr(self, "frame_id", 0))
            gap = 1 if last_frame is None else max(current_frame - last_frame, 1)
            log_scale = pc.ema_log_scale(previous, target, alpha, gap)
            self._pred_crowd_log_ema = log_scale
            self._pred_crowd_last_frame = current_frame
            scale = math.exp(log_scale)

        GatedSTrack.pred_crowd_log.append(float(overlap))
        GatedSTrack.pred_crowd_scale_log.append(float(scale))
        return float(scale)

    def _r_scale(self, new_track: "STrack") -> float:
        """R_t / R_0: the product of the three GlideMOT factors.

            ①  (1 + λ·s)                  the candidate cluster is spread out
            ②  (1 + k·(1-c)·IoU)          the detection is doubtful and agrees with the prediction
            ③  (1 + μ·o)                  the detection overlaps its neighbours

        Every factor is >= 1 (R is only enlarged); switching one off leaves the
        others unchanged, and with all off the tracker is the host ByteTrack.
        `r_total_max > 0` caps the product.

        `r_flat > 0` enlarges R by a constant instead (flat-R control).
        The other `r_mode` values are the transplanted and learned controls.
        """
        if self.r_flat > 0.0:
            # the flat control also respects the cap, so the cap means the same in
            # the flat and the dynamic branch
            return (min(self.r_flat, self.r_total_max)
                    if self.r_total_max > 0.0 else self.r_flat)

        # transplanted controls: replace the whole R rule (not combined with ①②③)
        if self.r_mode in ("nct", "nct_code", "snsa"):
            conf = float(np.clip(new_track.conf, 0.0, 1.0))
            if self.r_mode == "nct":
                return float(math.exp(-0.5 * (conf - 1.0) ** 2) / (math.sqrt(2.0 * math.pi) * self.nct_sigma))
            if self.r_mode == "nct_code":
                return float(math.exp(-((1.0 - conf) ** 2)) / (2.0 * math.pi))
            return float(self.snsa_alpha * math.exp(1.0 - conf))
        if self.r_mode in ("utrack", "maxvar"):
            return self._var_scale(new_track)
        if self.r_mode == "residual":
            return self._residual_scale()
        if self.r_mode in ("learned_free", "learned_amp"):
            return self._learned_scale(new_track)

        scale = 1.0
        # ② confidence gated by IoU; gate_only / conf_only are its two parts
        if self.r_gain > 0.0 and self.mean is not None:
            conf = self._conf_smoothed(new_track.conf)
            if conf is not None:        # None = non-finite confidence: skip this factor
                ov = _iou_xyxy(self.xyxy, new_track.xyxy)  # before the update, so this is the predicted box
                if self.r_mode == "gate_only":
                    nsa = self.r_gain * ov
                elif self.r_mode == "conf_only":
                    nsa = self.r_gain * (1.0 - conf)
                else:
                    nsa = self.r_gain * (1.0 - conf) * ov
                c = (self._competition(new_track)
                     if self.compete_gain > 0.0 else 0.0)
                if c > 0.0:
                    # the clip keeps the suppression in [0, 1], so this factor stays >= 1
                    nsa *= float(np.clip(1.0 - self.compete_gain * c, 0.0, 1.0))
                GatedSTrack.compete_log.append(c)
                scale *= 1.0 + nsa

        # ① candidate-cluster dispersion
        scale *= self._disp_scale(new_track)

        # ③ overlap with neighbouring detections
        scale *= self._ovl_scale(new_track)

        # Prediction-track crowding: a separate, literature-aligned signal.
        scale *= self._pred_crowd_scale(new_track)

        if self.r_total_max > 0.0:
            scale = min(scale, self.r_total_max)
        if self.r_mode == "nsa_x_glide":
            conf = float(np.clip(new_track.conf, 0.0, 1.0))
            scale *= max(1.0 - conf, 1e-6)
        return scale

    def _residual_scale(self):
        """Control: residual-based adaptive R (control_residual_r).
        Per-dimension multiple = mean over the window of [(z−Hx⁺)² + diag(HP⁺Hᵀ)] / σ0²."""
        hist = getattr(self, "_resid_hist", None)
        if not hist or self.mean is None:
            return 1.0
        R_hat = np.mean(np.asarray(hist, dtype=np.float64), axis=0)
        std0 = np.asarray(self.kalman_filter._get_measurement_noise_std(self.mean, 0.0), dtype=np.float64)
        mult = R_hat / np.maximum(np.square(std0), 1e-12)
        return np.maximum(mult, self.residual_floor)

    def _residual_push(self, z_xyah: np.ndarray) -> None:
        """Called after the Kalman update: push the squared posterior residual
        plus the posterior measurement variance into the window."""
        eps = np.asarray(z_xyah, dtype=np.float64) - np.asarray(self.mean[:4], dtype=np.float64)
        term = np.square(eps) + np.diag(np.asarray(self.covariance, dtype=np.float64)[:4, :4])
        hist = getattr(self, "_resid_hist", None)
        if hist is None:
            hist = []
        hist.append(term)
        if len(hist) > int(self.residual_window):
            hist = hist[-int(self.residual_window):]
        self._resid_hist = hist

    def _learned_scale(self, new_track: "STrack") -> float:
        """Control: learned r (control_learned_r). 4 inputs -> two-layer ReLU MLP -> r = exp(out)."""
        m = GatedSTrack.learned_model
        if m is None or self.mean is None:
            return 1.0
        s_raw, o_raw, iou = self._raw_signals(new_track)
        feat = np.array([0.0 if not math.isfinite(s_raw) else s_raw,
                         float(np.clip(new_track.conf, 0.0, 1.0)),
                         0.0 if not math.isfinite(o_raw) else o_raw,
                         0.0 if not math.isfinite(iou) else iou], dtype=np.float64)
        x = (feat - m["mu"]) / m["sd"]
        h = np.maximum(m["W1"] @ x + m["b1"], 0.0)
        h = np.maximum(m["W2"] @ h + m["b2"], 0.0)
        out = float(m["W3"] @ h + m["b3"])
        r_hat = float(np.clip(self.learned_gain * math.exp(out), self.learned_floor, self.learned_cap))
        if self.r_mode == "learned_amp":
            r_hat = max(1.0, r_hat)
        return r_hat

    def _record(self, r_scale) -> None:
        # vector scales (utrack / maxvar): log the geometric mean of the two position dimensions
        r = np.asarray(r_scale, dtype=np.float64)
        val = float(np.sqrt(r[0] * r[1])) if r.ndim == 1 else float(r)
        self._last_r_scale = val
        GatedSTrack.r_scale_log.append(val)

    def _raw_signals(self, new_track: "STrack") -> tuple:
        """Read the raw signals (s_raw, o_raw, iou) of this update without gains or side effects.

        Only used by the `detail_log` hook. s_raw is computed as in `_disp_scale`
        (d / (w·h_pred), capped at disp_s_max, without the crowding gate); o_raw is
        `_frame_ovl[j]`; iou is the IoU of the predicted box and the detection (the
        gate of signal ②). Missing signal arrays or an out-of-range det_ind give NaN.
        """
        j = int(new_track.det_ind)
        s_raw = float("nan")
        D = GatedSTrack._frame_disp
        if D is not None and 0 <= j < len(D) and self.mean is not None:
            d = float(D[j])
            w = float(self.kalman_filter._std_weight_position)
            h = float(self.mean[3])
            if math.isfinite(d) and math.isfinite(h) and h > 0.0:
                s_raw = min(max(d, 0.0) / max(w * h, 1e-6), self.disp_s_max)
        o_raw = float("nan")
        O = GatedSTrack._frame_ovl
        if O is not None and 0 <= j < len(O):
            o_raw = float(O[j])
        iou = _iou_xyxy(self.xyxy, new_track.xyxy) if self.mean is not None else float("nan")
        return s_raw, o_raw, iou

    def _log_detail(self, new_track: "STrack", frame_id: int, pred_xyxy, signals: tuple,
                    reactivated: bool) -> None:
        s_raw, o_raw, iou = signals
        det = np.asarray(new_track.xyxy, dtype=np.float64)
        pred = np.asarray(pred_xyxy, dtype=np.float64)
        GatedSTrack.detail_log.append((
            int(frame_id), int(self.id), int(new_track.det_ind),
            float(pred[0]), float(pred[1]), float(pred[2]), float(pred[3]),
            float(det[0]), float(det[1]), float(det[2]), float(det[3]),
            float(new_track.conf), s_raw, o_raw, iou, float(self._last_r_scale), int(reactivated)))

    def update(self, new_track, frame_id):
        # same steps as the parent; the only change is the extra r_scale argument
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.history_observations.append(self.xyxy)

        if GatedSTrack.detail_log_enabled:
            pred_xyxy = np.array(self.xyxy, dtype=np.float64)   # before the update = predicted box
            signals = self._raw_signals(new_track)
        r_scale = self._r_scale(new_track)
        self._record(r_scale)
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xyah, r_scale)
        if self.r_mode == "residual":
            self._residual_push(new_track.xyah)

        self.state = _bt.TrackState.Tracked
        self.is_activated = True
        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind
        if GatedSTrack.detail_log_enabled:
            self._log_detail(new_track, frame_id, pred_xyxy, signals, reactivated=False)

    def re_activate(self, new_track, frame_id, new_id=False):
        # Set the current frame before deriving any time-aware signal.  The
        # optional crowding EMA uses this value to account for lost-frame gaps.
        self.frame_id = frame_id
        if GatedSTrack.detail_log_enabled:
            pred_xyxy = np.array(self.xyxy, dtype=np.float64)
            signals = self._raw_signals(new_track)
        r_scale = self._r_scale(new_track)      # after a long loss the IoU is usually low, so the gate of ② is closed
        self._record(r_scale)
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xyah, r_scale)
        if self.r_mode == "residual":
            self._residual_push(new_track.xyah)

        self.tracklet_len = 0
        self.state = _bt.TrackState.Tracked
        self.is_activated = True
        if new_id:
            self.id = self.next_id()
        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind
        if GatedSTrack.detail_log_enabled:
            self._log_detail(new_track, frame_id, pred_xyxy, signals, reactivated=True)


def _iou_hook(orig):
    """Wrap `iou_distance` and keep this round's IoU matrix and the row state mask.

    The three association rounds of `bytetrack.py` each call
    `iou_distance(tracks, detections)`; the track boxes are `track.xyxy` after
    `multi_predict`, i.e. the predicted boxes. `fuse_score` multiplies the
    confidence in afterwards, so the IoU is taken here, before that.

    BoxMOT also accepts ndarrays (no object identity); such calls clear the
    context, and the competition term is then 0.
    """
    def hook(atracks, btracks):
        d = orig(atracks, btracks)
        if (len(atracks) and isinstance(atracks[0], np.ndarray)) or \
           (len(btracks) and isinstance(btracks[0], np.ndarray)):
            GatedSTrack._ctx_clear()
            return d
        GatedSTrack._ctx_ious = 1.0 - d      # a new array, not affected by the later fuse_score
        GatedSTrack._ctx_rows = {id(t): i for i, t in enumerate(atracks)}
        GatedSTrack._ctx_cols = {id(t): j for j, t in enumerate(btracks)}
        GatedSTrack._ctx_tracked = np.array(
            [t.state == _bt.TrackState.Tracked for t in atracks], dtype=bool)
        GatedSTrack._ctx_cost = None         # filled by the linear_assignment hook
        GatedSTrack._ctx_thresh = None
        return d
    return hook


def _assign_hook(orig):
    """Wrap `linear_assignment` and keep the final cost matrix and the round's threshold.

    This decides which track can take a detection: the cost includes
    `fuse_score` in rounds 1 and 3, and `lap.lapjv(cost_limit=thresh)` rejects
    pairs with cost > thresh. The second ByteTrack round does not call
    `fuse_score`, so the cost is taken as it is rather than recomputed.

    If the shape differs from the matrix kept by the `iou_distance` hook, the
    assumed call order was broken; the context is then cleared and the
    competition term is 0.
    """
    def hook(cost_matrix, thresh):
        M = GatedSTrack._ctx_ious
        if M is not None and getattr(cost_matrix, "shape", None) == M.shape:
            GatedSTrack._ctx_cost = np.asarray(cost_matrix).copy()
            GatedSTrack._ctx_thresh = float(thresh)
        else:
            GatedSTrack._ctx_clear()
        return orig(cost_matrix, thresh)
    return hook


@contextlib.contextmanager
def _patched_bytetrack(cls):
    """Inside the with block, replace the module-level `STrack` of bytetrack by cls and
    wrap `iou_distance` / `linear_assignment` with the context hooks. The hooks do
    not change any return value; try/finally restores everything.
    """
    old = (_bt.STrack, _bt.iou_distance, _bt.linear_assignment)
    _bt.STrack = cls
    _bt.iou_distance = _iou_hook(old[1])
    _bt.linear_assignment = _assign_hook(old[2])
    try:
        yield
    finally:
        (_bt.STrack, _bt.iou_distance, _bt.linear_assignment) = old


class GatedByteTrack(ByteTrack):
    """ByteTrack with the GlideMOT measurement-noise rule.

    With all gains at 0 the output is bit-identical to the host ByteTrack.
    `conf_ema=0` and `compete_gain=0` (both off) are the settings of the paper.
    """

    def __init__(self, *args, r_gain: float = 0.0, r_flat: float = 0.0,
                 conf_ema: float = 0.0, compete_gain: float = 0.0,
                 compete_gated: bool = True, disp_gain: float = 0.0,
                 disp_s_max: float = 4.0, ovl_gain: float = 0.0,
                 pred_crowd_gain: float = 0.0, pred_crowd_cap: float = 0.8,
                 pred_crowd_threshold: float = 0.0,
                 pred_crowd_metric: str = "max_iou",
                 pred_crowd_mode: str = "agreement",
                 pred_crowd_deform_tau: float = 0.25,
                 pred_crowd_deform_metric: str = "area",
                 pred_crowd_min_iou: float = 0.1,
                 pred_crowd_ema_alpha: float = 0.0,
                 pred_crowd_tracked_only: bool = True,
                 pred_crowd_match_gate: bool = True,
                 disp_gate_lo: float = 0.0, disp_gate_hi: float = 0.0,
                 r_total_max: float = 0.0, r_mode: str = "tri",
                 snsa_alpha: float = 1.0, nct_sigma: float = 3.0,
                 utrack_floor: float = 1e-3, detail_log: bool = False,
                 residual_window: int = 5, residual_floor: float = 1e-3,
                 learned_model: Optional[dict] = None, learned_floor: float = 1e-3,
                 learned_cap: float = 36.0, learned_gain: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.detail_log = bool(detail_log)   # update_log read-only hook; off by default
        if r_mode not in ("tri", "gate_only", "conf_only", "nct", "nct_code", "snsa", "utrack", "maxvar", "nsa_x_glide",
                          "residual", "learned_free", "learned_amp"):
            raise ValueError(f"unknown r_mode {r_mode!r}")
        self.r_mode = str(r_mode)
        self.snsa_alpha = float(snsa_alpha)
        self.nct_sigma = float(nct_sigma)
        self.utrack_floor = float(utrack_floor)
        if self.snsa_alpha <= 0.0 or self.nct_sigma <= 0.0 or self.utrack_floor <= 0.0:
            raise ValueError("snsa_alpha / nct_sigma / utrack_floor must be positive")
        self.residual_window = int(residual_window)
        self.residual_floor = float(residual_floor)
        if self.residual_window < 1 or self.residual_floor <= 0.0:
            raise ValueError("residual_window must be >= 1 and residual_floor positive")
        self.learned_floor = float(learned_floor)
        self.learned_cap = float(learned_cap)
        self.learned_gain = float(learned_gain)
        if self.learned_floor <= 0.0 or self.learned_cap < 1.0 or self.learned_gain <= 0.0:
            raise ValueError("learned_floor / learned_gain must be positive and learned_cap >= 1")
        self.learned_model = None
        if self.r_mode in ("learned_free", "learned_amp"):
            if learned_model is None:
                raise ValueError("learned_* modes need learned_model "
                                 "(the weight dictionary trained by control_learned_r)")
            need = ("W1", "b1", "W2", "b2", "W3", "b3", "mu", "sd")
            if any(k not in learned_model for k in need):
                raise ValueError(f"learned_model is missing keys; needs {need}")
            self.learned_model = {k: np.asarray(learned_model[k], dtype=np.float64) for k in need}
            if self.learned_model["W1"].shape[1] != 4 or self.learned_model["mu"].shape != (4,):
                raise ValueError("learned_model must take 4 inputs (s, c, o, IoU)")
        self._frame_var: Optional[np.ndarray] = None
        if getattr(self, "per_class", False):
            raise ValueError(
                "per_class=True splits dets by class, so det_ind is no longer the input row "
                "and the signal arrays would not line up. Use per_class=False (single person class).")
        self.r_gain = float(r_gain)
        self.r_flat = float(r_flat)
        self.conf_ema = float(conf_ema)
        self.compete_gain = float(compete_gain)
        self.compete_gated = bool(compete_gated)
        self.disp_gain = float(disp_gain)
        self.disp_s_max = float(disp_s_max)
        self.ovl_gain = float(ovl_gain)
        self.pred_crowd_gain = float(pred_crowd_gain)
        self.pred_crowd_cap = float(pred_crowd_cap)
        self.pred_crowd_threshold = float(pred_crowd_threshold)
        self.pred_crowd_metric = str(pred_crowd_metric)
        self.pred_crowd_mode = str(pred_crowd_mode)
        self.pred_crowd_deform_tau = float(pred_crowd_deform_tau)
        self.pred_crowd_deform_metric = str(pred_crowd_deform_metric)
        self.pred_crowd_min_iou = float(pred_crowd_min_iou)
        self.pred_crowd_ema_alpha = float(pred_crowd_ema_alpha)
        self.pred_crowd_tracked_only = bool(pred_crowd_tracked_only)
        self.pred_crowd_match_gate = bool(pred_crowd_match_gate)
        self.disp_gate_lo = float(disp_gate_lo)
        self.disp_gate_hi = float(disp_gate_hi)
        self.r_total_max = float(r_total_max)
        for name, value in (("r_gain", self.r_gain),
                            ("r_flat", self.r_flat),
                            ("conf_ema", self.conf_ema),
                            ("compete_gain", self.compete_gain),
                            ("disp_gain", self.disp_gain),
                            ("disp_s_max", self.disp_s_max),
                            ("ovl_gain", self.ovl_gain),
                            ("pred_crowd_gain", self.pred_crowd_gain),
                            ("pred_crowd_cap", self.pred_crowd_cap),
                            ("pred_crowd_threshold", self.pred_crowd_threshold),
                            ("pred_crowd_deform_tau", self.pred_crowd_deform_tau),
                            ("pred_crowd_min_iou", self.pred_crowd_min_iou),
                            ("pred_crowd_ema_alpha", self.pred_crowd_ema_alpha),
                            ("disp_gate_lo", self.disp_gate_lo),
                            ("disp_gate_hi", self.disp_gate_hi),
                            ("r_total_max", self.r_total_max)):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if (self.r_flat < 0.0 or self.r_gain < 0.0 or self.disp_gain < 0.0
                or self.ovl_gain < 0.0 or self.pred_crowd_gain < 0.0
                or self.r_total_max < 0.0):
            raise ValueError(
                "r_flat/r_gain/disp_gain/ovl_gain/pred_crowd_gain/"
                "r_total_max must not be negative")
        if not 0.0 <= self.conf_ema <= 1.0:
            raise ValueError("conf_ema must be in [0, 1]")
        if not (0.0 <= self.disp_gate_lo <= 1.0 and 0.0 <= self.disp_gate_hi <= 1.0):
            raise ValueError("disp_gate_lo/hi are IoU values and must be in [0, 1]")
        if self.compete_gain < 0.0:
            raise ValueError("compete_gain must not be negative")
        if self.pred_crowd_metric == "max_iou":
            if not (0.0 < self.pred_crowd_cap < 1.0):
                raise ValueError("pred_crowd_cap must be in (0, 1) for max_iou")
        elif self.pred_crowd_cap <= 0.0:
            raise ValueError("pred_crowd_cap must be positive for sum_ioi")
        if not (0.0 <= self.pred_crowd_threshold < self.pred_crowd_cap):
            raise ValueError(
                "pred_crowd_threshold must satisfy 0 <= threshold < cap")
        if self.pred_crowd_metric not in ("max_iou", "sum_ioi"):
            raise ValueError("pred_crowd_metric must be 'max_iou' or 'sum_ioi'")
        if self.pred_crowd_mode not in (
                "agreement", "deformation", "deformation_soft", "shrink"):
            raise ValueError(
                "pred_crowd_mode must be agreement/deformation/"
                "deformation_soft/shrink")
        if self.pred_crowd_deform_metric not in ("area", "shape"):
            raise ValueError(
                "pred_crowd_deform_metric must be 'area' or 'shape'")
        if self.pred_crowd_deform_tau <= 0.0:
            raise ValueError("pred_crowd_deform_tau must be positive")
        if not (0.0 <= self.pred_crowd_min_iou <= 1.0):
            raise ValueError("pred_crowd_min_iou must be in [0, 1]")
        if not (0.0 <= self.pred_crowd_ema_alpha <= 1.0):
            raise ValueError("pred_crowd_ema_alpha must be in [0, 1]")
        if self.disp_s_max <= 0.0:
            raise ValueError("disp_s_max must be positive")
        # R is only enlarged; 0 means no cap
        if 0.0 < self.r_total_max < 1.0:
            raise ValueError("r_total_max must be 0 or >= 1")
        if 0.0 < self.r_flat < 1.0:
            raise ValueError("r_flat must be 0 or >= 1")
        self._frame_disp: Optional[np.ndarray] = None
        self._frame_ovl: Optional[np.ndarray] = None
        self.kalman_filter = GatedNSAKalmanFilterXYAH()
        # only the transplanted controls may shrink R below R0
        self.kalman_filter.allow_shrink = self.r_mode in ("nct", "nct_code", "snsa", "utrack", "nsa_x_glide",
                                                          "residual", "learned_free")
        GatedSTrack.r_scale_log = []      # statistics per sequence
        GatedSTrack.compete_log = []
        GatedSTrack.disp_log = []
        GatedSTrack.ovl_log = []
        GatedSTrack.pred_crowd_log = []
        GatedSTrack.pred_crowd_scale_log = []
        GatedSTrack.detail_log = []
        GatedSTrack._frame_pred_boxes = None
        GatedSTrack._frame_pred_rows = {}
        GatedSTrack._frame_pred_tracked = None

    def set_dispersion(self, d: Optional[np.ndarray]) -> None:
        """Set the per-detection centre dispersion (pixels) of this frame, in the row order of the detections.

        Computed by `glidemot.dispersion.frame_dispersion`. None means no dispersion
        for this frame (signal ① gives factor 1). Call it every frame: otherwise the
        previous frame's array is used; `update()` rejects a length mismatch but
        cannot detect an array of the right length from another frame.
        """
        if d is None:
            self._frame_disp = None
            return
        arr = np.asarray(d, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"the dispersion array must be 1-D, got shape={arr.shape}")
        if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("the dispersion array must be finite and non-negative")
        # copy, so a caller reusing the array next frame cannot change this frame's signal
        self._frame_disp = arr.copy()

    def set_overlap(self, o: Optional[np.ndarray]) -> None:
        """Set the per-detection overlap of this frame (signal ③), in the row order of the detections, values in [0, 1].

        Computed by `glidemot.baseline_proxies.frame_proxy` (IoU or IoI version).
        """
        if o is None:
            self._frame_ovl = None
            return
        arr = np.asarray(o, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"the overlap array must be 1-D, got shape={arr.shape}")
        if np.any(~np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError("the overlap values must be finite and in [0, 1]")
        self._frame_ovl = arr.copy()

    def set_measurement_var(self, v: Optional[np.ndarray]) -> None:
        """Set the per-detection cluster variance in measurement space (x, y, a, h) (N×4, NaN = no cluster).

        Only used by the utrack / maxvar controls. Row order as the detections.
        """
        if v is None:
            self._frame_var = None
            return
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"the cluster-variance array must be N×4, got shape={arr.shape}")
        finite = np.isfinite(arr)
        if np.any(arr[finite] < 0.0):
            raise ValueError("cluster variances must be non-negative (NaN for no cluster)")
        self._frame_var = arr.copy()

    def update(self, dets, img, embs: Optional[np.ndarray] = None):
        """Advance ByteTrack by one frame, including frames without detections.

        Args:
            dets: Floating (N, 6) NumPy array of main detections in pixel
                [x1, y1, x2, y2, confidence, class_id] order. Pass an empty
                (0, 6) array for a frame with no detections.
            img: H x W x 3 NumPy frame. A zero image of the same size works.
            embs: Optional BoxMOT embeddings, unused by ByteTrack. Pass None.

        Returns:
            NumPy rows [x1, y1, x2, y2, track_id, confidence, class_id, det_ind]
            with filtered boxes. det_ind indexes the input rows from zero.
            Check len(out) before indexing columns. Empty output can be 1-D.

        Gains default to zero (host only). The paper uses PAPER_BYTETRACK_KWARGS,
        the sequence frame rate and PAPER_GAINS. Before every update, call
        set_dispersion with owned-cluster centre dispersion from the loose pool
        (pixels) and set_overlap with main-box IoI in [0, 1]. Both vectors
        follow the N main rows, including length zero. Pass None to clear an
        unused signal. Values persist and a stale vector of the same length
        passes validation. glidemot.integration.update_frame handles both
        signals for the full method.
        """
        for label, sig in (("dispersion", self._frame_disp), ("overlap", self._frame_ovl),
                           ("cluster-variance", self._frame_var)):
            if sig is not None and len(sig) != len(dets):
                raise ValueError(
                    f"{label} array length {len(sig)} != number of detections {len(dets)}; "
                    f"det_ind is the row index of dets, so the signals must line up with them")
        GatedSTrack.r_mode = self.r_mode
        GatedSTrack.detail_log_enabled = self.detail_log
        GatedSTrack.snsa_alpha = self.snsa_alpha
        GatedSTrack.nct_sigma = self.nct_sigma
        GatedSTrack.utrack_floor = self.utrack_floor
        GatedSTrack.residual_window = self.residual_window
        GatedSTrack.residual_floor = self.residual_floor
        GatedSTrack.learned_model = self.learned_model
        GatedSTrack.learned_floor = self.learned_floor
        GatedSTrack.learned_cap = self.learned_cap
        GatedSTrack.learned_gain = self.learned_gain
        GatedSTrack._frame_var = self._frame_var
        GatedSTrack.r_gain = self.r_gain
        GatedSTrack.r_flat = self.r_flat
        GatedSTrack.conf_ema_alpha = self.conf_ema
        GatedSTrack.compete_gain = self.compete_gain
        GatedSTrack.compete_gated = self.compete_gated
        GatedSTrack.disp_gain = self.disp_gain
        GatedSTrack.disp_s_max = self.disp_s_max
        GatedSTrack.ovl_gain = self.ovl_gain
        GatedSTrack.pred_crowd_gain = self.pred_crowd_gain
        GatedSTrack.pred_crowd_cap = self.pred_crowd_cap
        GatedSTrack.pred_crowd_threshold = self.pred_crowd_threshold
        GatedSTrack.pred_crowd_metric = self.pred_crowd_metric
        GatedSTrack.pred_crowd_mode = self.pred_crowd_mode
        GatedSTrack.pred_crowd_deform_tau = self.pred_crowd_deform_tau
        GatedSTrack.pred_crowd_deform_metric = self.pred_crowd_deform_metric
        GatedSTrack.pred_crowd_min_iou = self.pred_crowd_min_iou
        GatedSTrack.pred_crowd_ema_alpha = self.pred_crowd_ema_alpha
        GatedSTrack.pred_crowd_tracked_only = self.pred_crowd_tracked_only
        GatedSTrack.pred_crowd_match_gate = self.pred_crowd_match_gate
        GatedSTrack.disp_gate_lo = self.disp_gate_lo
        GatedSTrack.disp_gate_hi = self.disp_gate_hi
        GatedSTrack.r_total_max = self.r_total_max
        GatedSTrack._frame_disp = self._frame_disp
        GatedSTrack._frame_ovl = self._frame_ovl
        GatedSTrack._ctx_clear()          # do not carry the previous frame's matrices over
        GatedSTrack._frame_pred_boxes = None
        GatedSTrack._frame_pred_rows = {}
        GatedSTrack._frame_pred_tracked = None
        with _patched_bytetrack(GatedSTrack):
            return super().update(dets, img, embs)
