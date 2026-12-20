# -*- coding: utf-8 -*-
# GlideMOT extends BoxMOT 16.0.8 projection and prediction to scale R and Q.
# Source notice added 2026-12-13. See NOTICE and LICENSE (AGPL-3.0-only).
"""PAKF control: the noise rules of the Power-Adaptive Kalman Filter, transplanted into this framework.

Source
------
Liu et al., *Adaptive Kalman Filter with power transformation for online
multi-object tracking*, Multimedia Systems (2023).
Official code: <https://github.com/LiYi199983/PAKF>.

Why transplant instead of running the original code
---------------------------------------------------
The original repository has its own YOLOX weights, evaluation scripts and
MOT17 split, so its numbers would not be comparable (other detections, frame
ranges and evaluation). To measure PAKF's jitter on the same input, its noise
rules are put on our detections and protocol. This module reimplements the
rules, not the repository. Two deliberate differences:

  1. The base R0 is BoxMOT's (`_get_measurement_noise_std`), not PAKF's own.
     Both have the same form (`[0.05h, 0.05h, 1e-1, 0.05h]`), but a shared
     base makes the scale factors directly comparable.
  2. Only the noise rules are transplanted; association, track management and
     detections are those of the host, as for the other methods.

The two parts of PAKF (names from the paper)
--------------------------------------------
::

    PA-U (measurement noise R):  R = (1 - conf^beta) · R0 ,     beta  = 0.1
    PA-P (process noise Q):      Q = (1 - IoU^alpha) · Q0 ,     alpha = 25

The IoU is the cell of the association matrix for the track and its matched
detection (`1 - cost`): in rounds 1 and 3 it includes `fuse_score`, in round 2
it is the plain IoU distance, as in the original (`mytrack.py:224/246`).

Direction opposite to GlideMOT
------------------------------
With beta = 0.1, 1 - conf^0.1 is only 0.006 to 0.21 for conf in [0.1, 0.96]:
PAKF shrinks R by a factor of 5 to 150 (more confident -> closer to the
detection, for localisation accuracy). GlideMOT enlarges R (to reduce jitter).

Implementation
--------------
* Independent of `gated_bytetrack.py`: no shared class variables, no
  subclass of `GatedSTrack`, so the GlideMOT check "all gains 0 => identical
  to the host" is not affected.
* `PAKF_ENABLE_U/P` switch each half off separately, to see whether a change
  in jitter comes from R or from Q. With both off the output is bit-identical
  to the host ByteTrack (`control_pakf` checks this).
* `project()` allows r_scale < 1 (the GlideMOT filter
  `GatedNSAKalmanFilterXYAH` forbids it), which is why this module is
  separate.
"""
from __future__ import annotations

import contextlib
import math
from typing import List, Optional, Tuple

import numpy as np

from .boxmot_bridge import ensure_boxmot_importable

ensure_boxmot_importable()

import boxmot.trackers.bytetrack.bytetrack as _bt          # noqa: E402
from boxmot.motion.kalman_filters.aabb.xyah_kf import \
    KalmanFilterXYAH                                        # noqa: E402
from boxmot.trackers.bytetrack.bytetrack import (ByteTrack,  # noqa: E402
                                                 STrack)

# Lower bound on R. conf = 1.0 makes 1-conf^beta exactly 0, and a zero R would make
# cho_factor fail. The largest YOLOX-X confidence on MOT17 is 0.962, so the floor is
# not reached in practice; it is kept, and every use is counted.
_R_FLOOR = 1e-6


class PAKFKalmanFilterXYAH(KalmanFilterXYAH):
    """Kalman filter that allows R to shrink and scales Q per track."""

    def project(self, mean: np.ndarray, covariance: np.ndarray,
                r_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """The third argument is a scale of R (may be < 1).

        The parent default 0.0 has the confidence meaning and is changed to 1.0;
        otherwise calls without the argument (such as `gating_distance`) would set R
        to zero.
        """
        std = self._get_measurement_noise_std(mean, 0.0)
        r = float(r_scale)
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(f"r_scale must be finite and positive, got {r_scale!r}")
        s = math.sqrt(r)                      # acts on the variance, so the std is multiplied by sqrt(r)
        std = [s * x for x in std]

        innovation_cov = np.diag(np.square(std))
        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot(
            (self._update_mat, covariance, self._update_mat.T))
        return mean, covariance + innovation_cov

    def multi_predict_scaled(self, mean: np.ndarray, covariance: np.ndarray,
                             q_scale: Optional[np.ndarray]
                             ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised prediction with Q of track i multiplied by `q_scale[i]`.

        The scale multiplies the covariance (linearly), not the standard deviation,
        as in PAKF's `multi_predict` (`motion_cov.append(ik * b)`).

        PAKF's own `predict()` multiplies the std by k instead (covariance times k^2),
        which differs from its `multi_predict()`. ByteTrack predicts through
        multi_predict, so that version is followed here.
        """
        std_pos, std_vel = self._get_multi_process_noise_std(mean)
        sqr = np.square(np.r_[std_pos, std_vel]).T

        if q_scale is None:
            motion_cov = np.asarray([np.diag(sqr[i]) for i in range(len(mean))])
        else:
            if len(q_scale) != len(mean):
                raise ValueError(
                    f"q_scale has length {len(q_scale)} but there are {len(mean)} tracks")
            motion_cov = np.asarray([float(q_scale[i]) * np.diag(sqr[i])
                                     for i in range(len(mean))])

        mean = np.dot(mean, self._motion_mat.T)
        left = np.dot(self._motion_mat, covariance).transpose((1, 0, 2))
        covariance = np.dot(left, self._motion_mat.T) + motion_cov
        return mean, covariance


class PAKFSTrack(STrack):
    """STrack that applies PAKF's two noise rules around the Kalman filter.

    The class variables are set by `PAKFByteTrack` while the module is patched;
    only one tracker runs at a time (the same assumption as in
    `gated_bytetrack`).
    """

    shared_kalman = PAKFKalmanFilterXYAH()

    beta: float = 0.1                   # PA-U: R = (1-conf^beta)·R0
    alpha: float = 25.0                 # PA-P: Q = (1-IoU^alpha)·Q0
    enable_u: bool = True               # off = R unchanged
    enable_p: bool = True               # off = Q unchanged

    r_scale_log: List[float] = []
    q_scale_log: List[float] = []
    r_floor_hits: int = 0               # number of updates cut by the floor of R (expected 0)

    # association context of this frame, filled by the wrapped iou_distance / linear_assignment
    _ctx_cost: Optional[np.ndarray] = None
    _ctx_shape: Optional[tuple] = None
    _ctx_rows: dict = {}
    _ctx_cols: dict = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # PAKF's initiate returns k = 1, so the first prediction of a new track does not scale Q
        self.k: float = 1.0

    # ---------------------------------------------------------------- context
    @classmethod
    def _ctx_clear(cls) -> None:
        cls._ctx_cost = None
        cls._ctx_shape = None
        cls._ctx_rows = {}
        cls._ctx_cols = {}

    # ---------------------------------------------------------------- predict
    @staticmethod
    def multi_predict(stracks):
        """Same steps as the parent; the only change is that each track's k is passed on."""
        if len(stracks) == 0:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != _bt.TrackState.Tracked:
                multi_mean[i][7] = 0
        q_scale = (np.asarray([float(getattr(st, "k", 1.0)) for st in stracks])
                   if PAKFSTrack.enable_p else None)
        multi_mean, multi_covariance = \
            PAKFSTrack.shared_kalman.multi_predict_scaled(
                multi_mean, multi_covariance, q_scale)
        for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
            stracks[i].mean = mean
            stracks[i].covariance = cov

    # ---------------------------------------------------------------- the two rules
    def _r_scale(self, new_track: "STrack") -> float:
        """PA-U: R = (1 - conf^beta) · R0."""
        if not PAKFSTrack.enable_u:
            return 1.0
        conf = float(np.clip(new_track.conf, 0.0, 1.0))
        r = 1.0 - conf ** PAKFSTrack.beta
        if r < _R_FLOOR:
            PAKFSTrack.r_floor_hits += 1
            r = _R_FLOOR
        return r

    def _new_k(self, new_track: "STrack") -> float:
        """PA-P: k = 1 - IoU^alpha, with the IoU taken as `1 - cost` from the association matrix.

        Without context (a shape mismatch, or BoxMOT passed ndarrays) the result is
        1.0, i.e. Q is not scaled, as in the host.
        """
        if not PAKFSTrack.enable_p:
            return 1.0
        cost = PAKFSTrack._ctx_cost
        if cost is None:
            return 1.0
        i = PAKFSTrack._ctx_rows.get(id(self))
        j = PAKFSTrack._ctx_cols.get(id(new_track))
        if i is None or j is None:
            return 1.0
        iou = float(np.clip(1.0 - cost[i, j], 0.0, 1.0))
        return float(1.0 - iou ** PAKFSTrack.alpha)

    def _apply(self, new_track: "STrack") -> None:
        r_scale = self._r_scale(new_track)
        PAKFSTrack.r_scale_log.append(float(r_scale))
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xyah, r_scale)
        self.k = self._new_k(new_track)
        PAKFSTrack.q_scale_log.append(float(self.k))

    # ---------------------------------------------------------------- update
    def update(self, new_track, frame_id):
        # same steps as the parent; only the Kalman call goes through _apply
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.history_observations.append(self.xyxy)

        self._apply(new_track)

        self.state = _bt.TrackState.Tracked
        self.is_activated = True
        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind

    def re_activate(self, new_track, frame_id, new_id=False):
        self._apply(new_track)

        self.tracklet_len = 0
        self.state = _bt.TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.id = self.next_id()
        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind


def _iou_hook(orig):
    """Keep the row and column identities of this round's `iou_distance` for `_new_k`."""
    def hook(atracks, btracks):
        d = orig(atracks, btracks)
        if (len(atracks) and isinstance(atracks[0], np.ndarray)) or \
           (len(btracks) and isinstance(btracks[0], np.ndarray)):
            PAKFSTrack._ctx_clear()
            return d
        PAKFSTrack._ctx_shape = np.asarray(d).shape
        PAKFSTrack._ctx_rows = {id(t): i for i, t in enumerate(atracks)}
        PAKFSTrack._ctx_cols = {id(t): j for j, t in enumerate(btracks)}
        PAKFSTrack._ctx_cost = None          # filled by the linear_assignment hook
        return d
    return hook


def _assign_hook(orig):
    """Keep the cost matrix passed to the assignment (includes fuse_score in rounds 1 and 3).

    This is the matrix the original PAKF reads (`dists[itracked, idet]`). On a
    shape mismatch the context is cleared and `_new_k` returns 1.0.
    """
    def hook(cost_matrix, thresh):
        shape = PAKFSTrack._ctx_shape
        if shape is not None and getattr(cost_matrix, "shape", None) == shape:
            PAKFSTrack._ctx_cost = np.asarray(cost_matrix).copy()
        else:
            PAKFSTrack._ctx_clear()
        return orig(cost_matrix, thresh)
    return hook


@contextlib.contextmanager
def _patched_bytetrack(cls):
    """While patched, replace the module-level STrack by cls and wrap two functions with read-only hooks."""
    old = (_bt.STrack, _bt.iou_distance, _bt.linear_assignment)
    _bt.STrack = cls
    _bt.iou_distance = _iou_hook(old[1])
    _bt.linear_assignment = _assign_hook(old[2])
    try:
        yield
    finally:
        (_bt.STrack, _bt.iou_distance, _bt.linear_assignment) = old


class PAKFByteTrack(ByteTrack):
    """ByteTrack with the PAKF noise rules.

    With `enable_u=False, enable_p=False` the output is bit-identical to the host
    ByteTrack (`control_pakf` checks this).
    """

    def __init__(self, *args, enable_u: bool = True, enable_p: bool = True,
                 beta: float = 0.1, alpha: float = 25.0, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self, "per_class", False):
            raise ValueError("single person class: per_class must be False")
        for name, v in (("beta", beta), ("alpha", alpha)):
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {v!r}")
        self.enable_u = bool(enable_u)
        self.enable_p = bool(enable_p)
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.kalman_filter = PAKFKalmanFilterXYAH()
        PAKFSTrack.r_scale_log = []       # statistics per sequence
        PAKFSTrack.q_scale_log = []
        PAKFSTrack.r_floor_hits = 0
        PAKFSTrack._ctx_clear()

    def update(self, dets, img, embs: Optional[np.ndarray] = None):
        PAKFSTrack.enable_u = self.enable_u
        PAKFSTrack.enable_p = self.enable_p
        PAKFSTrack.beta = self.beta
        PAKFSTrack.alpha = self.alpha
        PAKFSTrack._ctx_clear()           # do not carry the previous frame's matrices over
        with _patched_bytetrack(PAKFSTrack):
            return super().update(dets, img, embs)
