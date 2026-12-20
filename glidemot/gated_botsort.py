# -*- coding: utf-8 -*-
# Based on BoxMOT 16.0.8 by Mikel Broström and contributors (AGPL-3.0).
# GlideMOT modifies the BoT-SORT update and reactivation steps to scale R.
# Attribution updated 2026-12-13. See NOTICE and LICENSE.
"""GlideMOT on the BoxMOT BoT-SORT host.

GlideMOT changes only the measurement noise R, so hosts differ for it only in
how R is built. The three motion-only trackers of BoxMOT used in the paper:

    ByteTrack   state (x, y, a, h)   std of R depends on h
    BoT-SORT    state (x, y, w, h)   std of R depends on w and h
    OC-SORT     state (x, y, s, r)   R0 = diag(1, 1, 10, 10), independent of box size

Same signal code as the ByteTrack host
--------------------------------------
`GatedBotSTrack` below binds the signal methods of
`gated_bytetrack.GatedSTrack` as function objects, so both hosts run the same
code. The signals do not depend on the state parameterisation:

    ① dispersion   needs `self.mean[3]` (h in both parameterisations) and
                   `kalman_filter._std_weight_position`
    ② confidence   needs conf and IoU(self.xyxy, det.xyxy)
    ③ overlap      needs only the overlap between detections

The gains need no re-calibration: R = R0·(1+λs)·(1+k(1−c)·IoU)·(1+μo) is
multiplicative, so a factor means the same on any R0.

Host settings
-------------
1. Camera-motion compensation. By default this class uses an identity
   compensation (`_IdentityCMC`), which accepts a dummy frame (used by the
   identity-CMC control, `experiments/control_botsort_identity_cmc.py`). The paper's
   BoT-SORT results run with BoxMOT's ECC, which
   `experiments/main_botsort.py` plugs in for both the host and
   host + GlideMOT.
2. ReID off (`with_reid=False`): the motion-only branch, like the other hosts.

Track ID counter
----------------
BoT-SORT has its own `BaseTrack._count` (a different class variable from
ByteTrack's). Reset it with `reset_botsort_ids()` of this module;
`boxmot_bridge.reset_track_ids()` resets the ByteTrack one.
"""
from __future__ import annotations

import contextlib
import math
from typing import Optional

import numpy as np

from .boxmot_bridge import ensure_boxmot_importable

ensure_boxmot_importable()

import boxmot.trackers.botsort.botsort as _bs_mod            # noqa: E402
import boxmot.trackers.botsort.botsort_track as _bs          # noqa: E402
from boxmot.motion.kalman_filters.aabb.xywh_kf import \
    KalmanFilterXYWH                                          # noqa: E402
from boxmot.trackers.botsort.basetrack import (BaseTrack,     # noqa: E402
                                               TrackState)
from boxmot.trackers.botsort.botsort import BotSort           # noqa: E402

from .gated_bytetrack import GatedSTrack                      # noqa: E402


def reset_botsort_ids() -> None:
    """Reset the BoT-SORT track ID counter; call it before every sequence.

    BoT-SORT and ByteTrack each have their own `BaseTrack._count`, and
    `boxmot_bridge.reset_track_ids()` resets the ByteTrack one. Without the reset
    IDs keep counting across sequences, and the result files depend on the order
    in which sequences are run.
    """
    BaseTrack.clear_count()


class _IdentityCMC:
    """Identity camera-motion compensation, independent of image content.

    Returns the 2x3 identity affine, so `STrack.multi_gmc` leaves the states
    unchanged. Both sides of the identity-CMC control use this stub.
    """

    def apply(self, img, dets):
        return np.eye(2, 3, dtype=np.float64)


class GatedNSAKalmanFilterXYWH(KalmanFilterXYWH):
    """Kalman filter whose `project()` takes an R scale instead of a confidence.

    Line for line the same as `gated_bytetrack.GatedNSAKalmanFilterXYAH`, with
    the XYWH parent; both parents derive from `BaseKalmanFilter`, and `project()`
    and `_get_measurement_noise_std()` have the same signatures.

        std <- std * sqrt(r_scale)      =>      R = diag(std^2) = R0 * r_scale

    The scale acts on the variance, so the standard deviation is multiplied by
    sqrt(r_scale). The default is 1.0, not the parent's 0.0 (confidence meaning),
    which would set R to zero in calls without the argument.
    """

    def project(self, mean: np.ndarray, covariance: np.ndarray,
                r_scale: float = 1.0):
        std = self._get_measurement_noise_std(mean, 0.0)
        r = float(r_scale)
        if not math.isfinite(r) or r < 1.0:
            raise ValueError(f"r_scale must be finite and >= 1, got {r_scale!r}")
        s = math.sqrt(r)
        std = [s * x for x in std]

        innovation_cov = np.diag(np.square(std))
        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot(
            (self._update_mat, covariance, self._update_mat.T))
        return mean, covariance + innovation_cov


# Attributes forwarded to the class attributes of GatedSTrack: all parameters and the frame context.
# Extracted from GatedSTrack automatically (methods and dunders excluded), so a new
# parameter of the ByteTrack host needs no change here and the two hosts cannot get out of sync.
_PROXIED = frozenset(
    name for name, value in vars(GatedSTrack).items()
    if not name.startswith("__")
    and not callable(value)
    and not isinstance(value, (staticmethod, classmethod, property))
)


class GatedBotSTrack(_bs.STrack):
    """BoT-SORT track with the same signal computation as the ByteTrack host.

    The signal methods are bound as function objects, not copied, so both hosts
    run the same code.
    """

    shared_kalman = GatedNSAKalmanFilterXYWH()

    # ---- signal computation: the ByteTrack host's methods, bound as they are ----
    _conf_smoothed = GatedSTrack._conf_smoothed
    _competition = GatedSTrack._competition
    _disp_gate = GatedSTrack._disp_gate
    _disp_scale = GatedSTrack._disp_scale
    _ovl_scale = GatedSTrack._ovl_scale
    _pred_crowd_scale = GatedSTrack._pred_crowd_scale
    _r_scale = GatedSTrack._r_scale
    _record = GatedSTrack._record

    def __getattr__(self, name):
        """Read parameters and frame context from `GatedSTrack`, so there is one configuration.

        `__getattr__` is only called when normal lookup fails, so instance
        attributes (e.g. `_conf_ema` after its first assignment) still take
        precedence. Names outside the list raise AttributeError as usual.
        """
        if name in _PROXIED:
            return getattr(GatedSTrack, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}")

    # ---- predict: run the parent step, then keep a snapshot of the predicted boxes ----
    @staticmethod
    def multi_predict(stracks):
        """As in the ByteTrack host, but with BoT-SORT's own `STrack.multi_predict` and `TrackState`.

        The ByteTrack version uses ByteTrack's `TrackState`. `Tracked` is 1 in both,
        but BoT-SORT also has `LongLost`, and `Removed` differs (4 vs 3).
        """
        _bs.STrack.multi_predict(stracks)
        if not stracks:
            GatedSTrack._frame_pred_boxes = np.zeros((0, 4), dtype=np.float64)
            GatedSTrack._frame_pred_rows = {}
            GatedSTrack._frame_pred_tracked = np.zeros(0, dtype=bool)
            return
        GatedSTrack._frame_pred_boxes = np.asarray(
            [np.asarray(t.xyxy, dtype=np.float64).copy() for t in stracks],
            dtype=np.float64)
        GatedSTrack._frame_pred_rows = {id(t): i for i, t in enumerate(stracks)}
        GatedSTrack._frame_pred_tracked = np.asarray(
            [t.state == TrackState.Tracked for t in stracks], dtype=bool)

    # ---- update: same steps as the parent, plus the r_scale argument of the Kalman update ----
    def update(self, new_track, frame_id):
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.history_observations.append(self.xyxy)

        r_scale = self._r_scale(new_track)
        self._record(r_scale)
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xywh, r_scale)

        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)

        self.state = TrackState.Tracked
        self.is_activated = True
        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind
        self.update_cls(new_track.cls, new_track.conf)

    def re_activate(self, new_track, frame_id, new_id=False):
        # set frame_id first: the optional crowding EMA uses it for the lost-frame gap
        self.frame_id = frame_id
        r_scale = self._r_scale(new_track)      # after a long loss the IoU is usually low, so the gate of ② is closed
        self._record(r_scale)
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xywh, r_scale)

        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        if new_id:
            self.id = self.next_id()
        self.conf = new_track.conf
        self.cls = new_track.cls
        self.det_ind = new_track.det_ind
        self.update_cls(new_track.cls, new_track.conf)


def _iou_hook(orig):
    """Keep this round's IoU matrix and the row state mask (for the competition term).

    As in the ByteTrack host, with BoT-SORT's `TrackState`. The IoU is taken
    where `iou_distance` returns, before `fuse_score` multiplies the confidence
    in.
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
            [t.state == TrackState.Tracked for t in atracks], dtype=bool)
        GatedSTrack._ctx_cost = None         # filled by the linear_assignment hook
        GatedSTrack._ctx_thresh = None
        return d
    return hook


def _assign_hook(orig):
    """Keep the final cost matrix and the round's threshold.

    If the shape differs from the matrix kept by the `iou_distance` hook, the
    context is cleared and the competition term is 0.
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
def _patched_botsort(cls):
    """While patched, replace the module-level `STrack` of BoT-SORT by cls and wrap the two matching functions.

    The module to patch is `botsort.botsort` (the tracker takes the names from
    there), not `botsort.botsort_track`. The hooks do not change return values;
    try/finally restores everything.
    """
    old = (_bs_mod.STrack, _bs_mod.iou_distance, _bs_mod.linear_assignment)
    _bs_mod.STrack = cls
    _bs_mod.iou_distance = _iou_hook(old[1])
    _bs_mod.linear_assignment = _assign_hook(old[2])
    try:
        yield
    finally:
        (_bs_mod.STrack, _bs_mod.iou_distance,
         _bs_mod.linear_assignment) = old


class GatedBotSort(BotSort):
    """BoT-SORT with the GlideMOT measurement-noise rule.

    With all gains at 0 the output is byte-identical to the host BoT-SORT with the
    same ReID and CMC settings (`control_botsort_identity_cmc` and `main_botsort` check this).

    The parameters have the same names and meaning as in `GatedByteTrack`, so the
    same kwargs can be passed to both hosts.
    """

    def __init__(self, *args, r_gain: float = 0.0, r_flat: float = 0.0,
                 conf_ema: float = 0.0, compete_gain: float = 0.0,
                 compete_gated: bool = True, disp_gain: float = 0.0,
                 disp_s_max: float = 4.0, ovl_gain: float = 0.0,
                 disp_gate_lo: float = 0.0, disp_gate_hi: float = 0.0,
                 r_total_max: float = 0.0,
                 reid_weights=None, device: str = "cpu", half: bool = False,
                 **kwargs):
        kwargs.setdefault("with_reid", False)      # motion-only branch (see the module docstring)
        if kwargs["with_reid"]:
            raise ValueError(
                "with_reid must be False: the experiments use the motion-only branch, "
                "so that appearance features (ReID weights) do not enter the comparison")
        super().__init__(reid_weights, device, half, *args, **kwargs)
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
        self.disp_gate_lo = float(disp_gate_lo)
        self.disp_gate_hi = float(disp_gate_hi)
        self.r_total_max = float(r_total_max)
        for name, value in (("r_gain", self.r_gain), ("r_flat", self.r_flat),
                            ("conf_ema", self.conf_ema),
                            ("compete_gain", self.compete_gain),
                            ("disp_gain", self.disp_gain),
                            ("disp_s_max", self.disp_s_max),
                            ("ovl_gain", self.ovl_gain),
                            ("disp_gate_lo", self.disp_gate_lo),
                            ("disp_gate_hi", self.disp_gate_hi),
                            ("r_total_max", self.r_total_max)):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if (self.r_flat < 0.0 or self.r_gain < 0.0 or self.disp_gain < 0.0
                or self.ovl_gain < 0.0 or self.r_total_max < 0.0):
            raise ValueError(
                "r_flat/r_gain/disp_gain/ovl_gain/r_total_max must not be negative")
        if not 0.0 <= self.conf_ema <= 1.0:
            raise ValueError("conf_ema must be in [0, 1]")
        if not (0.0 <= self.disp_gate_lo <= 1.0
                and 0.0 <= self.disp_gate_hi <= 1.0):
            raise ValueError("disp_gate_lo/hi are IoU values and must be in [0, 1]")
        if self.disp_s_max <= 0.0:
            raise ValueError("disp_s_max must be positive")
        if 0.0 < self.r_total_max < 1.0:
            raise ValueError("r_total_max must be 0 or >= 1")
        if 0.0 < self.r_flat < 1.0:
            raise ValueError("r_flat must be 0 or >= 1")

        self._frame_disp: Optional[np.ndarray] = None
        self._frame_ovl: Optional[np.ndarray] = None
        self.kalman_filter = GatedNSAKalmanFilterXYWH()
        self.cmc = _IdentityCMC()          # identity CMC by default (see the module docstring)
        GatedSTrack.r_scale_log = []       # statistics per sequence
        GatedSTrack.compete_log = []
        GatedSTrack.disp_log = []
        GatedSTrack.ovl_log = []
        GatedSTrack._frame_pred_boxes = None
        GatedSTrack._frame_pred_rows = {}
        GatedSTrack._frame_pred_tracked = None

    # set_dispersion / set_overlap are bound from GatedByteTrack after the class definition
    # (end of file), so both hosts validate their inputs with the same code.

    def update(self, dets, img, embs: Optional[np.ndarray] = None):
        """Advance motion-only BoT-SORT by one frame.

        Args:
            dets: Floating (N, 6) NumPy array of main detections in pixel
                [x1, y1, x2, y2, confidence, class_id] order. Pass an empty
                (0, 6) array for a frame with no detections.
            img: H x W x 3 NumPy frame. Default identity CMC accepts a zero
                image of that size. ECC needs the actual current BGR frame,
                even when dets is empty.
            embs: Optional row-aligned embeddings. Pass None with ReID off.

        Returns:
            NumPy rows [x1, y1, x2, y2, track_id, confidence, class_id, det_ind]
            with filtered boxes. det_ind indexes the input rows from zero.
            Check len(out) before indexing columns. Empty output can be 1-D.

        Gains default to zero. experiments/main_botsort.py installs BoxMOT ECC
        on both the host and GlideMOT, keeps ReID off and uses PAPER_GAINS for
        GlideMOT. Before each update, call set_dispersion with owned-cluster
        centre dispersion from the loose pool (pixels) and set_overlap with
        main-box IoI in [0, 1]. Both vectors follow the N main rows, including
        length zero. Pass None to clear an unused signal. Values persist even
        when N stays the same. glidemot.integration.update_frame refreshes
        both signals for the full method.
        """
        for label, sig in (("dispersion", self._frame_disp),
                           ("overlap", self._frame_ovl)):
            if sig is not None and len(sig) != len(dets):
                raise ValueError(
                    f"{label} array length {len(sig)} != number of detections {len(dets)}; "
                    f"det_ind is the row index of dets, so the signals must line up with them")
        GatedSTrack.r_gain = self.r_gain
        GatedSTrack.r_flat = self.r_flat
        GatedSTrack.conf_ema_alpha = self.conf_ema
        GatedSTrack.compete_gain = self.compete_gain
        GatedSTrack.compete_gated = self.compete_gated
        GatedSTrack.disp_gain = self.disp_gain
        GatedSTrack.disp_s_max = self.disp_s_max
        GatedSTrack.ovl_gain = self.ovl_gain
        GatedSTrack.disp_gate_lo = self.disp_gate_lo
        GatedSTrack.disp_gate_hi = self.disp_gate_hi
        GatedSTrack.r_total_max = self.r_total_max
        GatedSTrack.pred_crowd_gain = 0.0   # the experimental prediction-crowding term is not used on this host
        GatedSTrack._frame_disp = self._frame_disp
        GatedSTrack._frame_ovl = self._frame_ovl
        GatedSTrack._ctx_clear()            # do not carry the previous frame's matrices over
        GatedSTrack._frame_pred_boxes = None
        GatedSTrack._frame_pred_rows = {}
        GatedSTrack._frame_pred_tracked = None
        with _patched_botsort(GatedBotSTrack):
            return super().update(dets, img, embs)


# Same input validation as GatedByteTrack, so the two hosts follow the same rules.
# These two methods only touch `self._frame_disp` / `self._frame_ovl` and do not depend on the host.
from .gated_bytetrack import GatedByteTrack                  # noqa: E402

GatedBotSort.set_dispersion = GatedByteTrack.set_dispersion
GatedBotSort.set_overlap = GatedByteTrack.set_overlap
