# -*- coding: utf-8 -*-
# Based on BoxMOT 16.0.8 by Mikel Broström and contributors (AGPL-3.0).
# The upstream OC-SORT module credits the SORT implementation by Alex Bewley.
# GlideMOT scales R per observation and adds a posterior output option.
# Attribution updated 2026-12-13. See NOTICE and LICENSE.
"""GlideMOT on the BoxMOT OC-SORT host.

The three hosts differ in how R is built:

    ByteTrack   (x, y, a, h)   std of R depends on h
    BoT-SORT    (x, y, w, h)   std of R depends on w and h
    OC-SORT     (x, y, s, r)   R0 = diag(1, 1, 10, 10), independent of box size

ByteTrack and BoT-SORT share the base class `BaseKalmanFilter`. OC-SORT uses a
filterpy-style filter: no `STrack`, no `TrackState`, no
`_get_measurement_noise_std`; `KalmanBoxTracker` is a plain object and the
host starts from identity and multiplies the area and aspect-ratio variances
by 10 (`self.kf.R[2:, 2:] *= 10`). GlideMOT scales this fixed R0 per update.

Where R is changed
------------------
`KalmanFilterXYSR.update(self, z, R=None, H=None)` (`xysr_kf.py:211`) already
accepts a custom R and does not write it back to `self.R`, so nothing
accumulates over frames. `update()` below passes `R = self.kf.R · r_scale`.

Same signal code as the other hosts
-----------------------------------
`GatedKalmanBoxTracker` provides the attributes the signal code expects
(`mean` / `xyxy` / `kalman_filter`) and binds the signal methods of
`gated_bytetrack.GatedSTrack` as function objects, so all three hosts run the
same code.

Scale of signal ①
-----------------
s = d / (0.05 · h_pred). On ByteTrack and BoT-SORT, 0.05·h is exactly the std
of R0. The R0 of OC-SORT carries no size information (std 1 px in x and y),
so using it as the denominator would give λ a different meaning. The scale of
signal ① is therefore fixed to 5% of the predicted box height on every host,
so the same λ means the same thing on all three.

h_pred follows from the state (x, y, s, r), with s the area and r the aspect
ratio: h = sqrt(s / r).

Signals ② and ③ need no calibration: their inputs (confidence, IoU, overlap)
have no unit.

Not available on this host
--------------------------
The competition term needs the association cost matrix and the prediction
crowding term needs a snapshot of the predicted boxes; the OC-SORT association
(with OCM/OCR) is structured differently. Both are off in the paper's setting
(`compete_gain=0`, `pred_crowd_gain=0`), and both methods return 1.0 here.

Output box
----------
OC-SORT outputs the last observation (the raw detection) rather than the
Kalman posterior. With `output_mode='kf'` the output is the Kalman posterior
instead (see `GatedOcSort._maybe_kf_output`); the paper's OC-SORT results use
that output for both the host and host + GlideMOT.
"""
from __future__ import annotations

import contextlib
import math
from typing import Optional

import numpy as np

from .boxmot_bridge import ensure_boxmot_importable

ensure_boxmot_importable()

import boxmot.trackers.ocsort.ocsort as _oc                  # noqa: E402
from boxmot.trackers.ocsort.ocsort import (KalmanBoxTracker,  # noqa: E402
                                           OcSort,
                                           convert_x_to_bbox)
from boxmot.utils.ops import xyxy2xysr                       # noqa: E402

from .gated_bytetrack import GatedByteTrack, GatedSTrack     # noqa: E402

# same forwarding rule as gated_botsort: one copy of the parameters and frame context
_PROXIED = frozenset(
    name for name, value in vars(GatedSTrack).items()
    if not name.startswith("__")
    and not callable(value)
    and not isinstance(value, (staticmethod, classmethod, property))
)

# scale of signal ①: 5% of the predicted box height, independent of the host's R0 (see the module docstring)
_DISP_SCALE_WEIGHT = 1.0 / 20.0


class _DetView:
    """Wrap OC-SORT's `(bbox, det_ind)` in the detection interface the signal code expects.

    The signal methods only use `conf`, `xyxy` and `det_ind` of `new_track`.
    OC-SORT passes plain ndarrays to `update()`, so this adds a view without
    changing any value.
    """

    __slots__ = ("xyxy", "conf", "det_ind")

    def __init__(self, bbox: np.ndarray, det_ind: int):
        self.xyxy = np.asarray(bbox[:4], dtype=np.float64)
        self.conf = float(bbox[4]) if len(bbox) > 4 else 1.0
        self.det_ind = int(det_ind)


class _KFShim:
    """Provide `_std_weight_position`, the only Kalman attribute `_disp_scale` uses.

    The OC-SORT filter has no such field (its R is a fixed eye). The value 1/20,
    as in ByteTrack and BoT-SORT, keeps the scale of signal ① the same on all
    three hosts.
    """

    _std_weight_position = _DISP_SCALE_WEIGHT


_KF_SHIM = _KFShim()


class GatedKalmanBoxTracker(KalmanBoxTracker):
    """OC-SORT track with the same signal computation as the other two hosts."""

    # ---- signal computation: the ByteTrack host's methods, bound as they are ----
    _conf_smoothed = GatedSTrack._conf_smoothed
    _competition = GatedSTrack._competition          # not available on this host; off in the paper's setting
    _disp_gate = GatedSTrack._disp_gate
    _disp_scale = GatedSTrack._disp_scale
    _ovl_scale = GatedSTrack._ovl_scale
    _pred_crowd_scale = GatedSTrack._pred_crowd_scale  # same
    _r_scale = GatedSTrack._r_scale
    _record = GatedSTrack._record

    def __getattr__(self, name):
        """Read parameters and frame context from `GatedSTrack`, so there is one configuration."""
        if name in _PROXIED:
            return getattr(GatedSTrack, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}")

    # ---- adapters: give the signal code the attributes it expects ----
    @property
    def kalman_filter(self):
        """`_disp_scale` only reads `_std_weight_position` from here."""
        return _KF_SHIM

    @property
    def mean(self) -> Optional[np.ndarray]:
        """A (x, y, a, h)-like state: the signal code only reads `mean[3]` (height) and checks for None.

        The OC-SORT state is (x, y, s, r) with s the area and r the aspect ratio,
        so h = sqrt(s / r). A non-positive area or ratio (possible after Kalman
        extrapolation) gives None, and `_disp_scale` then returns 1.
        """
        x = self.kf.x
        s, r = float(x[2]), float(x[3])
        if not (math.isfinite(s) and math.isfinite(r)) or s <= 0.0 or r <= 0.0:
            return None
        h = math.sqrt(s / r)
        return np.array([float(x[0]), float(x[1]), r, h], dtype=np.float64)

    @property
    def xyxy(self) -> np.ndarray:
        """The current predicted box (after predict, before update), for the IoU of signal ②."""
        return np.asarray(convert_x_to_bbox(self.kf.x)[0][:4], dtype=np.float64)

    # ---- update: same steps as the parent, plus the R argument of kf.update ----
    def update(self, bbox, cls, det_ind):
        self.det_ind = det_ind
        if bbox is None:
            self.kf.update(bbox)
            return

        self.conf = bbox[-1]
        self.cls = cls
        if self.last_observation.sum() >= 0:      # there were earlier observations
            previous_box = None
            for i in range(self.delta_t):
                dt = self.delta_t - i
                if self.age - dt in self.observations:
                    previous_box = self.observations[self.age - dt]
                    break
            if previous_box is None:
                previous_box = self.last_observation
            self.velocity = _oc.speed_direction(previous_box, bbox)

        # compute r_scale before last_observation and kf.update are written:
        # signal ② uses the IoU of the predicted box and the detection, and after the update self.xyxy is the posterior
        r_scale = self._r_scale(_DetView(bbox, det_ind))
        self._record(r_scale)

        self.last_observation = bbox
        self.observations[self.age] = bbox
        self.history_observations.append(bbox)

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        # xysr_kf.update() does `if R is None: R = self.R`; the R passed here is only used locally
        # and not written back to self.R, so the scale does not accumulate over frames.
        self.kf.update(xyxy2xysr(bbox), R=self.kf.R * float(r_scale))


@contextlib.contextmanager
def _patched_ocsort(cls):
    """While patched, replace the module-level `KalmanBoxTracker` of OC-SORT by cls.

    No hooks on the matching functions are needed: the competition term is not
    available on this host (see the module docstring).
    """
    old = _oc.KalmanBoxTracker
    _oc.KalmanBoxTracker = cls
    try:
        yield
    finally:
        _oc.KalmanBoxTracker = old


class GatedOcSort(OcSort):
    """OC-SORT with the GlideMOT measurement-noise rule.

    With all gains at 0 and the default observation output, the result is
    byte-identical to the host OC-SORT (`main_ocsort` checks this).

    The parameters have the same names and meaning as in `GatedByteTrack` /
    `GatedBotSort`.
    """

    def __init__(self, *args, r_gain: float = 0.0, r_flat: float = 0.0,
                 conf_ema: float = 0.0, compete_gain: float = 0.0,
                 compete_gated: bool = True, disp_gain: float = 0.0,
                 disp_s_max: float = 4.0, ovl_gain: float = 0.0,
                 disp_gate_lo: float = 0.0, disp_gate_hi: float = 0.0,
                 r_total_max: float = 0.0,
                 output_mode: str = "observation", **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self, "per_class", False):
            raise ValueError(
                "per_class=True splits dets by class, so det_ind is no longer the input row "
                "and the signal arrays would not line up. Use per_class=False (single person class).")
        if compete_gain > 0.0:
            raise ValueError(
                "the competition term needs the association cost matrix; OC-SORT associates with OCM/OCR, "
                "and the term is not implemented for this host")
        if output_mode not in ("observation", "kf"):
            raise ValueError("output_mode must be 'observation' or 'kf'")
        self.output_mode = str(output_mode)

        self.r_gain = float(r_gain)
        self.r_flat = float(r_flat)
        self.conf_ema = float(conf_ema)
        self.compete_gain = 0.0
        self.compete_gated = bool(compete_gated)
        self.disp_gain = float(disp_gain)
        self.disp_s_max = float(disp_s_max)
        self.ovl_gain = float(ovl_gain)
        self.disp_gate_lo = float(disp_gate_lo)
        self.disp_gate_hi = float(disp_gate_hi)
        self.r_total_max = float(r_total_max)
        for name, value in (("r_gain", self.r_gain), ("r_flat", self.r_flat),
                            ("conf_ema", self.conf_ema),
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
        # The ID counter of the subclass must be reset separately.
        # `ocsort.py:115-116` does `KalmanBoxTracker.count += 1` on the module-level
        # name: while patched it resolves to GatedKalmanBoxTracker, so it reads the parent's value
        # and writes a subclass variable that shadows it. `KalmanBoxTracker.count = 0` in
        # `OcSort.__init__` (:246) runs outside the patch and resets the parent's counter.
        # Without this reset the subclass counter would keep counting across sequences
        # (the metrics would not change, only the ID numbers).
        GatedKalmanBoxTracker.count = 0
        GatedSTrack.r_scale_log = []       # statistics per sequence
        GatedSTrack.compete_log = []
        GatedSTrack.disp_log = []
        GatedSTrack.ovl_log = []

    # set_dispersion / set_overlap are bound from GatedByteTrack at the end of the file

    def update(self, dets, img, embs: Optional[np.ndarray] = None):
        """Advance OC-SORT by one frame, including frames without detections.

        Args:
            dets: Floating (N, 6) NumPy array of main detections in pixel
                [x1, y1, x2, y2, confidence, class_id] order. Pass an empty
                (0, 6) array for a frame with no detections.
            img: H x W x 3 NumPy frame. A zero image of the same size works.
            embs: Optional BoxMOT embeddings, unused by OC-SORT. Pass None.

        Returns:
            NumPy rows [x1, y1, x2, y2, track_id, confidence, class_id, det_ind].
            det_ind indexes the input rows from zero. Check len(out) before
            indexing columns. Empty output can be 1-D.

        Defaults are zero gains and output_mode="observation" (last detection).
        experiments/main_ocsort.py uses output_mode="kf" (Kalman posterior)
        for both the host and GlideMOT, with PAPER_GAINS on GlideMOT only.
        Before each update, call set_dispersion with owned-cluster centre
        dispersion from the loose pool (pixels) and set_overlap with main-box
        IoI in [0, 1]. Both vectors follow the N main rows, including length
        zero. Pass None to clear an unused signal. Values persist even when
        N stays the same. glidemot.integration.update_frame refreshes both
        signals for the full method.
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
        GatedSTrack.compete_gain = 0.0      # not available on this host
        GatedSTrack.compete_gated = self.compete_gated
        GatedSTrack.disp_gain = self.disp_gain
        GatedSTrack.disp_s_max = self.disp_s_max
        GatedSTrack.ovl_gain = self.ovl_gain
        GatedSTrack.disp_gate_lo = self.disp_gate_lo
        GatedSTrack.disp_gate_hi = self.disp_gate_hi
        GatedSTrack.r_total_max = self.r_total_max
        GatedSTrack.pred_crowd_gain = 0.0   # not available on this host
        GatedSTrack._frame_disp = self._frame_disp
        GatedSTrack._frame_ovl = self._frame_ovl
        GatedSTrack._ctx_clear()            # competition term off: just clear the context
        with _patched_ocsort(GatedKalmanBoxTracker):
            out = super().update(dets, img, embs)
        return self._maybe_kf_output(out)

    def _maybe_kf_output(self, out):
        """With `output_mode='kf'`, replace the output box by the Kalman posterior.

        OC-SORT outputs `trk.last_observation`, the raw detection, not the Kalman
        posterior (`ocsort.py:425`). The original code comments at that line:

            "this is optional to use the recent observation or the kalman
             filter prediction, we didn't notice significant difference here"

        For HOTA/MOTA there is indeed little difference, but for jitter the output
        then equals the per-frame detection, and the smoothing of the filter never
        reaches the output. A change of R would only affect association through the
        predicted boxes.

        This method replaces the output by `convert_x_to_bbox(kf.x)` and changes
        nothing else: association, track management and life cycle stay as they are.
        The host (`base_kfout`) and host + GlideMOT (`tri1_kfout`) use the same
        setting, so the gains are the only difference.
        """
        if self.output_mode != "kf" or out is None or len(out) == 0:
            return out
        # the id column of an output row is `trk.id + 1` (ocsort.py:434); look the track up from it
        by_id = {t.id + 1: t for t in self.active_tracks}
        for row in out:
            trk = by_id.get(int(row[4]))
            if trk is None:
                continue
            box = convert_x_to_bbox(trk.kf.x)[0]
            if np.all(np.isfinite(box[:4])):
                row[:4] = box[:4]
        return out


# Same input validation as the other two hosts, so all three follow the same rules.
GatedOcSort.set_dispersion = GatedByteTrack.set_dispersion
GatedOcSort.set_overlap = GatedByteTrack.set_overlap
