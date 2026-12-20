# -*- coding: utf-8 -*-
# GlideMOT extends BoxMOT 16.0.8 batch prediction to measure predicted overlap.
# Source notice added 2026-12-13. See NOTICE and LICENSE (AGPL-3.0-only).
"""AMN control: the overlap-based adaptive measurement noise, transplanted into this framework.

Source
------
*Multi-Object Tracking with Predictive Information Fusion and Adaptive
Measurement Noise*, MDPI Applied Sciences 15(2):736 (2025).

AMN and signal ③ both use overlap, with three differences:

  (a) AMN's factor (1-c)/(1-o) can be below 1 (R shrinks when c is large and
      o small) and diverges as o -> 1; GlideMOT only uses factors >= 1.
  (b) AMN lowers the trust whenever it is crowded.
  (c) AMN reports HOTA/MOTA/IDF1; this work targets output stability.

This module implements AMN's original rule (ungated, may shrink R) so that its
jitter can be measured.

Why transplant instead of running the original code
---------------------------------------------------
As for `pakf_baseline`: the original uses other detections, frame ranges and
evaluation settings, so its numbers would not be comparable. The noise rule is
put on the same detections and the same ByteTrack settings instead.

Two deliberate differences
--------------------------
1. The base R0 is BoxMOT's (`_get_measurement_noise_std`), shared by the host,
   PAKF and GlideMOT, so the scale of R can be compared directly.
2. A numerical cap: the rule diverges as o -> 1, which would give
   `cho_factor` an ill-conditioned matrix. The factor is capped at `cap`
   (default 10.0) and every capped update is counted.

The overlap o
-------------
o follows AMN Eq. (3): the largest IoU between the track's predicted box and
all other predicted boxes, computed right after `multi_predict` (when all
predictions are current). It uses `strack_pool` (tracked + lost), as AMN does
not mention excluding lost tracks.

Implementation
--------------
* Independent of `gated_bytetrack.py`: no shared class variables, so the
  GlideMOT check "all gains 0 => identical to the host" is not affected.
* The Kalman filter is `pakf_baseline.PAKFKalmanFilterXYAH`, whose only change
  is that the third argument of `project()` is an R scale that may be < 1;
  AMN needs the same.
* With `enable=False` the output is bit-identical to the host ByteTrack
  (`control_rules_smoothers` checks this).
"""
from __future__ import annotations

import contextlib
import math
from typing import List, Optional

import numpy as np

from .boxmot_bridge import ensure_boxmot_importable

ensure_boxmot_importable()

import boxmot.trackers.bytetrack.bytetrack as _bt          # noqa: E402
from boxmot.trackers.bytetrack.bytetrack import (ByteTrack,  # noqa: E402
                                                 STrack)

from .crowding import max_prediction_overlap                # noqa: E402
from .pakf_baseline import PAKFKalmanFilterXYAH             # noqa: E402

_R_FLOOR = 1e-6          # with c = 1.0, (1-c) = 0 would make R zero and singular for cho_factor
_DEFAULT_CAP = 10.0      # the rule diverges as o -> 1, so it is capped; capped updates are counted


class AMNSTrack(STrack):
    """STrack that computes the AMN scale of R before the Kalman update.

    The class variables are set by `AMNByteTrack` while the module is patched;
    only one tracker runs at a time (the same assumption as in `pakf_baseline`).
    """

    shared_kalman = PAKFKalmanFilterXYAH()

    enable: bool = True
    cap: float = _DEFAULT_CAP

    r_scale_log: List[float] = []
    cap_hits: int = 0                   # number of updates cut by the cap
    floor_hits: int = 0                 # number of updates cut by the floor

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._amn_overlap: float = 0.0

    # ---------------------------------------------------------------- predict
    @staticmethod
    def multi_predict(stracks):
        """Run the parent step, then compute the largest IoU between predictions (AMN Eq. (3)).

        It must come after the prediction: AMN uses the crowding at the predicted
        positions of this frame, not at the previous observations.
        """
        if len(stracks) == 0:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])
        for i, st in enumerate(stracks):
            if st.state != _bt.TrackState.Tracked:
                multi_mean[i][7] = 0
        multi_mean, multi_covariance = AMNSTrack.shared_kalman.multi_predict(
            multi_mean, multi_covariance)
        for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
            stracks[i].mean = mean
            stracks[i].covariance = cov

        pred_boxes = np.asarray([st.xyxy for st in stracks], dtype=np.float64)
        overlaps = max_prediction_overlap(pred_boxes)
        for st, o in zip(stracks, overlaps):
            st._amn_overlap = float(o)

    # ---------------------------------------------------------------- rule
    def _r_scale(self, new_track: "STrack") -> float:
        """AMN Eq. (18): R = (1-c)/(1-o) · R0.

        o is the predicted crowding of this track (computed at prediction), c the
        confidence of the matched detection, as in the original.
        """
        if not AMNSTrack.enable:
            return 1.0
        c = float(np.clip(new_track.conf, 0.0, 1.0))
        o = float(np.clip(getattr(self, "_amn_overlap", 0.0), 0.0, 1.0))
        r = (1.0 - c) / max(1.0 - o, np.finfo(np.float64).tiny)
        if r > AMNSTrack.cap:
            AMNSTrack.cap_hits += 1
            r = AMNSTrack.cap
        if r < _R_FLOOR:
            AMNSTrack.floor_hits += 1
            r = _R_FLOOR
        return float(r)

    def _apply(self, new_track: "STrack") -> None:
        r_scale = self._r_scale(new_track)
        AMNSTrack.r_scale_log.append(float(r_scale))
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, new_track.xyah, r_scale)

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


@contextlib.contextmanager
def _patched_bytetrack(cls):
    """While patched, replace the module-level STrack by cls.

    AMN needs no association context (o comes from the predicted boxes, not from
    the cost matrix), so no iou_distance / linear_assignment hooks are needed.
    """
    old = _bt.STrack
    _bt.STrack = cls
    try:
        yield
    finally:
        _bt.STrack = old


class AMNByteTrack(ByteTrack):
    """ByteTrack with the AMN noise rule.

    With `enable=False` the output is bit-identical to the host ByteTrack
    (`control_rules_smoothers` checks this).
    """

    def __init__(self, *args, enable: bool = True,
                 cap: float = _DEFAULT_CAP, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self, "per_class", False):
            raise ValueError("single person class: per_class must be False")
        if not math.isfinite(cap) or cap <= 0.0:
            raise ValueError(f"cap must be finite and positive, got {cap!r}")
        self.enable = bool(enable)
        self.cap = float(cap)
        self.kalman_filter = PAKFKalmanFilterXYAH()
        AMNSTrack.r_scale_log = []        # statistics per sequence
        AMNSTrack.cap_hits = 0
        AMNSTrack.floor_hits = 0

    def update(self, dets, img, embs: Optional[np.ndarray] = None):
        AMNSTrack.enable = self.enable
        AMNSTrack.cap = self.cap
        with _patched_bytetrack(AMNSTrack):
            return super().update(dets, img, embs)
