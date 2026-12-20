# -*- coding: utf-8 -*-
"""Overlap signals from the main detection pool: signal ③ and the overlap-based controls.

Two signals that need only the main pool (no extra detection run):

  max_iou   largest IoU with another detection    (crowding)
  max_ioi   largest IoI with another detection    (enclosure / truncation)
            IoI = intersection / the box's own area; it is asymmetric, so a
            box can have a small IoU but an IoI close to 1.

GlideMOT uses max_ioi as signal ③ (o). Both signals plug into the same
multiplicative form R = R0·(1 + gain·signal), with the same Kalman filter,
detections and tracker settings, so comparisons differ only in the signal.

The controls in the paper that come from AMN and MapTrack use these simple
box-overlap signals; they are not complete re-implementations of those
methods (AMN works on predicted boxes, MapTrack's IoI uses a probability
map).
"""
from __future__ import annotations

import numpy as np


def _inter_matrix(b: np.ndarray) -> np.ndarray:
    """NxN pairwise intersection areas."""
    x1 = np.maximum(b[:, None, 0], b[None, :, 0])
    y1 = np.maximum(b[:, None, 1], b[None, :, 1])
    x2 = np.minimum(b[:, None, 2], b[None, :, 2])
    y2 = np.minimum(b[:, None, 3], b[None, :, 3])
    return np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)


def max_iou_with_others(boxes: np.ndarray) -> np.ndarray:
    """Largest IoU of each box with the other detections.

    boxes: Nx4 or Nx5+ (only the first four columns, xyxy, are used). Returns
    an array of length N in [0, 1]; a frame with a single box gives 0.
    """
    if len(boxes) < 2:
        return np.zeros(len(boxes))
    b = boxes[:, :4].astype(np.float64)
    inter = _inter_matrix(b)
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area[:, None] + area[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    np.fill_diagonal(iou, 0.0)              # exclude the box itself
    return iou.max(axis=1)


def max_ioi_with_others(boxes: np.ndarray) -> np.ndarray:
    """Largest IoI of each box with the other detections; IoI = intersection / own area.

    Unlike IoU it is asymmetric: a small box fully inside a large one has IoI = 1
    while its IoU can be small. Returns values in [0, 1].
    """
    if len(boxes) < 2:
        return np.zeros(len(boxes))
    b = boxes[:, :4].astype(np.float64)
    inter = _inter_matrix(b)
    area = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    ioi = inter / np.maximum(area[:, None], 1e-12)   # divided by the box's own area
    np.fill_diagonal(ioi, 0.0)
    return np.clip(ioi.max(axis=1), 0.0, 1.0)


PROXIES = {"iou": max_iou_with_others, "ioi": max_ioi_with_others}


def frame_proxy(boxes: np.ndarray, kind: str) -> np.ndarray:
    """Return one overlap value per main detection, in input order.

    Only the first four columns (xyxy) are used. Pass kind="ioi" for the paper's
    maximum intersection over each box's own area, or "iou" for the IoU control.
    A single detection gives zero. An empty frame gives an empty vector.
    """
    if kind not in PROXIES:
        raise KeyError(f"unknown proxy '{kind}'; available: {sorted(PROXIES)}")
    return PROXIES[kind](boxes)
