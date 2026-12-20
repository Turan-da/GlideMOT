# -*- coding: utf-8 -*-
"""MOT17 input/output: detections, ground truth, seqinfo and MOTChallenge result files.

All methods read the same cached detections, so the detection step is the
same for every tracker and control. The experiments use YOLOX-X detections
exported once by `tools/export_detections_mot17.py`
(`load_yolox_detections`); the public MOT17 detections can also be read
(`load_public_detections`).
"""
from __future__ import annotations

import configparser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .paths import DATA_ROOT, DET_ROOT

MOT17_ROOT = DATA_ROOT / "MOT17"

# Ground-truth filter of TrackEval (mot_challenge_2d_box.py:388):
# only column 7 (zero_marked) and column 8 (class), not column 9 (visibility),
# so fully occluded targets (visibility = 0) are evaluated too.
GT_CLASS_PEDESTRIAN = 1

# (gt_id, xyxy_box, zero_marked, class_id).  The extra fields are needed to
# reproduce TrackEval's MOT preprocessing; ``load_gt`` intentionally exposes
# only valid pedestrian boxes for the custom stability metrics.
GTRecord = Tuple[int, np.ndarray, int, int]


def seq_dir(seq: str) -> Path:
    """Sequence folder, e.g. MOT17-02-FRCNN -> <data>/MOT17/train/MOT17-02-FRCNN."""
    for split in ("train", "test"):
        d = MOT17_ROOT / split / seq
        if d.is_dir():
            return d
    raise FileNotFoundError(f"sequence {seq} not found (looked in train/test of {MOT17_ROOT})")


def read_seqinfo(seq: str) -> Dict[str, object]:
    """Read seqinfo.ini; returns name/imWidth/imHeight/seqLength/frameRate."""
    cfg = configparser.ConfigParser()
    cfg.read(seq_dir(seq) / "seqinfo.ini", encoding="utf-8")
    s = cfg["Sequence"]
    return {
        "name": s.get("name", seq),
        "width": int(s["imWidth"]),
        "height": int(s["imHeight"]),
        "length": int(s["seqLength"]),
        "fps": int(s["frameRate"]),
    }


def load_public_detections(seq: str, min_conf: Optional[float] = None,
                           conf_transform: str = "auto") -> Dict[int, np.ndarray]:
    """Read det/det.txt; returns {frame_id: Nx6 [x1, y1, x2, y2, conf, cls]}.

    MOT17 det.txt columns: frame, id(-1), x, y, w, h, conf, (x, y, z)

    Confidence handling (`conf_transform`), no rescaling by default:
      "auto"/"raw": used as is. FRCNN is in [0.05, 1] and SDP in [0.40, 1],
          already probabilities; rescaling would change ByteTrack's track_thresh
          split.
      DPM is in [-0.5, 3.14], not a probability; with "auto" this raises an
          error, so a mapping has to be chosen explicitly.

    cls is always 0 (person); BoxMOT's per_class is off, so it is a placeholder.
    """
    raw = np.loadtxt(seq_dir(seq) / "det" / "det.txt", delimiter=",", ndmin=2)
    if raw.size == 0:
        return {}
    conf = raw[:, 6].astype(float)

    if conf_transform in ("auto", "raw"):
        lo, hi = float(conf.min()), float(conf.max())
        if conf_transform == "auto" and not (-1e-6 <= lo and hi <= 1.0 + 1e-6):
            raise ValueError(
                f"{seq}: detection confidences [{lo:.3f}, {hi:.3f}] are not in [0, 1] (DPM-like). "
                f"Pass conf_transform with an explicit mapping; "
                f"a per-sequence min-max scaling would change the baseline and make sequences incomparable.")
        conf_out = conf
    else:
        raise ValueError(f"unknown conf_transform: {conf_transform}")

    out: Dict[int, np.ndarray] = {}
    for row, c in zip(raw, conf_out):
        if min_conf is not None and c < min_conf:
            continue
        f = int(row[0])
        x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
        out.setdefault(f, []).append([x, y, x + w, y + h, float(c), 0.0])
    return {f: np.asarray(v, dtype=np.float64) for f, v in out.items()}


def load_gt(seq: str, frame_range: Optional[tuple] = None
            ) -> Dict[int, Dict[int, np.ndarray]]:
    """Read gt/gt.txt; returns {frame_id: {gt_id: [x1, y1, x2, y2]}}.

    Filtered as in TrackEval: zero_marked (column 7) != 0 and class (column 8)
    == 1. Visibility is deliberately not used: occluded targets are scored too.

    frame_range: (first, last), inclusive. With the YOLOX ablation weights pass
    `half_val_range(seq)`, otherwise the evaluation includes the detector's
    training frames.
    """
    path = seq_dir(seq) / "gt" / "gt.txt"
    if not path.is_file():
        raise FileNotFoundError(f"{seq} has no ground truth (the test split has none): {path}")
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    out: Dict[int, Dict[int, np.ndarray]] = {}
    for row in raw:
        if int(row[6]) == 0 or int(row[7]) != GT_CLASS_PEDESTRIAN:
            continue
        f, gid = int(row[0]), int(row[1])
        if frame_range is not None and not (frame_range[0] <= f <= frame_range[1]):
            continue
        x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
        if w <= 0 or h <= 0:
            continue
        out.setdefault(f, {})[gid] = np.array([x, y, x + w, y + h])
    return out


def load_gt_records(seq: str, frame_range: Optional[tuple] = None
                    ) -> Dict[int, List[GTRecord]]:
    """Read all MOT17 GT rows needed by TrackEval preprocessing.

    Unlike :func:`load_gt`, this keeps non-pedestrian classes and
    ``zero_marked`` rows.  TrackEval uses those rows to remove predictions
    overlapping distractor objects *before* it drops GT rows from scoring.
    The returned boxes are ``xyxy`` and the frame range is inclusive.
    """
    path = seq_dir(seq) / "gt" / "gt.txt"
    if not path.is_file():
        raise FileNotFoundError(f"{seq} has no ground truth (the test split has none): {path}")
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    out: Dict[int, List[GTRecord]] = {}
    for row in raw:
        frame = int(row[0])
        if frame_range is not None and not (frame_range[0] <= frame <= frame_range[1]):
            continue
        gid = int(row[1])
        x, y, w, h = (float(row[i]) for i in (2, 3, 4, 5))
        box = np.array([x, y, x + w, y + h], dtype=np.float64)
        out.setdefault(frame, []).append(
            (gid, box, int(row[6]), int(row[7]))
        )
    return out


def write_mot_results(path: Path, rows: List[List[float]]) -> None:
    """Write a MOTChallenge result file: frame,id,x,y,w,h,conf,-1,-1,-1 (xywh).

    Rows are sorted by (frame, id); TrackEval does not need it, but it makes
    files easy to compare.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (int(r[0]), int(r[1])))
    with open(path, "w", encoding="utf-8") as f:
        for fr, tid, x1, y1, x2, y2, conf in rows:
            f.write(f"{int(fr)},{int(tid)},{x1:.2f},{y1:.2f},"
                    f"{x2 - x1:.2f},{y2 - y1:.2f},{conf:.4f},-1,-1,-1\n")


def read_mot_results(path: Path) -> Dict[int, Dict[int, np.ndarray]]:
    """Read a MOTChallenge result file; returns {frame_id: {track_id: [x1, y1, x2, y2]}}."""
    out: Dict[int, Dict[int, np.ndarray]] = {}
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    if raw.size == 0:
        return out
    for row in raw:
        f, tid = int(row[0]), int(row[1])
        x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
        out.setdefault(f, {})[tid] = np.array([x, y, x + w, y + h])
    return out


FRCNN_TRAIN_SEQS = [
    "MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN", "MOT17-09-FRCNN",
    "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN",
]


def half_val_range(seq: str) -> tuple:
    """Inclusive frame range (1-based) of the `val_half` protocol: the second half of each sequence.

    As in ByteTrack's `tools/convert_mot17_to_coco.py:49-50` (0-based indices):

        train_half : [0, N//2]
        val_half   : [N//2 + 1, N-1]

    In 1-based frame numbers, train_half = [1, N//2+1] and val_half = [N//2+2, N].
    MOT17-09 (N = 525) -> train 1..263 (263 frames), val 264..525 (262 frames).

    The YOLOX-X weights (yolox_x_MOT17_ablation) were trained on the first half of
    MOT17 train, so evaluation must use the second half. ByteTrack, OC-SORT and
    BoostTrack use the same half-val split for their ablations.
    """
    n = read_seqinfo(seq)["length"]
    return (n // 2 + 2, n)


def load_yolox_detections(seq: str, tag: str = "mot17",
                          variant: str = "main",
                          frame_range: Optional[tuple] = None
                          ) -> Dict[int, np.ndarray]:
    """Read the YOLOX detections exported by tools/export_detections_mot17.py;
    returns {frame_id: Nx6 [x1, y1, x2, y2, conf, cls]}.

    variant: "main" (ByteTrack's setting, conf 0.1 / NMS 0.7) or "loose"
    (0.01 / 0.95).
    frame_range: (first, last), inclusive; `half_val_range(seq)` gives the
    half-val frames.

    Same columns as `load_public_detections`, so the tracker code is the same.
    """
    path = DET_ROOT / tag / f"{seq}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Check GLIDEMOT_DET_ROOT or run tools/export_detections_mot17.py. "
            "See docs/REPRODUCING.md#detections.")
    z = np.load(path)
    frames, boxes = z[f"{variant}_frames"], z[f"{variant}_boxes"]
    if frame_range is not None:
        lo, hi = frame_range
        m = (frames >= lo) & (frames <= hi)
        frames, boxes = frames[m], boxes[m]
    out: Dict[int, np.ndarray] = {}
    for f in np.unique(frames):
        b = boxes[frames == f]
        cls = np.zeros((len(b), 1), dtype=np.float64)   # single person class, placeholder
        out[int(f)] = np.concatenate([b.astype(np.float64), cls], axis=1)
    return out
