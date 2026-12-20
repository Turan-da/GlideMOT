# -*- coding: utf-8 -*-
"""MOT20 input/output, parallel to `mot17_io`.

MOT20 is a second pedestrian dataset with near-constant-velocity motion, a
public ground truth for its train split, and public YOLOX-X ablation weights
(`yolox_x_MOT20_ablation.pt`, trained by SparseTrack on CrowdHuman + the first
half of MOT20 train, see the SparseTrack README "Model zoo"). The half-val
protocol is therefore exactly the same as for MOT17.

MOT20 is very crowded: the train split has 8,931 frames and 1,134,614 boxes,
on average 127 people per frame and up to 195 in MOT20-05 (Table I of the
MOT20 paper).

Format differences from MOT17 (handled in this module)
------------------------------------------------------
  1. Sequence names have no detector suffix (MOT17 has -DPM/-FRCNN/-SDP
     copies of each scene); names are e.g. `MOT20-01`.
  2. The resolution differs per sequence (MOT20-01/02 1920x1080, MOT20-03
     1173x880, MOT20-05 1654x1080); read it from seqinfo.ini.

Image file names have 6 digits (`000001.jpg`), and the ground-truth columns
and filter are the same as for MOT17.

The functions have the same names and signatures as in `mot17_io`, so the
experiment scripts only change the import.
"""
from __future__ import annotations

import configparser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# result files use the MOTChallenge format as for MOT17, so the MOT17 functions are reused
from .mot17_io import read_mot_results, write_mot_results  # noqa: F401

from .paths import DATA_ROOT, DET_ROOT

MOT20_ROOT = DATA_ROOT / "MOT20"

# Ground-truth filter of TrackEval (mot_challenge_2d_box.py:388):
# only column 7 (zero_marked) and column 8 (class), not column 9 (visibility),
# exactly as in mot17_io.
GT_CLASS_PEDESTRIAN = 1

GTRecord = Tuple[int, np.ndarray, int, int]

# The 4 sequences of the official train split. There is no MOT20-04 in it:
# the official numbering skips (01/02/03/05 train, 04/06/07/08 test).
TRAIN_SEQS = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]

IMG_DIGITS = 6              # same as MOT17: 000001.jpg


def seq_dir(seq: str) -> Path:
    """Sequence folder, e.g. MOT20-01 -> <data>/MOT20/train/MOT20-01."""
    for split in ("train", "test"):
        d = MOT20_ROOT / split / seq
        if d.is_dir():
            return d
    raise FileNotFoundError(f"sequence {seq} not found (looked in train/test of {MOT20_ROOT})")


def image_path(seq: str, frame: int) -> Path:
    """Image path of frame `frame` (1-based)."""
    return seq_dir(seq) / "img1" / f"{frame:0{IMG_DIGITS}d}.jpg"


def read_seqinfo(seq: str) -> Dict[str, object]:
    """Read seqinfo.ini; the keys are those of `mot17_io.read_seqinfo`.

    The resolution differs per sequence (see the module docstring).
    """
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


def half_val_range(seq: str) -> tuple:
    """Inclusive frame range (1-based) of the `val_half` protocol: the second half of each sequence.

    The same definition as `mot17_io.half_val_range` (ByteTrack's
    `tools/convert_mot17_to_coco.py:49-50`, 0-based):

        train_half : [0, N//2]
        val_half   : [N//2 + 1, N-1]

    In 1-based frame numbers, val_half = [N//2+2, N].

    `yolox_x_MOT20_ablation.pt` was trained on the first half of MOT20 train
    (CrowdHuman + MOT20 train first half, released by SparseTrack), so evaluation
    must use the second half, as for MOT17.
    """
    n = read_seqinfo(seq)["length"]
    return (n // 2 + 2, n)


def load_public_detections(seq: str, min_conf: Optional[float] = None
                           ) -> Dict[int, np.ndarray]:
    """Read det/det.txt (the official public detections); returns {frame: Nx6}.

    Not used by the experiments (the public detections are already NMS-filtered,
    so there are no near-duplicates for signal ①); kept for the same interface as
    `mot17_io`. The experiments use `load_yolox_detections`.
    """
    raw = np.loadtxt(seq_dir(seq) / "det" / "det.txt", delimiter=",", ndmin=2)
    if raw.size == 0:
        return {}
    out: Dict[int, List[List[float]]] = {}
    for row in raw:
        c = float(row[6])
        if min_conf is not None and c < min_conf:
            continue
        f = int(row[0])
        x, y, w, h = (float(row[i]) for i in (2, 3, 4, 5))
        out.setdefault(f, []).append([x, y, x + w, y + h, c, 0.0])
    return {f: np.asarray(v, dtype=np.float64) for f, v in out.items()}


def load_gt(seq: str, frame_range: Optional[tuple] = None
            ) -> Dict[int, Dict[int, np.ndarray]]:
    """Read gt/gt.txt; returns {frame_id: {gt_id: [x1, y1, x2, y2]}}.

    Filtered as in TrackEval: zero_marked (column 7) != 0 and class (column 8)
    == 1. Visibility is not used, as in `mot17_io.load_gt`.

    frame_range: (first, last), inclusive. With the ablation weights pass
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
    """Read all ground-truth rows (including zero_marked and non-person classes), for TrackEval-style preprocessing.

    Unlike `load_gt` this does not filter, because TrackEval first uses these rows
    to remove predictions on distractors and only then drops them from scoring.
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
        out.setdefault(frame, []).append((gid, box, int(row[6]), int(row[7])))
    return out


def load_yolox_detections(seq: str, tag: str = "mot20",
                          variant: str = "main",
                          frame_range: Optional[tuple] = None
                          ) -> Dict[int, np.ndarray]:
    """Read the exported YOLOX detections; returns {frame_id: Nx6 [x1, y1, x2, y2, conf, cls]}.

    Same columns as `mot17_io.load_yolox_detections`.
    """
    path = (DET_ROOT / tag /
            f"{seq}.npz")
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Check GLIDEMOT_DET_ROOT or run tools/export_detections_mot20.py. "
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
