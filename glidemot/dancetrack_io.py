# -*- coding: utf-8 -*-
"""DanceTrack input/output, parallel to `mot17_io`.

DanceTrack has official train (40), val (25) and test (35) splits, with public
ground truth for train and val. The ablation weights were trained on train
only, so the whole val split (25,508 frames) is used without a half-val split.

The weights `yolox_x_dancetrack_ablation.pt` correspond to DanceTrack's
`ByteTrack/exps/example/dancetrack/yolox_x.py`, which sets
`train_ann="train.json"` and `val_ann="val.json"`: val is held out.

Format differences from MOT17 (handled in this module)
------------------------------------------------------
  1. Image file names have 8 digits (`00000001.jpg`); MOT17 has 6.
  2. Column 9 of the ground truth (visibility) is always 1 (DanceTrack does
     not annotate occlusion); the ground-truth filter does not use it.
  3. Track IDs start at 0 (MOT17: 1); IDs are only used as dictionary keys.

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

DANCETRACK_ROOT = DATA_ROOT / "DanceTrack"

# Same ground-truth filter as mot17_io: only column 7 (zero_marked) and column 8 (class).
# Both are always 1 in DanceTrack, so no row is removed; the filter is kept so both
# datasets read ground truth the same way.
GT_CLASS_PEDESTRIAN = 1

GTRecord = Tuple[int, np.ndarray, int, int]

# the 25 sequences of the official val split
VAL_SEQS = [
    "dancetrack0004", "dancetrack0005", "dancetrack0007", "dancetrack0010",
    "dancetrack0014", "dancetrack0018", "dancetrack0019", "dancetrack0025",
    "dancetrack0026", "dancetrack0030", "dancetrack0034", "dancetrack0035",
    "dancetrack0041", "dancetrack0043", "dancetrack0047", "dancetrack0058",
    "dancetrack0063", "dancetrack0065", "dancetrack0073", "dancetrack0077",
    "dancetrack0079", "dancetrack0081", "dancetrack0090", "dancetrack0094",
    "dancetrack0097",
]

IMG_DIGITS = 8              # DanceTrack uses 00000001.jpg


def seq_dir(seq: str) -> Path:
    """Sequence folder, e.g. dancetrack0004 -> <data>/DanceTrack/val/dancetrack0004."""
    for split in ("val", "train", "test"):
        d = DANCETRACK_ROOT / split / seq
        if d.is_dir():
            return d
    raise FileNotFoundError(
        f"sequence {seq} not found (looked in val/train/test of {DANCETRACK_ROOT})")


def image_path(seq: str, frame: int) -> Path:
    """Image path of frame `frame` (1-based). File names have 8 digits, unlike MOT17."""
    return seq_dir(seq) / "img1" / f"{frame:0{IMG_DIGITS}d}.jpg"


def read_seqinfo(seq: str) -> Dict[str, object]:
    """Read seqinfo.ini; the keys are those of `mot17_io.read_seqinfo`."""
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


def full_range(seq: str) -> tuple:
    """Inclusive frame range (1-based) of the whole sequence.

    Provided so that experiment scripts pass `half_val_range` for MOT17 and
    `full_range` for DanceTrack in the same way.

    DanceTrack needs no half-val split: val is the official held-out split, not
    seen by the detector weights.
    """
    return (1, read_seqinfo(seq)["length"])


def load_gt(seq: str, frame_range: Optional[tuple] = None
            ) -> Dict[int, Dict[int, np.ndarray]]:
    """Read gt/gt.txt; returns {frame_id: {gt_id: [x1, y1, x2, y2]}}.

    Filtered as in TrackEval: zero_marked (column 7) != 0 and class (column 8)
    == 1. Both columns are always 1 in DanceTrack, so all rows are kept.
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


def load_yolox_detections(seq: str, tag: str = "dancetrack",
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
            f"{path} not found. Check GLIDEMOT_DET_ROOT or run tools/export_detections_dancetrack.py. "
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
