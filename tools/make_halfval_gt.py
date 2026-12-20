# -*- coding: utf-8 -*-
"""Build the GT folders for half-val evaluation (directly usable by TrackEval).

Why
---
The training set of the detector weights `yolox_x_MOT17_ablation.pt` contains the
first half of MOT17 train, so evaluation can only use the second half (the common
protocol of the ByteTrack / OC-SORT / BoostTrack ablation studies). TrackEval's
MotChallenge2DBox, however, reads GT by folder and has no option to evaluate only
a range of frames.

Method
------
The original `gt.txt` is filtered by frame number to the second half and written to a
separate folder; `seqinfo.ini` is copied unchanged.

  * Only the frame number is filtered; not a single other byte is changed. Rows
    with zero_marked=0 and distractor rows (column 8 not 1) are kept. TrackEval
    does its own filtering and DO_PREPROC (removing distractor hits); deleting
    them would change what the evaluation means.
  * `seqLength` keeps its original value (e.g. 600). Our frame numbers are
    302..600, within range; frames 1..301 are empty on both sides, give no
    TP/FP/FN and affect no metric.
  * The original dataset folder (datasets/MOT17) is read only and never modified.

Usage
-----
  python tools/make_halfval_gt.py
  python tools/make_halfval_gt.py --dataset mot20
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import GT_ROOT  # noqa: E402

from glidemot import mot17_io as m17          # noqa: E402
from glidemot import mot20_io as m20          # noqa: E402

# (sequence list, half_val_range, seq_dir, output folder name)
# MOT20 gets its own output folder: the sequences of the two datasets are not mixed in one GT folder,
# so that a slip in the eval seqmap cannot pull MOT17 sequences into the evaluation.
DATASETS = {
    "mot17": (m17.FRCNN_TRAIN_SEQS, m17.half_val_range, m17.seq_dir,
              "gt_halfval"),
    "mot20": (m20.TRAIN_SEQS, m20.half_val_range, m20.seq_dir,
              "gt_halfval_mot20"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="mot17",
                    choices=tuple(DATASETS), help="dataset to build half-val GT for")
    args = ap.parse_args()

    seqs, range_fn, dir_fn, out_name = DATASETS[args.dataset]
    out_root = GT_ROOT / out_name
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"building {args.dataset} half-val GT -> {out_root}")
    for seq in seqs:
        src = dir_fn(seq)
        lo, hi = range_fn(seq)
        dst = out_root / seq
        (dst / "gt").mkdir(parents=True, exist_ok=True)

        kept, total = [], 0
        with open(src / "gt" / "gt.txt", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                total += 1
                if lo <= int(line.split(",")[0]) <= hi:
                    kept.append(line)
        (dst / "gt" / "gt.txt").write_text("\n".join(kept) + "\n",
                                          encoding="utf-8")
        shutil.copy2(src / "seqinfo.ini", dst / "seqinfo.ini")
        print(f"  {seq}: frames {lo}..{hi} | GT rows {len(kept)}/{total} "
              f"({len(kept)/total*100:.1f}%)")
    print("\ndone. For evaluation, point GT_FOLDER here, "
          "and write tracking results for the second half of the frames only.")


if __name__ == "__main__":
    main()
