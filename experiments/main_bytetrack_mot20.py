# -*- coding: utf-8 -*-
"""ByteTrack on MOT20 half-val: the host, GlideMOT with the MOT17 gains, and PAKF.

The gains (λ=6.4, μ=1.0 with the IoI proxy, k=2.2) were set on MOT17 half-val
and are used here unchanged; nothing is tuned on MOT20.

Protocol (the same as on MOT17)
-------------------------------
  detections    YOLOX-X, yolox_x_MOT20_ablation.pt, trained with the first half
                of each MOT20 train sequence
  frames        half-val: frames [N//2+2, N] of each sequence, the same rule as MOT17
  association   main pool (conf >= 0.10, NMS 0.70)
  dispersion    loose pool (conf >= 0.01, NMS 0.95), used for signal ① only
  tracker       the same TRACKER_KWARGS as on MOT17

Variants
--------
  base   host ByteTrack (all gains 0)                Table II, ByteTrack / MOT20
  tri1   GlideMOT, ①+②+③ with the MOT17 gains        Table II, ByteTrack / MOT20
  pakf   PAKF noise rule (control, see control_pakf)       Table III

Usage
-----
  python experiments/main_bytetrack_mot20.py
  python tools/eval_hota.py --tag main_bytetrack_mot20_owned --dataset mot20 --half-val
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(_HERE.parent))

from glidemot import mot20_io as io  # noqa: E402
from glidemot.paths import RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import prior_variants  # noqa: E402
from experiments._shared.bytetrack import ByteTrackRunner, default_variants, parse_args, write_summary  # noqa: E402

DET_TAG = "mot20"
VARIANTS = default_variants()
_runner = ByteTrackRunner(io, DET_TAG, io.half_val_range)
_DISP_CACHE = _runner.disp_cache
_OVL_CACHE = _runner.ovl_cache
dispersion_of = _runner.dispersion_of
overlap_of = _runner.overlap_of


def run_sequence(seq: str, out_path: Path, kwargs: dict,
                 proxy: str | None, is_pakf: bool) -> list:
    """Run one sequence (half-val frames), write the result file and return the logged R scales."""
    return _runner.run_sequence(seq, out_path, kwargs, proxy, is_pakf)


def main() -> None:
    args, seqs, variants = parse_args(io.TRAIN_SEQS, "main_bytetrack_mot20_owned", VARIANTS)
    run_dir = RUNS_ROOT / args.tag
    merged = prior_variants(run_dir, seqs, args.iou_thr, detections=DET_TAG, dataset="MOT20 half-val")
    run_dir.mkdir(parents=True, exist_ok=True)
    ranges = {s: io.half_val_range(s) for s in seqs}
    total = sum(hi - lo + 1 for lo, hi in ranges.values())
    print(f"dataset=MOT20 half-val | detections={DET_TAG}")
    print(f"{len(seqs)} sequences / {total} frames | {len(variants)} variants")
    for s in seqs:
        print(f"    {s}: frames {ranges[s][0]}..{ranges[s][1]}")
    merged.update(_runner.evaluate(run_sequence, run_dir, variants, seqs, args.iou_thr))
    config = {"dataset": "MOT20 half-val", "seqs": seqs,
              "frame_ranges": {s: list(r) for s, r in ranges.items()},
              "iou_thr": args.iou_thr, "detections": DET_TAG}
    stab_path = write_summary(run_dir, config, "half-val [N//2+2, N], the same rule as MOT17",
                              merged, variants)
    print("  RJ drop > 0 means smoother output. "
          "For reference, ByteTrack / MOT17 in the paper: +7.55%.")
    print("=" * 78)
    print(f"\nwritten: {stab_path}")
    print(f"next: python tools/eval_hota.py --tag {args.tag} --dataset mot20 --half-val")


if __name__ == "__main__":
    main()
