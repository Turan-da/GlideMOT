# -*- coding: utf-8 -*-
"""ByteTrack on the DanceTrack validation set: the host, GlideMOT with the MOT17 gains, and PAKF.

The gains (λ=6.4, μ=1.0 with the IoI proxy, k=2.2) were set on MOT17 half-val
and are used here unchanged. DanceTrack tests the motion-model boundary
(Section VI): dancers stop and reverse constantly, so the constant-velocity
prediction is itself often wrong.

Protocol
--------
  detections    YOLOX-X, yolox_x_dancetrack_ablation.pt, trained on the DanceTrack
                train split only (see tools/export_detections_dancetrack.py)
  frames        the whole official val split (25 sequences); it is held out from
                training, so no half-val split is needed
  association   main pool (conf >= 0.10, NMS 0.70)
  dispersion    loose pool (conf >= 0.01, NMS 0.95), used for signal ① only
  tracker       the same TRACKER_KWARGS as on MOT17

Variants
--------
  base   host ByteTrack (all gains 0)
  tri1   GlideMOT, ①+②+③ with the MOT17 gains
  pakf   PAKF noise rule (control, see control_pakf)

Usage
-----
  python experiments/main_bytetrack_dancetrack.py
  python tools/eval_hota.py --tag main_bytetrack_dancetrack_owned --dataset dancetrack
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(_HERE.parent))

from glidemot import dancetrack_io as dio  # noqa: E402
from glidemot.paths import RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import prior_variants  # noqa: E402
from experiments._shared.bytetrack import ByteTrackRunner, default_variants, parse_args, write_summary  # noqa: E402

DET_TAG = "dancetrack"
VARIANTS = default_variants()
_runner = ByteTrackRunner(dio, DET_TAG, dio.full_range)
_DISP_CACHE = _runner.disp_cache
_OVL_CACHE = _runner.ovl_cache
dispersion_of = _runner.dispersion_of
overlap_of = _runner.overlap_of


def run_sequence(seq: str, out_path: Path, kwargs: dict,
                 proxy: str | None, is_pakf: bool) -> list:
    """Run one sequence (the whole val split), write the result file and return the logged R scales."""
    return _runner.run_sequence(seq, out_path, kwargs, proxy, is_pakf)


def main() -> None:
    args, seqs, variants = parse_args(dio.VAL_SEQS, "main_bytetrack_dancetrack_owned", VARIANTS)
    run_dir = RUNS_ROOT / args.tag
    merged = prior_variants(run_dir, seqs, args.iou_thr, detections=DET_TAG, dataset="DanceTrack val")
    run_dir.mkdir(parents=True, exist_ok=True)
    total = sum(dio.read_seqinfo(s)["length"] for s in seqs)
    print(f"dataset=DanceTrack val | detections={DET_TAG} | frames=whole val split (official held-out)")
    print(f"{len(seqs)} sequences / {total} frames | {len(variants)} variants")
    merged.update(_runner.evaluate(run_sequence, run_dir, variants, seqs, args.iou_thr))
    config = {"dataset": "DanceTrack val", "seqs": seqs,
              "iou_thr": args.iou_thr, "detections": DET_TAG}
    stab_path = write_summary(run_dir, config, "official val split (no half-split needed)",
                              merged, variants)
    print("  RJ drop > 0 means smoother output. On MOT17 (paper): GlideMOT +7.55%, PAKF −23.66%.")
    print("=" * 78)
    print(f"\nwritten: {stab_path}")
    print(f"next: python tools/eval_hota.py --tag {args.tag} --dataset dancetrack")


if __name__ == "__main__":
    main()
