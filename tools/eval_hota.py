# -*- coding: utf-8 -*-
"""HOTA / IDF1 / MOTA with TrackEval for the outputs in runs/<tag>/<variant>/<seq>.txt.

Folder layout expected by TrackEval's MotChallenge2DBox:
  GT:       <gt_folder>/<seq>/gt/gt.txt and seqinfo.ini
  results:  runs/<tag>/<variant>/<seq>.txt   (TRACKER_SUB_FOLDER='')
  seqmap:   written by this script from the sequences that were run, so that
            sequences without results are not evaluated

TrackEval filters the ground truth itself (zero_marked and class; visibility
is not used), the same rule as glidemot.mot17_io.load_gt.

The YOLOX-X weights were trained on the first half of each MOT17 / MOT20 train
sequence, so both datasets are evaluated on the second half (--half-val; the GT
folders data/gt_halfval*/ come from tools/make_halfval_gt.py). DanceTrack
is evaluated on its whole official val split.

Usage
-----
  python tools/eval_hota.py --tag main_bytetrack_mot17_owned --half-val
  python tools/eval_hota.py --tag main_bytetrack_mot20_owned --dataset mot20 --half-val
  python tools/eval_hota.py --tag main_bytetrack_dancetrack_owned --dataset dancetrack
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import DATA_ROOT, GT_ROOT, RUNS_ROOT, add_source_to_path  # noqa: E402
from glidemot.run_inputs import validate_score_inputs  # noqa: E402
add_source_to_path("TRACKEVAL_SRC")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, required=True,
                    help="experiment folder under runs/")
    ap.add_argument("--variants", type=str, default="",
                    help="comma-separated; empty = every subfolder of the run folder")
    ap.add_argument("--half-val", action="store_true",
                    help="use data/gt_halfval/ as GT (required with the YOLOX ablation weights, "
                         "which were trained on the first half of MOT17 train)")
    ap.add_argument("--dataset", type=str, default="mot17",
                    choices=("mot17", "mot20", "dancetrack"),
                    help="dancetrack: GT from datasets/DanceTrack/val, "
                         "the whole val split (official held-out split, no half-val); "
                         "mot20: the same protocol as mot17, needs --half-val")
    args = ap.parse_args()
    if args.dataset == "dancetrack" and args.half_val:
        raise SystemExit(
            "DanceTrack val is the official held-out split, unseen by the weights; it has no half-val split. "
            "--dataset dancetrack and --half-val cannot be used together.")
    if args.dataset in ("mot17", "mot20") and not args.half_val:
        raise SystemExit(
            f"{args.dataset.upper()} requires --half-val. The detector was trained on the first half.")

    run_dir = RUNS_ROOT / args.tag
    if not run_dir.is_dir():
        raise SystemExit(f"not found: {run_dir}")

    # names starting with '_' are outputs of this script (_trackeval/, _seqmap.txt), not variants
    variants = ([v.strip() for v in args.variants.split(",") if v.strip()]
                or sorted(d.name for d in run_dir.iterdir()
                          if d.is_dir() and not d.name.startswith("_")))
    seqs = sorted({p.stem for v in variants
                   for p in (run_dir / v).glob("*.txt")})
    if not seqs:
        raise SystemExit(f"no result .txt files in {run_dir}")
    validate_score_inputs(run_dir, variants, seqs)

    import trackeval

    # seqmap with only the sequences that were run
    seqmap = run_dir / "_seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n", encoding="utf-8")

    # GT folder: with --half-val, data/gt_halfval/ (only the second half of each sequence).
    # Needed with the YOLOX ablation weights: they were trained on the first half,
    # so evaluating on the whole train split would evaluate on training data.
    #
    # DanceTrack: val is the official held-out split and yolox_x_dancetrack_ablation
    # was trained on train only, so the whole val split is evaluated. Its GT layout is
    # the same as MOT17 (<seq>/gt/gt.txt and seqinfo.ini), so SKIP_SPLIT_FOL=True works.
    #
    # MOT20: the same protocol as MOT17, with its own half-val GT folder (gt_halfval_mot20),
    # so that the sequences of the two datasets do not share a folder.
    if args.dataset == "dancetrack":
        gt_folder = DATA_ROOT / "DanceTrack" / "val"
        if not gt_folder.is_dir():
            raise SystemExit(f"not found: {gt_folder}")
    elif args.dataset == "mot20":
        gt_folder = GT_ROOT / "gt_halfval_mot20"
        if not gt_folder.is_dir():
            raise SystemExit(f"not found: {gt_folder}; first run "
                             f"tools/make_halfval_gt.py --dataset mot20")
    else:
        gt_folder = GT_ROOT / "gt_halfval"
        if not gt_folder.is_dir():
            raise SystemExit(f"not found: {gt_folder}; first run tools/make_halfval_gt.py")

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({"USE_PARALLEL": False, "PRINT_CONFIG": False,
                     "OUTPUT_SUMMARY": True, "OUTPUT_DETAILED": True,
                     "PLOT_CURVES": False})

    # BENCHMARK must match the dataset: TrackEval uses it to pick the distractor classes
    # (mot_challenge_2d_box.py:321-323); MOT20 also counts non_mot_vehicle as a distractor.
    # With the wrong value, predictions on such vehicles are not removed and FP is too high.
    # DanceTrack GT has only class 1, so the distractor removal does nothing there.
    benchmark = "MOT20" if args.dataset == "mot20" else "MOT17"

    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({
        "GT_FOLDER": str(gt_folder),
        "TRACKERS_FOLDER": str(run_dir),
        "OUTPUT_FOLDER": str(run_dir / "_trackeval"),
        "TRACKERS_TO_EVAL": variants,
        "BENCHMARK": benchmark,
        "SPLIT_TO_EVAL": "train",
        "SKIP_SPLIT_FOL": True,        # gt_fol / tracker_fol without an extra MOT17-train level
        "TRACKER_SUB_FOLDER": "",      # results directly in <variant>/<seq>.txt
        "OUTPUT_SUB_FOLDER": "",
        "SEQMAP_FILE": str(seqmap),
        "DO_PREPROC": True,            # MOT17 standard: drop matches to distractor classes
        "PRINT_CONFIG": False,
    })

    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(),
               trackeval.metrics.Identity()]
    evaluator = trackeval.Evaluator(eval_cfg)
    res, _ = evaluator.evaluate([trackeval.datasets.MotChallenge2DBox(ds_cfg)],
                                metrics)

    print("\n" + "=" * 60)
    print(f"  {'variant':<20s} {'HOTA':>8s} {'IDF1':>8s} {'MOTA':>8s} "
          f"{'IDSW':>7s} {'Frag':>7s}")
    print("  " + "-" * 54)
    block = res["MotChallenge2DBox"]
    for v in variants:
        c = block[v]["COMBINED_SEQ"]["pedestrian"]
        print(f"  {v:<20s} {c['HOTA']['HOTA'].mean() * 100:>8.2f} "
              f"{c['Identity']['IDF1'] * 100:>8.2f} "
              f"{c['CLEAR']['MOTA'] * 100:>8.2f} "
              f"{int(c['CLEAR']['IDSW']):>7d} {int(c['CLEAR']['Frag']):>7d}")
    print("=" * 60)
    print(f"\ndetailed results: {run_dir / '_trackeval'}")


if __name__ == "__main__":
    main()
