# -*- coding: utf-8 -*-
"""Response lag (Lag) of GlideMOT and of the controls, next to RJ.

RJ penalises jitter but not delay. Any low-pass filter lowers RJ at the cost of
an output that trails the true motion (the jitter-lag trade-off described for
the One Euro filter, Casiez et al., CHI 2012). Lag measures that delay, so that
smoothing and sluggishness can be told apart.

The metric is in glidemot/lag_metric.py: τ* = argmin_τ mean ‖c_pred(t) − c_gt(t − τ)‖,
in frames; a positive value means that the output trails the ground truth.

Expected behaviour
------------------
* An EMA s_t = α x_t + (1 − α) s_{t−1} is a first-order low-pass without a motion
  model; its low-frequency group delay is (1 − α)/α frames, 0.2987 for α = 0.77.
* A Kalman filter has a velocity state. Enlarging R makes it follow the prediction,
  which extrapolates the velocity, so constant motion gives no steady-state lag.
At the same RJ reduction, GlideMOT should therefore add much less lag than an EMA.
(Check of the metric: EMA α = 0.77 on MOT17-09 gives a median lag of +0.300
frames, close to the theoretical 0.2987.)

Lag needs only the saved tracker outputs, so this script reads runs/ and runs no
tracker. It writes runs/eval_lag_<dataset>_owned.json, used for Lag in Tables II
and III.

Usage
-----
  python experiments/eval_lag.py --dataset mot17
  python experiments/eval_lag.py --dataset mot20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import RUNS_ROOT  # noqa: E402

from glidemot import lag_metric as lg                      # noqa: E402
from glidemot import mot17_io, mot20_io                    # noqa: E402
from glidemot import stability_mot as sm                   # noqa: E402

# variants per dataset: label -> folder relative to runs/
# GlideMOT (tri1) and the controls are in different run folders, so the paths are written out
# the GlideMOT folders carry the cluster-rule suffix {sfx}: "" (raw) or "_owned" (the paper)
# the controls do not use the dispersion signal, so their folders have no suffix
CASES = {
    "mot17": [
        ("base", "control_rules_smoothers_mot17/base"),
        ("ours_tri1", "main_bytetrack_mot17{sfx}/tri1"),
        ("nsa", "control_rules_smoothers_mot17/nsa"),
        ("amn", "control_rules_smoothers_mot17/amn"),
        ("pakf", "control_pakf/pakf"),
        ("ema_a09", "control_rules_smoothers_mot17/ema_a09"),
        ("ema_a08", "control_rules_smoothers_mot17/ema_a08"),
        ("ema_a077", "control_rules_smoothers_mot17/ema_a077"),
        # matched to the jitter reduction of GlideMOT (7.55%)
        ("ema_a0767", "control_rules_smoothers_mot17/ema_a0767"),
        ("ema_a07", "control_rules_smoothers_mot17/ema_a07"),
        ("ema_a06", "control_rules_smoothers_mot17/ema_a06"),
        ("ema_a05", "control_rules_smoothers_mot17/ema_a05"),
        ("oneeuro_c120", "control_rules_smoothers_mot17/oneeuro_c120"),
        ("oneeuro_c100", "control_rules_smoothers_mot17/oneeuro_c100"),
        ("oneeuro_c80", "control_rules_smoothers_mot17/oneeuro_c80"),
        ("oneeuro_c50", "control_rules_smoothers_mot17/oneeuro_c50"),
        ("oneeuro_c30", "control_rules_smoothers_mot17/oneeuro_c30"),
    ],
    "mot20": [
        ("base", "control_rules_smoothers_mot20/base"),
        ("ours_tri1", "main_bytetrack_mot20{sfx}/tri1"),
        ("nsa", "control_rules_smoothers_mot20/nsa"),
        ("amn", "control_rules_smoothers_mot20/amn"),
        ("pakf", "main_bytetrack_mot20{sfx}/pakf"),
        ("ema_a09", "control_rules_smoothers_mot20/ema_a09"),
        ("ema_a08", "control_rules_smoothers_mot20/ema_a08"),
        # matched to the jitter reduction of GlideMOT (10.00%)
        ("ema_a0777", "control_rules_smoothers_mot20/ema_a0777"),
        ("ema_a077", "control_rules_smoothers_mot20/ema_a077"),
        ("ema_a07", "control_rules_smoothers_mot20/ema_a07"),
        ("ema_a06", "control_rules_smoothers_mot20/ema_a06"),
        ("ema_a05", "control_rules_smoothers_mot20/ema_a05"),
        ("oneeuro_c120", "control_rules_smoothers_mot20/oneeuro_c120"),
        ("oneeuro_c100", "control_rules_smoothers_mot20/oneeuro_c100"),
        ("oneeuro_c80", "control_rules_smoothers_mot20/oneeuro_c80"),
        ("oneeuro_c50", "control_rules_smoothers_mot20/oneeuro_c50"),
        ("oneeuro_c30", "control_rules_smoothers_mot20/oneeuro_c30"),
    ],
}

DATASETS = {
    "mot17": dict(io=mot17_io, seqs=mot17_io.FRCNN_TRAIN_SEQS),
    "mot20": dict(io=mot20_io, seqs=mot20_io.TRAIN_SEQS),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="mot17",
                    choices=sorted(DATASETS))
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--min-speed", type=float, default=0.5)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--skip-rj", action="store_true",
                    help="compute only Lag and skip RJ")
    ap.add_argument("--mode", type=str, default="owned", choices=("raw", "owned"),
                    help="cluster rule of the GlideMOT results: owned (the paper) reads the *_owned folders "
                         "and writes eval_lag_<ds>_owned.json; "
                         "raw (without ownership) reads the folders without the suffix and writes eval_lag_<ds>.json")
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    io = cfg["io"]
    seqs = list(cfg["seqs"])
    runs = RUNS_ROOT
    sfx = "" if args.mode == "raw" else f"_{args.mode}"

    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    cases = [(label, rel.format(sfx=sfx)) for label, rel in CASES[args.dataset]
             if not picked or label in picked]
    unknown = picked - {label for label, _ in cases}
    if unknown:
        ap.error(f"Unknown variants: {sorted(unknown)}")

    print(f"dataset={args.dataset} | cluster rule={args.mode} | {len(seqs)} sequences | {len(cases)} variants | "
          f"thresholds: segment length>={args.min_len} frames, mean GT speed>={args.min_speed} px/frame")
    print("Lag > 0 means that the output trails the ground truth (frames)\n")

    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}

    results = {}
    base_lag = base_rj = None
    print(f"  {'variant':14s} {'RJ':>8s} {'drop%':>8s} "
          f"{'Lag(fr)':>9s} {'net Lag':>8s} {'segments':>11s}")
    for label, rel in cases:
        d = runs / rel
        missing = [s for s in seqs if not (d / f"{s}.txt").is_file() or not (d / f"{s}.txt").stat().st_size]
        if missing:
            print(f"  {label:14s} missing files: {rel} lacks {len(missing)} sequences")
            continue

        per_lag, per_stab = {}, {}
        for s in seqs:
            pred = io.read_mot_results(d / f"{s}.txt")
            per_lag[s] = lg.sequence_lag(pred, gts[s], args.iou_thr,
                                         args.min_len, args.min_speed)
            if not args.skip_rj:
                per_stab[s] = sm.evaluate_sequence(pred, gts[s], args.iou_thr)
        lag = lg.aggregate_lag(per_lag)
        stab = sm.aggregate(per_stab) if per_stab else {}

        rj = stab.get("RJ_mean", float("nan"))
        if label == "base":
            base_lag, base_rj = lag["Lag_mean"], rj
        drop = ((1.0 - rj / base_rj) * 100.0
                if base_rj and np.isfinite(rj) else float("nan"))
        net = (lag["Lag_mean"] - base_lag
               if base_lag is not None else float("nan"))

        results[label] = {"path": rel, "lag": lag, "stability": stab,
                          "rj_drop_pct": float(drop),
                          "net_lag_vs_base": float(net)}
        print(f"  {label:14s} {rj:8.4f} {drop:+8.2f} {lag['Lag_mean']:+9.3f} "
              f"{net:+8.3f} {int(lag['n_seg_used']):5d}/"
              f"{int(lag['n_seg_total']):5d}")

    out_path = runs / f"eval_lag_{args.dataset}{sfx}.json"
    if not results:
        raise SystemExit("No complete variants to score. See docs/REPRODUCING.md#order-of-runs.")
    if out_path.exists():
        previous = json.loads(out_path.read_text(encoding="utf-8"))
        if set(previous["variants"]) - set(results):
            raise SystemExit(f"Refusing to replace {out_path} with a partial run. Use a fresh GLIDEMOT_RUNS_ROOT.")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"dataset": args.dataset, "seqs": seqs,
                              "cluster_mode": args.mode,
                              "iou_thr": args.iou_thr,
                              "min_len": args.min_len,
                              "min_speed": args.min_speed,
                              "tau_grid": "[-2, 3] step 0.05",
                              "skip_rj": bool(args.skip_rj)},
                   "variants": results}, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {out_path}")


if __name__ == "__main__":
    main()
