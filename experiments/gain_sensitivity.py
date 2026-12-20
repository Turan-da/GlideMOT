# -*- coding: utf-8 -*-
"""Gain sensitivity on ByteTrack / MOT17 half-val (Fig. 6).

One gain is swept at a time, with the other two fixed at GlideMOT's gains
(λ=6.4, μ=1.0 with the IoI proxy, k=2.2). Each axis runs from 0 (that signal
switched off, without compensating the other two gains) to three times its
working-point value. Unlike the ablation in main_bytetrack_mot17, nothing is re-matched to the
same jitter here.

The sweep uses the MOT17 half-val detections and the same runner as the main table.

Usage
-----
  python experiments/gain_sensitivity.py --axis disp      # also: ovl, r, all
  python tools/eval_hota.py --tag gain_sensitivity_mot17_owned --half-val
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
from glidemot.run_inputs import prior_variants  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import mot17_io, mot20_io                      # noqa: E402
from glidemot import stability_mot as sm                     # noqa: E402
from experiments._shared import TRACKER_KWARGS, WORK_POINT  # noqa: E402
from experiments._shared.bytetrack import run_mot17 as run_sequence  # noqa: E402

DATASETS = {
    "mot17": dict(io=mot17_io, seqs=mot17_io.FRCNN_TRAIN_SEQS),
    "mot20": dict(io=mot20_io, seqs=mot20_io.TRAIN_SEQS),
}

# grid of each axis: from 0 (signal off) to 3x the working-point gain, around that gain,
# so that both a gain one step off and a gain far off can be read
AXES = {
    "disp": ("disp_gain", [0.0, 1.6, 3.2, 6.4, 9.6, 12.8, 19.2]),
    "ovl":  ("ovl_gain",  [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]),
    "r":    ("r_gain",    [0.0, 0.55, 1.1, 2.2, 3.3, 4.4, 6.6]),
}
for _axis, (_key, _grid) in AXES.items():
    if not any(abs(g - WORK_POINT[_key]) < 1e-9 for g in _grid):
        raise SystemExit(f"gain_sensitivity: the {_axis} grid does not contain "
                         f"the working-point gain {WORK_POINT[_key]}")


def build_variants(axis: str) -> list:
    """Return [(name, kwargs, proxy)]; the proxy is needed only when ovl_gain > 0."""
    key, grid = AXES[axis]
    out = []
    for v in grid:
        kw = dict(WORK_POINT)
        kw[key] = v
        # with ovl_gain = 0 the proxy is not used and is None,
        # as the checks in signal_compare and main_bytetrack_mot17 require
        proxy = "ioi" if kw["ovl_gain"] > 0.0 else None
        out.append((f"{axis}_{v:.2f}", kw, proxy))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="mot17",
                    choices=["mot17"])
    ap.add_argument("--axis", type=str, default="disp",
                    choices=sorted(AXES) + ["all"])
    ap.add_argument("--seqs", type=str, default="")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    io = cfg["io"]
    seqs = ([s.strip() for s in args.seqs.split(",") if s.strip()]
            or list(cfg["seqs"]))
    # default output folder (owned clusters)
    tag = args.tag or f"gain_sensitivity_{args.dataset}_owned"

    axes = sorted(AXES) if args.axis == "all" else [args.axis]
    variants = [("base", dict(), None)]
    seen = {"base"}
    for ax in axes:
        for name, kw, proxy in build_variants(ax):
            # the working point appears on all three axes under different names (disp_6.40 / ovl_1.00 / r_2.20);
            # each one is run, which doubles as a consistency check: the three RJ values must be identical
            if name in seen:
                continue
            seen.add(name)
            variants.append((name, kw, proxy))

    run_dir = RUNS_ROOT / tag
    settings = {
        "dataset": args.dataset, "host": "bytetrack", "work_point": WORK_POINT,
        # JSON stores the full grid as lists, even when running one axis at a time.
        "axes": {axis: list(spec) for axis, spec in AXES.items()},
        "association_detection_pool": "main(conf>=0.10,NMS=0.70)",
        "dispersion_detection_pool": "loose(conf>=0.01,NMS=0.95)",
        "protocol": "half-val", **TRACKER_KWARGS,
    }
    merged = prior_variants(run_dir, seqs, args.iou_thr, **settings)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"host=ByteTrack | dataset={args.dataset} | {len(seqs)} sequences | "
          f"axes={','.join(axes)} | {len(variants)} variants")
    print(f"gains: λ={WORK_POINT['disp_gain']} μ={WORK_POINT['ovl_gain']} (IoI) "
          f"k={WORK_POINT['r_gain']}\n")

    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}

    stab_path = run_dir / "stability.json"
    base_rj = merged.get("base", {}).get("overall", {}).get("RJ_mean")

    print(f"  {'variant':14s} {'mean r':>9s} {'RJ':>8s} {'drop %':>8s} {'Cov%':>7s}")
    for name, kw, proxy in variants:
        r_logs = []
        for seq in seqs:
            a, _, _ = run_sequence(seq, run_dir / name / f"{seq}.txt", kw, proxy)
            r_logs += a
        per_seq = {s: sm.evaluate_sequence(
            io.read_mot_results(run_dir / name / f"{s}.txt"),
            gts[s], args.iou_thr) for s in seqs}
        overall = sm.aggregate(per_seq)
        rj = overall["RJ_mean"]
        if name == "base":
            base_rj = rj
        drop = (1.0 - rj / base_rj) * 100.0 if base_rj else float("nan")
        r = np.asarray(r_logs, dtype=float)
        merged[name] = {
            "kwargs": kw, "proxy": proxy,
            "r_scale_mean": float(r.mean()) if len(r) else 1.0,
            "n_kf_updates": int(len(r)),
            "rj_drop_pct": float(drop),
            "per_seq": per_seq, "overall": overall,
        }
        print(f"  {name:14s} {merged[name]['r_scale_mean']:9.4f} {rj:8.4f} "
              f"{drop:+8.2f} {overall['Coverage']*100:7.2f}")

    with open(stab_path, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"seqs": seqs, "iou_thr": args.iou_thr, **settings},
                   "variants": merged}, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {stab_path}")


if __name__ == "__main__":
    main()
