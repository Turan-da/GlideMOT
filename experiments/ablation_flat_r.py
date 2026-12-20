# -*- coding: utf-8 -*-
"""Uniform enlargement of R, the flat-R control (Table V (b), row x2.876).

Every Kalman update multiplies R by the same constant r. The first constant is
the mean R scale r̄ that GlideMOT applies at its gains (λ=6.4, μ=1.0, k=2.2);
everything else is as for GlideMOT. Both enlarge R by the same amount on
average and differ only in which updates the enlargement goes to. Larger
constants can be added with --extra. (The x3 row of Table V comes from ablation_owned_controls.)

Variants
--------
  base        host ByteTrack
  work_point  GlideMOT at its gains (RJ 2.5087)
  flat_<r>    R multiplied by r at every update (r = r̄, then the --extra values)

Usage
-----
  python experiments/ablation_flat_r.py --extra 4.5,7
  python tools/eval_hota.py --tag ablation_flat_r_mot17 --half-val --dataset mot17
  python tools/add_lag_to_runs.py --runs ablation_flat_r_mot17 --dataset mot17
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
from glidemot.run_inputs import prior_variants, reusable_tracks  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import mot17_io as io                          # noqa: E402
from glidemot import stability_mot as sm                     # noqa: E402
from experiments._shared import CLUSTER_MODE, TRACKER_KWARGS, WORK_POINT  # noqa: E402
from experiments._shared.bytetrack import run_mot17 as run_sequence  # noqa: E402

TAG = "ablation_flat_r_mot17"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="", help="extra constants r for flat_<r>, comma-separated")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    args = ap.parse_args()
    run_dir = RUNS_ROOT / TAG
    run_dir.mkdir(parents=True, exist_ok=True)
    seqs = list(io.FRCNN_TRAIN_SEQS)
    config = {"dataset": "mot17", "seqs": seqs, "iou_thr": args.iou_thr,
              "cluster_mode": CLUSTER_MODE, "work_point": WORK_POINT,
              "protocol": "half-val", **TRACKER_KWARGS}
    results = prior_variants(run_dir, **config)
    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}

    stab_path = run_dir / "stability.json"

    def run(name, kw, proxy):
        if reusable_tracks(run_dir, name, results, seqs):
            return results[name]
        r_logs = []
        for seq in seqs:
            a, _, _ = run_sequence(seq, run_dir / name / f"{seq}.txt", kw, proxy)
            r_logs += a
        per_seq = {s: sm.evaluate_sequence(io.read_mot_results(run_dir / name / f"{s}.txt"),
                                           gts[s], args.iou_thr) for s in seqs}
        overall = sm.aggregate(per_seq)
        r = np.asarray(r_logs, dtype=float)
        results[name] = {"kwargs": kw, "proxy": proxy,
                         "r_scale_mean": float(r.mean()) if len(r) else 1.0,
                         "per_seq": per_seq, "overall": overall}
        with open(stab_path, "w", encoding="utf-8") as fp:
            json.dump({"config": config, "variants": results}, fp, indent=2, ensure_ascii=False)
        return results[name]

    print(f"ByteTrack | MOT17 half-val | clusters={CLUSTER_MODE} | gains {WORK_POINT}\n")
    base = run("base", dict(), None)
    wp = run("work_point", dict(WORK_POINT), "ioi")
    base_rj = base["overall"]["RJ_mean"]
    r_bar = wp["r_scale_mean"]
    flats = [round(r_bar, 3)] + [float(v) for v in args.extra.split(",") if v.strip()]
    for r in flats:
        run(f"flat_{r:g}", dict(r_flat=r), None)

    print(f"  {'variant':16s} {'mean r':>8s} {'RJ':>8s} {'drop %':>8s}")
    for name, v in results.items():
        rj = v["overall"]["RJ_mean"]
        print(f"  {name:16s} {v['r_scale_mean']:8.3f} {rj:8.4f} {(1 - rj / base_rj) * 100:+8.2f}")
    print(f"\nwritten: {stab_path}\nnext: python tools/eval_hota.py --tag {TAG} --half-val --dataset mot17")


if __name__ == "__main__":
    main()
