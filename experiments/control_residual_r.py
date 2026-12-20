# -*- coding: utf-8 -*-
"""Residual-based adaptive R (Sage-Husa / Akhlaghi type) as a control (Table III (b), row "Residual-based R").

This family, used for example by IMM-JHSE (Expert Syst. Appl., 2026), does not
look at the detection: it estimates R from the filter's own residuals, so R can
grow or shrink.

Rule (gated_bytetrack.GatedSTrack._residual_scale): every track keeps
(z − H x⁺)² + diag(H P⁺ Hᵀ) of its last m updates, per dimension of the
measurement (x, y, a, h); their mean is the estimate R̂, the scale vector is
R̂ / σ0² with a floor of 1e-3, and the first update (no history) uses R0.
IMM-JHSE first runs a dummy update with the old R so that the current residual
enters the window; this is the classic Sage-Husa form with past residuals only.
Windows m in {3, 5, 10}; m=5, the value of IMM-JHSE, is the row in Table III.

Usage
-----
  python experiments/control_residual_r.py --dataset mot17
  python experiments/control_residual_r.py --dataset mot20
  python tools/eval_hota.py --tag control_residual_r_mot17 --half-val --dataset mot17
  python tools/eval_hota.py --tag control_residual_r_mot20 --half-val --dataset mot20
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
from glidemot.run_inputs import prior_variants, require_tracks, reusable_tracks  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import lag_metric as lm                           # noqa: E402
from glidemot import stability_mot as sm                        # noqa: E402
from experiments._shared import CLUSTER_MODE, TRACKER_KWARGS, WORK_POINT  # noqa: E402
from update_log import dataset_ctx                        # noqa: E402
from control_learned_r import run_sequence, md5_equal             # noqa: E402

WINDOWS = [5, 3, 10]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mot17", "mot20"], default="mot17")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    args = ap.parse_args()
    ds = args.dataset
    io, seqs, det_tag, ref_dir = dataset_ctx(ds)
    require_tracks(ref_dir / "base", seqs)
    run_dir = RUNS_ROOT / f"control_residual_r_{ds}"
    results = prior_variants(run_dir, seqs, args.iou_thr, dataset=ds, cluster_mode=CLUSTER_MODE,
                             work_point=WORK_POINT, protocol="half-val", windows=WINDOWS, **TRACKER_KWARGS)
    run_dir.mkdir(parents=True, exist_ok=True)
    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}
    stab_path = run_dir / "stability.json"

    def save():
        with open(stab_path, "w", encoding="utf-8") as fp:
            json.dump({"config": {"dataset": ds, "seqs": seqs, "iou_thr": args.iou_thr, "cluster_mode": CLUSTER_MODE,
                                  "work_point": WORK_POINT, "protocol": "half-val", "windows": WINDOWS,
                                  **TRACKER_KWARGS}, "variants": results}, fp, indent=2, ensure_ascii=False)

    def run(name, kw, note):
        if reusable_tracks(run_dir, name, results, seqs, ref_dir / "base" if name == "base" else None):
            if name == "base" and not results[name].get("byte_identical_to_ref"):
                results[name]["byte_identical_to_ref"] = True
                save()
            return results[name]
        r_logs, same_all = [], True
        for seq in seqs:
            out_path = run_dir / name / f"{seq}.txt"
            r_logs += run_sequence(io, det_tag, seq, out_path, kw)
            if name == "base":
                ref = ref_dir / "base" / f"{seq}.txt"
                same_all = same_all and ref.is_file() and md5_equal(out_path, ref)
        preds = {s: io.read_mot_results(run_dir / name / f"{s}.txt") for s in seqs}
        per_seq = {s: sm.evaluate_sequence(preds[s], gts[s], args.iou_thr) for s in seqs}
        overall = sm.aggregate(per_seq)
        lag = lm.aggregate_lag({s: lm.sequence_lag(preds[s], gts[s], args.iou_thr) for s in seqs})
        r = np.asarray(r_logs, dtype=float)
        results[name] = {"note": note, "kwargs": kw, "r_scale_mean": float(r.mean()) if len(r) else 1.0,
                         "r_scale_median": float(np.median(r)) if len(r) else 1.0,
                         "r_scale_frac_lt_1": float(np.mean(r < 1.0 - 1e-9)) if len(r) else 0.0,
                         "per_seq": per_seq, "overall": overall, "lag": lag}
        if name == "base":
            results[name]["byte_identical_to_ref"] = bool(same_all)
        save()
        print(f"  {name:14s} R̄={results[name]['r_scale_mean']:7.3f}  RJ={overall['RJ_mean']:.4f}  "
              f"Lag={lag['Lag_mean']:+.4f}"
              + (f"  md5 {'✅' if same_all else '❌'}" if name == "base" else ""))
        return results[name]

    print(f"ByteTrack | {ds} half-val | residual-based adaptive R (control_residual_r)\n")
    base = run("base", dict(), "host (zero gains)")
    if not results["base"]["byte_identical_to_ref"]:
        raise SystemExit("base differs from the reference; fix that before running")
    run("work_point", dict(WORK_POINT), "three-signal gains (hand-written rule)")
    for m in WINDOWS:
        run(f"residual_m{m}", dict(r_mode="residual", residual_window=m), f"residual-based adaptive R, window {m}")

    base_rj, base_lag = base["overall"]["RJ_mean"], base["lag"]["Lag_mean"]
    print(f"\n  {'variant':14s} {'R̄':>7s} {'f(r<1)':>7s} {'RJ':>8s} {'Δjitter%':>8s} {'Δlag':>8s}")
    for name, v in results.items():
        rj = v["overall"]["RJ_mean"]
        print(f"  {name:14s} {v['r_scale_mean']:7.3f} {v.get('r_scale_frac_lt_1', 0.0):7.2f} {rj:8.4f} "
              f"{(1 - rj / base_rj) * 100:+8.2f} {v['lag']['Lag_mean'] - base_lag:+8.4f}")
    print(f"\nwritten: {stab_path}\nnext: python tools/eval_hota.py --tag control_residual_r_{ds} "
          f"--half-val --dataset {ds}")


if __name__ == "__main__":
    main()
