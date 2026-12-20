# -*- coding: utf-8 -*-
"""SNSA at a jitter-matched α on ByteTrack / MOT17 half-val
(Table S1, row "SNSA, jitter-matched (α = 3)"; Section S-II-B).

SNSA scales the measurement noise as R = α·e^(1−c)·R0 (Eq. 3 of the SNSA paper).
With α = 1 (variant snsa_a1 of ablation_owned_controls) it lowers RJ by only
1.93%, far less than GlideMOT's 7.55%, so lag and accuracy of the two would not
be compared at the same jitter. This script selects the α whose RJ is closest
to GlideMOT's:

  1. run the host (base) and GlideMOT at its gains (work_point);
     the target is the RJ of work_point
  2. run SNSA at every α of ALPHAS = (1, 1.5, 2, 3, 4)
  3. select the α with the smallest |RJ − target|, the smaller α on a tie.
     Lag and tracking accuracy are not used. If the relative difference is
     larger than --tol (0.05%), no α of the grid matches and the script stops.

On the cached detections of this repository α = 3 is selected, with a relative
difference of 0.0167%. The protocol of the original run also allowed up to four
secant steps between grid points; they were not needed, because α = 3 already
met the tolerance, so they are not part of this script.

For the same sequences and IoU threshold, base and work_point must match the
RJ of base and tri1 in main_bytetrack_mot17_owned. The first compatible
stability.json in runs/, expected/ or results/runs/ supplies the reference.

Output: runs/control_snsa_matched_mot17/stability.json. The selected variant is
marked "matched": true, and the "selection" block records the target, the
selected α and the relative difference.

Usage
-----
  python experiments/control_snsa_matched.py
  python tools/eval_hota.py --tag control_snsa_matched_mot17 --half-val --dataset mot17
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
from glidemot.paths import REPO_ROOT, RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import prior_variants, reusable_tracks  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

TAG = "control_snsa_matched_mot17"
REF_NAME = "main_bytetrack_mot17_owned"
ALPHAS = (1.0, 1.5, 2.0, 3.0, 4.0)


def variant_name(alpha: float) -> str:
    return f"snsa_a{alpha:g}"


def select_matched(rj_by_alpha: dict, target: float, tol: float) -> dict:
    """Pick the α whose RJ is closest to target (the smaller α on a tie); only RJ is used.

    rj_by_alpha maps α to the overall RJ of SNSA at that α. "matched" is True when the
    relative difference |RJ − target| / target is at most tol.
    """
    if not rj_by_alpha:
        raise ValueError("no α was evaluated")
    alpha = min(rj_by_alpha, key=lambda a: (abs(rj_by_alpha[a] - target), a))
    rj = rj_by_alpha[alpha]
    diff = abs(rj - target) / target
    return {"variant": variant_name(alpha), "alpha": float(alpha), "target_rj": float(target), "rj": float(rj),
            "relative_difference": float(diff), "tol": float(tol), "matched": bool(diff <= tol),
            "selected_by": "RJ only (lag and tracking accuracy are not used)"}


def reference_stability(seqs, iou_thr: float) -> tuple[Path | None, dict]:
    """A partial or differently scored run must not mask a compatible reference."""
    for root in (RUNS_ROOT, REPO_ROOT / "expected", REPO_ROOT / "results" / "runs"):
        path = root / REF_NAME / "stability.json"
        if not path.is_file():
            continue
        # A published reference only needs the two RJ rows, not a resumable run.
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cfg, variants = data["config"], data["variants"]
            if cfg["iou_thr"] != iou_thr or sorted(cfg["seqs"]) != sorted(seqs):
                continue
            rows = (variants["base"], variants["tri1"])
            if all(isinstance(row["overall"]["RJ_mean"], (int, float))
                   and ("per_seq" not in row or set(row["per_seq"]) == set(seqs)) for row in rows):
                return path, variants
        except (KeyError, TypeError, ValueError):
            continue
    return None, {}


def main() -> None:
    # Imports that need boxmot stay here, so that select_matched can be tested without it.
    from glidemot import lag_metric as lm
    from glidemot import mot17_io as io
    from glidemot import stability_mot as sm
    from experiments._shared.bytetrack import mot17
    from experiments._shared import CLUSTER_MODE, TRACKER_KWARGS, WORK_POINT

    ap = argparse.ArgumentParser(description="SNSA at the α whose RJ matches GlideMOT's (Table S1, Section S-II-B)")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--tol", type=float, default=0.0005, help="relative tolerance of the jitter matching (0.05%%)")
    args = ap.parse_args()
    run_dir = RUNS_ROOT / TAG
    run_dir.mkdir(parents=True, exist_ok=True)
    seqs = list(io.FRCNN_TRAIN_SEQS)
    config = {"dataset": "mot17", "seqs": seqs, "iou_thr": args.iou_thr,
              "cluster_mode": CLUSTER_MODE, "work_point": WORK_POINT, "protocol": "half-val",
              "target_rj": "work_point RJ", "alphas": list(ALPHAS)}
    # Tolerance affects selection only, which is repeated even when all tracks are reused.
    results = prior_variants(run_dir, **config, **TRACKER_KWARGS)
    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}
    stab_path = run_dir / "stability.json"
    selection = None

    def save():
        with open(stab_path, "w", encoding="utf-8") as fp:
            json.dump({"config": {**config, "tol": args.tol, **TRACKER_KWARGS},
                       "variants": results, "selection": selection}, fp, indent=2, ensure_ascii=False)

    def run(name, kw, proxy, note=""):
        if reusable_tracks(run_dir, name, results, seqs):
            return results[name]
        r_logs = []
        for seq in seqs:
            r_logs += mot17.run_sequence(seq, run_dir / name / f"{seq}.txt", kw, proxy, is_pakf=False)
        preds = {s: io.read_mot_results(run_dir / name / f"{s}.txt") for s in seqs}
        per_seq = {s: sm.evaluate_sequence(preds[s], gts[s], args.iou_thr) for s in seqs}
        overall = sm.aggregate(per_seq)
        lag = lm.aggregate_lag({s: lm.sequence_lag(preds[s], gts[s], args.iou_thr) for s in seqs})
        r = np.asarray(r_logs, dtype=float)
        results[name] = {"note": note, "kwargs": kw, "proxy": proxy, "r_scale_mean": float(r.mean()) if len(r) else 1.0,
                         "r_scale_median": float(np.median(r)) if len(r) else 1.0,
                         "per_seq": per_seq, "overall": overall, "lag": lag}
        save()
        print(f"  {name:14s} R̄={results[name]['r_scale_mean']:7.3f}  RJ={overall['RJ_mean']:.4f}  "
              f"Lag={lag['Lag_mean']:+.4f}")
        return results[name]

    print(f"ByteTrack | MOT17 half-val | clusters={CLUSTER_MODE} | gains {WORK_POINT} | α grid {ALPHAS}\n")
    base = run("base", dict(), None, note="host (zero gains)")
    wp = run("work_point", dict(WORK_POINT), "ioi", note="GlideMOT at its gains; its RJ is the target")
    ref_path, ref = reference_stability(seqs, args.iou_thr)
    if ref_path is None:
        print(f'  self-check skipped: no compatible {REF_NAME}/stability.json '
              f'in {RUNS_ROOT}, expected/ or results/runs; '
              'see docs/REPRODUCING.md#reproducing-the-paper')
    else:
        same_b = bool(np.isclose(base["overall"]["RJ_mean"], ref["base"]["overall"]["RJ_mean"], rtol=1e-12, atol=0.0))
        same_w = bool(np.isclose(wp["overall"]["RJ_mean"], ref["tri1"]["overall"]["RJ_mean"], rtol=1e-12, atol=0.0))
        print(f"  self-check against {ref_path}: base RJ {'✅' if same_b else '❌'}; "
              f"work_point RJ == tri1 {'✅' if same_w else '❌'}")
        if not (same_b and same_w):
            raise SystemExit("GlideMOT's own behaviour has changed; fix that before matching SNSA to it")
    base_rj, target = base["overall"]["RJ_mean"], wp["overall"]["RJ_mean"]

    for alpha in ALPHAS:
        run(variant_name(alpha), dict(r_mode="snsa", snsa_alpha=alpha), None,
            note=f"SNSA, R = α·e^(1−c)·R0, α={alpha:g}")
    selection = select_matched({a: results[variant_name(a)]["overall"]["RJ_mean"] for a in ALPHAS}, target, args.tol)
    for alpha in ALPHAS:
        results[variant_name(alpha)].pop("matched", None)
    if selection["matched"]:
        results[selection["variant"]]["matched"] = True
    save()

    print(f"\n  {'variant':14s} {'R̄':>7s} {'RJ':>8s} {'ΔRJ%':>8s} {'Δlag':>8s}")
    for name, v in results.items():
        rj = v["overall"]["RJ_mean"]
        mark = "  <- selected" if name == selection["variant"] else ""
        print(f"  {name:14s} {v['r_scale_mean']:7.3f} {rj:8.4f} {(1 - rj / base_rj) * 100:+8.2f} "
              f"{v['lag']['Lag_mean'] - base['lag']['Lag_mean']:+8.4f}{mark}")
    print(f"\n  target RJ {target:.6f}; selected α={selection['alpha']:g}, RJ {selection['rj']:.6f}, "
          f"relative difference {selection['relative_difference'] * 100:.4f}% (tolerance {args.tol * 100:.2f}%)")
    print(f"\nwritten: {stab_path}\nnext: python tools/eval_hota.py --tag {TAG} --half-val --dataset mot17")
    if not selection["matched"]:
        raise SystemExit("no α of the grid matches GlideMOT's RJ within the tolerance")


if __name__ == "__main__":
    main()
