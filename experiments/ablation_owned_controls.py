# -*- coding: utf-8 -*-
"""Further controls on ByteTrack / MOT17 half-val with owned clusters: transplanted R rules,
the decomposition of signal ② and uniform enlargement.

Rule-level transplants (each replaces GlideMOT's rule for R):
  nct             NCT's SG-Kalman, R = exp(−(c−1)²/2) / (√(2π)·σ)·R0 with σ = 3 (Eq. 4 of the NCT paper)
  nct_code        NCT as in its official code, R ×= exp(−(1−c)²)/(2π)
  snsa_a1         SNSA, R = α·e^(1−c)·R0 with α = 1 (Eq. 3; always >= R0)
  snsa_ainv_e     the same with α = 1/e (always <= R0)
  utrack          UTrack-style: R per dimension = variance of the owned cluster in
                  (x, y, a, h); R0 without a cluster; lower bound 1e-3·R0
  maxvar          R = max(R0, Var_cluster) per dimension
  nsa_only_gated  plain NSA, (1−c)·R0 (must match the nsa variant of control_rules_smoothers)
  nsa_x_glide     NSA times GlideMOT's multiplier, R = (1−c)·r·R0
Decomposition of signal ② (① and ③ at GlideMOT's gains; k bisected to GlideMOT's RJ):
  gate_only_k*    ② replaced by 1 + k·IoU
  conf_only_k*    ② replaced by 1 + k·(1−c)
Uniform enlargement:
  flat_*          R multiplied by 1.5, 2, 2.5, 3, 4 or 5 at every update (x2.876: ablation_flat_r)

In the paper: Table S1 (nct, nct_code, snsa_a1, snsa_ainv_e, utrack, maxvar),
Table V (a) (gate_only_k0.469, conf_only_k2) and Table V (b) (flat_3).

base and work_point are run again and must be byte-identical to base and tri1
of main_bytetrack_mot17_owned: the extra rules leave GlideMOT itself unchanged.

Usage
-----
  python experiments/ablation_owned_controls.py
  python tools/eval_hota.py --tag ablation_owned_controls_mot17 --half-val --dataset mot17
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import prior_variants, require_tracks, reusable_tracks  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import dispersion as dsp                          # noqa: E402
from glidemot import lag_metric as lm                           # noqa: E402
from glidemot import mot17_io as io                             # noqa: E402
from glidemot import stability_mot as sm                        # noqa: E402
from experiments._shared import CLUSTER_MODE, TRACKER_KWARGS, WORK_POINT  # noqa: E402
from experiments._shared.bytetrack import mot17  # noqa: E402

TAG = "ablation_owned_controls_mot17"
REF_DIR = RUNS_ROOT / "main_bytetrack_mot17_owned"
FLATS = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
_VAR_CACHE: dict = {}


def cluster_var_of(seq: str) -> dict:
    """Per frame and main detection: population variance of the owned cluster members
    in the measurement space (cx, cy, a = w/h, h); NaN rows where there is no cluster."""
    if seq in _VAR_CACHE:
        return _VAR_CACHE[seq]
    lo, hi = io.half_val_range(seq)
    main = io.load_yolox_detections(seq, variant="main", frame_range=(lo, hi))
    loose = io.load_yolox_detections(seq, variant="loose", frame_range=(lo, hi))
    out = {}
    for f, mb in main.items():
        lb = loose.get(f, np.zeros((0, 6)))
        V = np.full((len(mb), 4), np.nan)
        if len(mb) and len(lb):
            _, _, members = dsp.frame_dispersion(mb[:, :5], lb[:, :5], mode=CLUSTER_MODE, return_members=True)
            for i, mem in enumerate(members):
                if len(mem) >= 2:
                    b = lb[mem, :4]
                    w = b[:, 2] - b[:, 0]
                    h = np.maximum(b[:, 3] - b[:, 1], 1e-6)
                    z = np.stack([0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3]), w / h, h], axis=1)
                    V[i] = np.var(z, axis=0)
        out[f] = V
    _VAR_CACHE[seq] = out
    return out


def run_sequence(seq: str, out_path: Path, kw: dict, proxy: str | None, need_var: bool) -> list:
    variance = cluster_var_of(seq) if need_var else None
    return mot17.run_sequence(seq, out_path, kw, proxy, is_pakf=False, measurement_var=variance)


def md5_dir_equal(a: Path, b: Path, seqs) -> bool:
    return all(hashlib.md5((a / f"{s}.txt").read_bytes()).hexdigest()
               == hashlib.md5((b / f"{s}.txt").read_bytes()).hexdigest()
               for s in seqs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--tol", type=float, default=0.0005, help="relative tolerance of the jitter matching (0.05%%)")
    ap.add_argument("--max-iter", type=int, default=7)
    args = ap.parse_args()
    run_dir = RUNS_ROOT / TAG
    seqs = list(io.FRCNN_TRAIN_SEQS)
    require_tracks(REF_DIR / "base", seqs)
    require_tracks(REF_DIR / "tri1", seqs)
    results = prior_variants(run_dir, seqs, args.iou_thr, dataset="mot17", cluster_mode=CLUSTER_MODE,
                             work_point=WORK_POINT, protocol="half-val", target_rj="work_point RJ", **TRACKER_KWARGS)
    run_dir.mkdir(parents=True, exist_ok=True)
    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}
    stab_path = run_dir / "stability.json"

    def save():
        with open(stab_path, "w", encoding="utf-8") as fp:
            json.dump({"config": {"dataset": "mot17", "seqs": seqs, "iou_thr": args.iou_thr,
                                  "cluster_mode": CLUSTER_MODE, "work_point": WORK_POINT,
                                  "protocol": "half-val", "target_rj": "work_point RJ", **TRACKER_KWARGS},
                       "variants": results}, fp, indent=2, ensure_ascii=False)

    def run(name, kw, proxy, need_var=False, note=""):
        ref = {"base": REF_DIR / "base", "work_point": REF_DIR / "tri1"}.get(name)
        if reusable_tracks(run_dir, name, results, seqs, ref):
            return results[name]
        r_logs = []
        for seq in seqs:
            r_logs += run_sequence(seq, run_dir / name / f"{seq}.txt", kw, proxy, need_var)
        preds = {s: io.read_mot_results(run_dir / name / f"{s}.txt") for s in seqs}
        per_seq = {s: sm.evaluate_sequence(preds[s], gts[s], args.iou_thr) for s in seqs}
        overall = sm.aggregate(per_seq)
        lag = lm.aggregate_lag({s: lm.sequence_lag(preds[s], gts[s], args.iou_thr) for s in seqs})
        r = np.asarray(r_logs, dtype=float)
        results[name] = {"note": note, "kwargs": kw, "proxy": proxy, "r_scale_mean": float(r.mean()) if len(r) else 1.0,
                         "r_scale_median": float(np.median(r)) if len(r) else 1.0,
                         "per_seq": per_seq, "overall": overall, "lag": lag}
        save()
        rj = overall["RJ_mean"]
        print(f"  {name:22s} R̄={results[name]['r_scale_mean']:7.3f}  RJ={rj:.4f}  Lag={lag['Lag_mean']:+.4f}")
        return results[name]

    print(f"ByteTrack | MOT17 half-val | clusters={CLUSTER_MODE} | gains {WORK_POINT}\n")
    base = run("base", dict(), None, note="host (zero gains)")
    wp = run("work_point", dict(WORK_POINT), "ioi", note="GlideMOT at its gains")
    same_b = md5_dir_equal(run_dir / "base", REF_DIR / "base", seqs)
    same_w = md5_dir_equal(run_dir / "work_point", REF_DIR / "tri1", seqs)
    print(f"  self-check, byte for byte: base == main_bytetrack_mot17_owned/base {'✅' if same_b else '❌'}; "
          f"work_point == tri1 {'✅' if same_w else '❌'}")
    if not (same_b and same_w):
        raise SystemExit("GlideMOT's own behaviour has changed; fix that before running the controls")
    results["base"]["byte_identical_to_main_bytetrack_mot17"] = same_b
    results["work_point"]["byte_identical_to_main_bytetrack_mot17_tri1"] = same_w
    save()
    base_rj, target = base["overall"]["RJ_mean"], wp["overall"]["RJ_mean"]

    # ---- rule-level transplants
    run("nct", dict(r_mode="nct", nct_sigma=3.0), None, note="NCT SG-Kalman (Eq. 4, σ=3)")
    run("nct_code", dict(r_mode="nct_code"), None,
        note="NCT as in its official code: std ×= exp(−(1−c)²/2)/√(2π), i.e. R ×= exp(−(1−c)²)/(2π)")
    run("snsa_a1", dict(r_mode="snsa", snsa_alpha=1.0), None, note="SNSA α=1 (always >= 1)")
    run("snsa_ainv_e", dict(r_mode="snsa", snsa_alpha=1.0 / math.e), None, note="SNSA α=1/e (always <= 1)")
    run("utrack", dict(r_mode="utrack"), None, need_var=True,
        note="UTrack-style: R per dimension = cluster variance, R0 without a cluster")
    run("maxvar", dict(r_mode="maxvar"), None, need_var=True, note="R = max(R0, Var) per dimension")

    # ---- NSA (shrinks R) combined with GlideMOT (enlarges R)
    run("nsa_only_gated", dict(r_mode="nsa_x_glide"), None,
        note="self-check: nsa_x_glide with zero gains is plain NSA, (1−c)·R0, "
             "and must match the nsa variant of control_rules_smoothers")
    run("nsa_x_glide", dict(WORK_POINT, r_mode="nsa_x_glide"), "ioi",
        note="NSA x GlideMOT: R = (1−c)·r(①②③)·R0, the three signals at GlideMOT's gains")

    # ---- decomposition of signal ②: k bisected to GlideMOT's jitter
    def balance(mode: str):
        def rj_at(k):
            v = run(f"{mode}_k{k:g}", dict(disp_gain=WORK_POINT["disp_gain"], ovl_gain=WORK_POINT["ovl_gain"],
                                          r_gain=k, r_mode=mode), "ioi", note=f"② → {mode}, k={k:g}")
            return v["overall"]["RJ_mean"]
        lo_k, hi_k = 0.0, 2.0
        rj_hi = rj_at(hi_k)
        while rj_hi > target and hi_k < 64:
            lo_k, hi_k = hi_k, hi_k * 2
            rj_hi = rj_at(hi_k)
        for _ in range(args.max_iter):
            mid = round(0.5 * (lo_k + hi_k), 3)
            rj_mid = rj_at(mid)
            if abs(rj_mid - target) / target <= args.tol:
                break
            if rj_mid > target:
                lo_k = mid
            else:
                hi_k = mid
        best = min((n for n in results if n.startswith(mode + "_k")),
                   key=lambda n: abs(results[n]["overall"]["RJ_mean"] - target))
        results[best]["matched"] = True
        save()
        print(f"  matched point {best}: RJ={results[best]['overall']['RJ_mean']:.4f} (target {target:.4f})")

    balance("gate_only")
    balance("conf_only")

    # ---- uniform enlargement over a range of constants
    for r in FLATS:
        run(f"flat_{r:g}", dict(r_flat=r), None, note="uniform enlargement")

    print(f"\n  {'variant':22s} {'R̄':>7s} {'RJ':>8s} {'ΔRJ%':>8s} {'Δlag':>8s}")
    for name, v in results.items():
        rj = v["overall"]["RJ_mean"]
        print(f"  {name:22s} {v['r_scale_mean']:7.3f} {rj:8.4f} {(1 - rj / base_rj) * 100:+8.2f} "
              f"{v['lag']['Lag_mean'] - base['lag']['Lag_mean']:+8.4f}")
    print(f"\nwritten: {stab_path}\nnext: python tools/eval_hota.py --tag {TAG} --half-val --dataset mot17")


if __name__ == "__main__":
    main()
