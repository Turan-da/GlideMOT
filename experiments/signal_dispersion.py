# -*- coding: utf-8 -*-
"""Signal ① alone on ByteTrack: dispersion-scaled R, λ sweep (MOT17 half-val).

    R = R_ByteTrack · (1 + λ·s),    s = d / (0.05·h_pred)

The dispersion d comes from the loose detection pool (conf >= 0.01, NMS 0.95),
which is used only for this signal; association uses the main pool, the same
input as for every other method. The variant `base` (all gains 0) is the host
ByteTrack.

The sweep supplies dispersion for every variant. Zero-gain controls skip
the dispersion term and leave its diagnostic log empty.

Usage
-----
  python experiments/signal_dispersion.py
  python tools/eval_hota.py --tag signal_dispersion --half-val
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
from glidemot import mot17_io as io, stability_mot as sm  # noqa: E402
from experiments._shared import CLUSTER_MODE, TRACKER_KWARGS, WORK_POINT  # noqa: E402, F401
from experiments._shared.bytetrack import mot17, run_mot17  # noqa: E402

VARIANTS = [
    ("base",      "host",  dict()),
    ("k8",        "sig. ②", dict(r_gain=8.0)),        # reference point for signal ② alone
    ("disp_l1",   "sig. ①", dict(disp_gain=1.0)),
    ("disp_l2",   "sig. ①", dict(disp_gain=2.0)),
    ("disp_l4",   "sig. ①", dict(disp_gain=4.0)),
    ("disp_l8",   "sig. ①", dict(disp_gain=8.0)),
    ("disp_l16",  "sig. ①", dict(disp_gain=16.0)),
]

dispersion_of = mot17.dispersion_of


def run_sequence(seq: str, out_path: Path, kwargs: dict) -> tuple:
    """Collect the R and dispersion logs for every setting in this sweep."""
    scales, dispersion, _ = run_mot17(seq, out_path, kwargs, None, collect_dispersion=True)
    return scales, dispersion


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=str, default=",".join(io.FRCNN_TRAIN_SEQS))
    ap.add_argument("--tag", type=str, default="signal_dispersion")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--extra", type=str, default="",
                    help="extra variants: name:key=val,key=val[;...], "
                         "where key is a keyword argument of GatedByteTrack")
    args = ap.parse_args()

    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    variants = list(VARIANTS)
    for spec in (s for s in args.extra.split(";") if s.strip()):
        name, kvs = spec.split(":")
        kw = {}
        for kv in kvs.split(","):
            k, v = kv.split("=")
            kw[k.strip()] = float(v)
        variants.append((name.strip(), "extra", kw))
    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    if picked:
        variants = [v for v in variants if v[0] in picked]
    if not variants or len({v[0] for v in variants}) != len(variants):
        ap.error("Select at least one variant and use distinct names.")
    run_dir = RUNS_ROOT / args.tag
    settings = {
        "detections": "mot17", "cluster_pool": "loose", "cluster_mode": CLUSTER_MODE,
        "protocol": "half-val", **TRACKER_KWARGS,
    }
    merged = prior_variants(run_dir, seqs, args.iou_thr, **settings)
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"detections=YOLOX-X | association=main | cluster pool=loose({CLUSTER_MODE}) | "
          f"frames=half-val | {len(seqs)} sequences | {len(variants)} variants")

    results = {}
    for name, group, kw in variants:
        r_logs, s_logs = [], []
        for seq in seqs:
            a, b = run_sequence(seq, run_dir / name / f"{seq}.txt", kw)
            r_logs += a
            s_logs += b
        per_seq = {}
        for seq in seqs:
            lo, hi = io.half_val_range(seq)
            per_seq[seq] = sm.evaluate_sequence(
                io.read_mot_results(run_dir / name / f"{seq}.txt"),
                io.load_gt(seq, frame_range=(lo, hi)), args.iou_thr)
        r = np.asarray(r_logs) if r_logs else np.ones(1)
        s = np.asarray(s_logs) if s_logs else np.zeros(1)
        results[name] = {
            "group": group, "kwargs": kw,
            "r_scale_mean": float(r.mean()),
            "r_scale_p95": float(np.percentile(r, 95)),
            "n_kf_updates": int(len(r_logs)),
            # s is only logged for updates with a cluster, so its own length gives the share
            "s_frac": float(len(s_logs) / max(len(r_logs), 1)),
            "s_mean": float(s.mean()) if s_logs else 0.0,
            "s_p95": float(np.percentile(s, 95)) if s_logs else 0.0,
            "per_seq": per_seq, "overall": sm.aggregate(per_seq),
        }
        o = results[name]["overall"]
        print(f"  [{name:10s}] mean R scale={r.mean():6.3f} with dispersion={results[name]['s_frac']*100:5.1f}% "
              f"mean s={results[name]['s_mean']:.3f} RJ={o['RJ_mean']:.4f} "
              f"Cov={o['Coverage']*100:.2f}%")

    stab_path = run_dir / "stability.json"
    merged.update(results)
    with open(stab_path, "w", encoding="utf-8") as fp:
        json.dump({"config": {"seqs": seqs, "iou_thr": args.iou_thr, **settings},
                   "variants": merged}, fp, indent=2, ensure_ascii=False)

    order = [n for n, _, _ in VARIANTS if n in merged]
    order += [n for n in merged if n not in order]
    base = merged.get("base", {}).get("overall")
    print("\n" + "=" * 100)
    print("  Signal ①: dispersion-scaled R   |  YOLOX-X, MOT17 half-val")
    print("  " + "-" * 96)
    print(f"  {'variant':<11s} {'group':<7s} {'R scale':>8s} {'disp%':>7s} {'mean s':>7s} "
          f"{'s p95':>7s} {'mean RJ':>9s} {'ΔRJ':>9s} {'coverage':>8s} {'tracks':>7s}")
    print("  " + "-" * 96)
    for name in order:
        r = merged[name]
        o = r["overall"]
        d = ("—" if base is None or name == "base"
             else f"{(o['RJ_mean']/base['RJ_mean']-1)*100:+.1f}%")
        print(f"  {name:<11s} {r['group']:<7s} {r['r_scale_mean']:>8.3f} "
              f"{r['s_frac']*100:>6.1f}% {r['s_mean']:>7.3f} {r['s_p95']:>7.3f} "
              f"{o['RJ_mean']:>9.4f} {d:>9s} {o['Coverage']*100:>7.2f}% "
              f"{int(o['n_tracks']):>7d}")
    print("  " + "-" * 96)
    print("  RJ and coverage above; HOTA / IDF1 / MOTA / IDSW come from eval_hota.py.")
    print("  'base' is the host ByteTrack (all gains 0).")
    print("  MOT17 half-val with the cached YOLOX-X detections.")
    print("=" * 100)
    print(f"\nwritten: {stab_path}")
    print(f"next: tools/eval_hota.py --tag {args.tag} --half-val")


if __name__ == "__main__":
    main()
