# -*- coding: utf-8 -*-
"""ByteTrack on MOT17 half-val: the host, GlideMOT, and the leave-one-signal-out ablation.

Variants
--------
  base      host ByteTrack (all gains 0)
  tri1      GlideMOT, all three signals (the paper's gains)       Table II, ByteTrack / MOT17
  no_disp   without ① (② + ③)                                     Table V
  no_nsa    without ② (① + ③)                                     Table V
  no_crowd  without ③ (① + ②)                                     Table V

The ablation variants are matched by jitter reduction, not by gains: their
gains are set so that their RJ equals that of `tri1` (within ±0.1%), and the
accuracy is then compared at the same jitter.

Usage
-----
  python experiments/main_bytetrack_mot17.py
  python tools/eval_hota.py --tag main_bytetrack_mot17_owned --half-val
  # extra variants for a gain sweep:
  python experiments/main_bytetrack_mot17.py --only base,t1 --extra "t1@ioi:disp_gain=2.0,ovl_gain=1.4"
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
from glidemot.run_inputs import matching_base_rj, prior_variants  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import mot17_io as io                        # noqa: E402
from glidemot import stability_mot as sm                   # noqa: E402
from experiments._shared import TRACKER_KWARGS, WORK_POINT  # noqa: E402
from experiments._shared.bytetrack import run_mot17 as run_sequence  # noqa: E402

# RJ of tri1 (target of the jitter matching) and of the host, MOT17 half-val
TARGET_RJ = 2.5087
BASE_RJ = 2.7135908915332396

# (variant name, note, kwargs, overlap proxy)
VARIANTS = [
    ("base",     "host ByteTrack",      dict(), None),
    ("tri1",     "①+②+③ (GlideMOT)",     dict(WORK_POINT), "ioi"),
    # gains of the ablation variants, matched to the RJ of tri1 (2.5087):
    # no_disp 2.5083 (−0.02%), no_nsa 2.5089 (+0.01%), no_crowd 2.5092 (+0.02%)
    ("no_disp",  "without ① = ②+③",          dict(ovl_gain=2.2, r_gain=3.0), "ioi"),
    ("no_nsa",   "without ② = ①+③",          dict(disp_gain=6.4, ovl_gain=2.9), "ioi"),
    ("no_crowd", "without ③ = ①+②",          dict(disp_gain=6.4, r_gain=6.3), None),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=str, default=",".join(io.FRCNN_TRAIN_SEQS))
    ap.add_argument("--tag", type=str, default="main_bytetrack_mot17_owned",
                    help="output folder under runs/")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--extra", type=str, default="",
                    help="name@proxy:key=val,... (proxy: ioi or iou); omit @proxy when unused")
    args = ap.parse_args()

    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    variants = list(VARIANTS)
    for spec in (s for s in args.extra.split(";") if s.strip()):
        head, kvs = spec.split(":")
        name, _, proxy = head.partition("@")
        kw = {k.strip(): float(v) for k, v in
              (kv.split("=") for kv in kvs.split(","))}
        proxy = proxy.strip() or None
        if proxy not in (None, "iou", "ioi"):
            raise SystemExit(f"unknown proxy '{proxy}'; use iou or ioi, or leave it empty")
        if kw.get("ovl_gain", 0.0) > 0.0 and proxy is None:
            raise SystemExit("ovl_gain > 0 needs @iou or @ioi")
        variants.append((name.strip(), "sweep", kw, proxy))

    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    if picked:
        variants = [v for v in variants if v[0] in picked]
    names = [v[0] for v in variants]
    if not names:
        raise SystemExit("no variant selected")
    if len(set(names)) != len(names):
        raise SystemExit("variant names must be unique")

    run_dir = RUNS_ROOT / args.tag
    full = io.FRCNN_TRAIN_SEQS
    merged = prior_variants(run_dir, seqs, args.iou_thr, detections="mot17", protocol="half-val",
                            dataset=None, cluster_mode=None, dispersion_detection_pool="loose(conf>=0.01,NMS=0.95)")
    paper_split = set(seqs) == set(full) and args.iou_thr == 0.5
    if "base" not in names:
        matching_base_rj(merged, seqs, args.iou_thr, full, BASE_RJ)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"detections=YOLOX-X | association=main | frames=half-val | {len(seqs)} sequences | "
          f"{len(variants)} variants | gains {WORK_POINT}\n")

    for name, note, kw, proxy in variants:
        r_logs = []
        for seq in seqs:
            a, _, _ = run_sequence(seq, run_dir / name / f"{seq}.txt",
                                   kw, proxy)
            if not a:
                raise RuntimeError(f"{name}/{seq}: empty Kalman update log")
            r_logs += a
        per_seq = {}
        for seq in seqs:
            lo, hi = io.half_val_range(seq)
            per_seq[seq] = sm.evaluate_sequence(
                io.read_mot_results(run_dir / name / f"{seq}.txt"),
                io.load_gt(seq, frame_range=(lo, hi)), args.iou_thr)
        overall = sm.aggregate(per_seq)
        rj = overall["RJ_mean"]
        merged[name] = {
            "note": note, "kwargs": kw, "proxy": proxy,
            "r_scale_mean": float(np.mean(r_logs)),
            "per_seq": per_seq, "overall": overall,
        }
        base_rj = matching_base_rj(merged, seqs, args.iou_thr, full, BASE_RJ)
        print(f"  [{name:10s}] RJ={rj:.4f} drop={(1.0 - rj / base_rj) * 100:5.2f}% "
              f"mean R scale={merged[name]['r_scale_mean']:.3f} Cov={overall['Coverage']*100:.2f}%")

    # merge with earlier results: variants can be added in several runs (e.g. a sweep)
    # without overwriting the ones already computed
    stab_path = run_dir / "stability.json"
    target = TARGET_RJ if paper_split else merged.get("tri1", {}).get("overall", {}).get("RJ_mean")
    for row in merged.values():
        rj = row["overall"]["RJ_mean"]
        row["rj_drop_pct"] = (1.0 - rj / base_rj) * 100.0
        row["gap_to_target_pct"] = (rj / target - 1.0) * 100.0 if target else None
    with open(stab_path, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"seqs": seqs, "iou_thr": args.iou_thr,
                              "detections": "mot17",
                              "association_detection_pool": "main(conf>=0.10,NMS=0.70)",
                              "dispersion_detection_pool": "loose(conf>=0.01,NMS=0.95)",
                              "target_rj": target, "base_rj": base_rj,
                              "protocol": "half-val", **TRACKER_KWARGS},
                   "variants": merged}, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {stab_path}")
    print(f"next: python tools/eval_hota.py --tag {args.tag} --half-val "
          f"--variants {','.join(names)}")


if __name__ == "__main__":
    main()
