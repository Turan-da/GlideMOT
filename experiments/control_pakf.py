# -*- coding: utf-8 -*-
"""ByteTrack on MOT17 half-val with the PAKF noise rules (a control in Table III).

PAKF (Liu et al., Multimedia Systems 2023) adapts the Kalman noise of ByteTrack:
PA-U scales the measurement noise, R = (1 - conf^0.1)·R0, and PA-P scales the
process noise, Q = (1 - IoU^25)·Q0. glidemot/pakf_baseline.py transplants the two
rules into the same ByteTrack, detections, frames and tracker parameters as the
other experiments, so that its jitter is measured in the same way.

With beta = 0.1, 1 - conf^0.1 is far below 1 for the confidences seen here, so
PA-U shrinks R and the output follows the detections more closely. Table III
reports the result (mean R scale 0.022, jitter +23.66% on MOT17).

Variants
--------
  base     both rules off; must be byte-identical to the unmodified ByteTrack
  pakf     PA-U and PA-P, the published rules                 Table III
  pakf_u   PA-U only (R)
  pakf_p   PA-P only (Q)

Usage
-----
  python experiments/control_pakf.py
  python tools/eval_hota.py --tag control_pakf --half-val --variants base,pakf,pakf_u,pakf_p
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
from glidemot.boxmot_bridge import reset_track_ids         # noqa: E402
from glidemot.pakf_baseline import (PAKFByteTrack,         # noqa: E402
                                    PAKFSTrack)
from experiments._shared import TRACKER_KWARGS  # noqa: E402

# Reference values for the full MOT17 half-val split only.
BASE_RJ = 2.7135908915332396
OURS_RJ = 2.5087

VARIANTS = [
    ("base",   "both rules off (self-check: must equal the unmodified ByteTrack byte for byte)",
     dict(enable_u=False, enable_p=False)),
    ("pakf",   "PA-U + PA-P (published rules)",
     dict(enable_u=True,  enable_p=True)),
    ("pakf_u", "PA-U only: R=(1-conf^0.1)·R₀",
     dict(enable_u=True,  enable_p=False)),
    ("pakf_p", "PA-P only: Q=(1-IoU^25)·Q₀",
     dict(enable_u=False, enable_p=True)),
]


def run_sequence(seq: str, out_path: Path, kwargs: dict) -> tuple:
    """Run one sequence (half-val frames), write the result file and return the logged
    R scales, Q scales and R floor hits."""
    info = io.read_seqinfo(seq)
    lo, hi = io.half_val_range(seq)
    dets_by_frame = io.load_yolox_detections(seq, variant="main",
                                             frame_range=(lo, hi))
    dummy_img = np.zeros((info["height"], info["width"], 3), dtype=np.uint8)

    reset_track_ids()
    tracker_kwargs = dict(TRACKER_KWARGS)
    tracker_kwargs.update(kwargs)
    tracker = PAKFByteTrack(frame_rate=info["fps"], **tracker_kwargs)
    rows = []
    for f in range(lo, hi + 1):
        dets = dets_by_frame.get(f, np.zeros((0, 6), dtype=np.float64))
        out = tracker.update(dets, dummy_img)
        if out is None or len(out) == 0:
            continue
        for row in out:                     # x1,y1,x2,y2,id,conf,cls,det_ind
            rows.append([f, row[4], row[0], row[1], row[2], row[3], row[5]])
    io.write_mot_results(out_path, rows)
    return (list(PAKFSTrack.r_scale_log), list(PAKFSTrack.q_scale_log),
            int(PAKFSTrack.r_floor_hits))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=str, default=",".join(io.FRCNN_TRAIN_SEQS))
    ap.add_argument("--tag", type=str, default="control_pakf")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()

    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    variants = list(VARIANTS)
    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    if picked:
        variants = [v for v in variants if v[0] in picked]
    names = [v[0] for v in variants]
    if not names:
        raise SystemExit("no variant selected")

    run_dir = RUNS_ROOT / args.tag
    full = io.FRCNN_TRAIN_SEQS
    paper_split = set(seqs) == set(full) and args.iou_thr == 0.5
    merged = prior_variants(run_dir, seqs, args.iou_thr, detections="mot17", protocol="half-val",
                            dataset=None, dispersion_detection_pool=None, cluster_mode=None)
    if "base" not in names:
        matching_base_rj(merged, seqs, args.iou_thr, full, BASE_RJ)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"detections=YOLOX-X | association=main | frames=half-val | {len(seqs)} sequences | "
          f"{len(variants)} variants")
    if paper_split:
        print(f"paper reference: host ByteTrack RJ={BASE_RJ:.4f}, GlideMOT (tri1) RJ={OURS_RJ:.4f}\n")

    for name, note, kw in variants:
        r_logs, q_logs, floor_hits = [], [], 0
        for seq in seqs:
            a, b, c = run_sequence(seq, run_dir / name / f"{seq}.txt", kw)
            if not a:
                raise RuntimeError(f"{name}/{seq}: empty Kalman update log")
            r_logs += a
            q_logs += b
            floor_hits += c
        per_seq = {}
        for seq in seqs:
            lo, hi = io.half_val_range(seq)
            per_seq[seq] = sm.evaluate_sequence(
                io.read_mot_results(run_dir / name / f"{seq}.txt"),
                io.load_gt(seq, frame_range=(lo, hi)), args.iou_thr)
        overall = sm.aggregate(per_seq)
        rj = overall["RJ_mean"]
        r = np.asarray(r_logs, dtype=float)
        q = np.asarray(q_logs, dtype=float)
        merged[name] = {
            "note": note, "kwargs": kw,
            "r_scale_mean": float(r.mean()),
            "r_scale_median": float(np.median(r)),
            "q_scale_mean": float(q.mean()),
            "r_floor_hits": floor_hits,
            "n_kf_updates": int(len(r_logs)),
            "per_seq": per_seq, "overall": overall,
        }
        base_rj = matching_base_rj(merged, seqs, args.iou_thr, full, BASE_RJ)
        d = merged[name]
        d["rj_drop_pct"] = (1.0 - rj / base_rj) * 100.0
        print(f"  [{name:7s}] RJ={rj:.4f} drop={d['rj_drop_pct']:+6.2f}% "
              f"mean r={d['r_scale_mean']:.4f} median r={d['r_scale_median']:.4f} "
              f"mean q={d['q_scale_mean']:.4f} Cov={overall['Coverage']*100:.2f}%")
        if floor_hits:
            print(f"           ⚠ R hit its floor {floor_hits} times (conf=1.0); report this")

    stab_path = run_dir / "stability.json"
    for row in merged.values():
        row["rj_drop_pct"] = (1.0 - row["overall"]["RJ_mean"] / base_rj) * 100.0
    with open(stab_path, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"seqs": seqs, "iou_thr": args.iou_thr,
                              "detections": "mot17",
                              "association_detection_pool": "main(conf>=0.10,NMS=0.70)",
                              "base_rj": base_rj, "ours_rj": OURS_RJ if paper_split else None,
                              "protocol": "half-val", **TRACKER_KWARGS},
                   "variants": merged}, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {stab_path}")
    print(f"next: python tools/eval_hota.py --tag {args.tag} --half-val "
          f"--variants {','.join(names)}")


if __name__ == "__main__":
    main()
