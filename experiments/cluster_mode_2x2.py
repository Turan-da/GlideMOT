# -*- coding: utf-8 -*-
"""Cluster mode x λ, 2x2 (raw / owned clusters x λ = 1.6 / 6.4) on MOT17 or MOT20, with Lag (Table VI).

μ=1.0 and k=2.2 stay at GlideMOT's values. The 2x2 separates the effect of the
cluster rule (compared at the same λ) from that of λ (compared under the same
cluster rule). Table VI compares raw and owned clusters at λ=6.4; its purity
and cover columns come from cluster_purity.

  base           host ByteTrack
  <mode>_l<λ>    ①+②+③ with cluster mode <mode> in {raw, owned} and λ in {1.6, 6.4}

For each variant: mean R scale, mean s, share of updates with a cluster, RJ and
Lag. HOTA comes from eval_hota.py.

Usage
-----
  python experiments/cluster_mode_2x2.py --dataset mot17
  python experiments/cluster_mode_2x2.py --dataset mot20
  python tools/eval_hota.py --tag cluster_mode_2x2_mot17 --half-val --dataset mot17
  python tools/eval_hota.py --tag cluster_mode_2x2_mot20 --half-val --dataset mot20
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

from glidemot import baseline_proxies as bp                     # noqa: E402
from glidemot import dispersion as dsp                          # noqa: E402
from glidemot import lag_metric as lm                           # noqa: E402
from glidemot import mot17_io as io17                           # noqa: E402
from glidemot import mot20_io as io20                           # noqa: E402
from glidemot import stability_mot as sm                        # noqa: E402
from glidemot.boxmot_bridge import reset_track_ids              # noqa: E402
from glidemot.gated_bytetrack import GatedByteTrack, GatedSTrack  # noqa: E402
from experiments._shared import TRACKER_KWARGS, WORK_POINT  # noqa: E402

MODES = ("raw", "owned")
LAMBDAS = (1.6, 6.4)
_CACHE: dict = {}


def setup(ds: str):
    if ds == "mot17":
        return io17, "mot17", list(io17.FRCNN_TRAIN_SEQS)
    return io20, "mot20", list(io20.TRAIN_SEQS)


def dets_of(io, tag, seq, variant):
    key = ("det", seq, variant)
    if key not in _CACHE:
        _CACHE[key] = io.load_yolox_detections(seq, tag=tag, variant=variant, frame_range=io.half_val_range(seq))
    return _CACHE[key]


def dispersion_of(io, tag, seq, mode):
    key = ("disp", seq, mode)
    if key not in _CACHE:
        main, loose = dets_of(io, tag, seq, "main"), dets_of(io, tag, seq, "loose")
        _CACHE[key] = dsp.sequence_dispersion({f: v[:, :5] for f, v in main.items()},
                                              {f: v[:, :5] for f, v in loose.items()}, mode=mode)
    return _CACHE[key]


def overlap_of(io, tag, seq):
    key = ("ovl", seq)
    if key not in _CACHE:
        _CACHE[key] = {f: bp.frame_proxy(v, "ioi") for f, v in dets_of(io, tag, seq, "main").items()}
    return _CACHE[key]


def run_sequence(io, tag, seq, out_path: Path, kw: dict, mode: str | None):
    info = io.read_seqinfo(seq)
    lo, hi = io.half_val_range(seq)
    dets_by_frame = dets_of(io, tag, seq, "main")
    disp = dispersion_of(io, tag, seq, mode) if mode else None
    ovl = overlap_of(io, tag, seq) if kw.get("ovl_gain", 0) else None
    dummy = np.zeros((info["height"], info["width"], 3), dtype=np.uint8)
    reset_track_ids()
    tk = dict(TRACKER_KWARGS)
    tk.update(kw)
    tracker = GatedByteTrack(frame_rate=info["fps"], **tk)
    rows = []
    for f in range(lo, hi + 1):
        dets = dets_by_frame.get(f, np.zeros((0, 6), dtype=np.float64))
        if disp is not None:
            e = disp.get(f)
            tracker.set_dispersion(e[0] if e is not None else np.zeros(len(dets)))
        if ovl is not None:
            o = ovl.get(f)
            tracker.set_overlap(o if o is not None else np.zeros(len(dets)))
        out = tracker.update(dets, dummy)
        if out is None or len(out) == 0:
            continue
        for row in out:
            rows.append([f, row[4], row[0], row[1], row[2], row[3], row[5]])
    io.write_mot_results(out_path, rows)
    return list(GatedSTrack.r_scale_log), list(GatedSTrack.disp_log)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mot20", choices=["mot17", "mot20"])
    ap.add_argument("--iou-thr", type=float, default=0.5)
    args = ap.parse_args()
    io, tag, seqs = setup(args.dataset)
    run_tag = f"cluster_mode_2x2_{args.dataset}"
    run_dir = RUNS_ROOT / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {"dataset": args.dataset, "seqs": seqs, "iou_thr": args.iou_thr, "detections": tag,
              "fixed": {"ovl_gain": WORK_POINT["ovl_gain"], "r_gain": WORK_POINT["r_gain"], "proxy": "ioi"},
              "modes": list(MODES), "lambdas": list(LAMBDAS), "protocol": "half-val", **TRACKER_KWARGS}
    results = prior_variants(run_dir, **config)
    gts = {s: io.load_gt(s, io.half_val_range(s)) for s in seqs}
    stab_path = run_dir / "stability.json"

    def save():
        with open(stab_path, "w", encoding="utf-8") as fp:
            json.dump({"config": config, "variants": results}, fp, indent=2, ensure_ascii=False)

    def run(name, kw, mode):
        if reusable_tracks(run_dir, name, results, seqs):
            return results[name]
        r_logs, s_logs = [], []
        for seq in seqs:
            a, b = run_sequence(io, tag, seq, run_dir / name / f"{seq}.txt", kw, mode)
            r_logs += a
            s_logs += b
            print(f"    {name} {seq} done", end="\r")
        preds = {s: io.read_mot_results(run_dir / name / f"{s}.txt") for s in seqs}
        per_seq = {s: sm.evaluate_sequence(preds[s], gts[s], args.iou_thr) for s in seqs}
        overall = sm.aggregate(per_seq)
        lag = lm.aggregate_lag({s: lm.sequence_lag(preds[s], gts[s], args.iou_thr) for s in seqs})
        r, s_arr = np.asarray(r_logs, float), np.asarray(s_logs, float)
        results[name] = {"kwargs": kw, "cluster_mode": mode, "r_scale_mean": float(r.mean()) if len(r) else 1.0,
                         "s_mean": float(s_arr.mean()) if len(s_arr) else 0.0,
                         "frac_s_pos": float(len(s_arr) / len(r)) if len(r) else 0.0,
                         "per_seq": per_seq, "overall": overall, "lag": lag}
        save()
        print(f"  {name:12s} R̄={results[name]['r_scale_mean']:6.3f}  RJ={overall['RJ_mean']:.4f}  "
              f"Lag={lag['Lag_mean']:+.4f}   ")
        return results[name]

    print(f"ByteTrack | {args.dataset.upper()} half-val | 2×2: {MODES} × λ{LAMBDAS}, "
          f"μ={WORK_POINT['ovl_gain']} k={WORK_POINT['r_gain']}\n")
    base = run("base", dict(), None)
    for mode in MODES:
        for lam in LAMBDAS:
            run(f"{mode}_l{lam:g}", dict(WORK_POINT, disp_gain=lam), mode)
    base_rj, base_lag = base["overall"]["RJ_mean"], base["lag"]["Lag_mean"]
    print(f"\n  {'variant':12s} {'R̄':>6s} {'mean s':>7s} {'RJ':>8s} {'Δjitter%':>8s} {'Δlag':>8s}")
    for name, v in results.items():
        rj = v["overall"]["RJ_mean"]
        print(f"  {name:12s} {v['r_scale_mean']:6.3f} {v['s_mean']:7.3f} {rj:8.4f} "
              f"{(1 - rj / base_rj) * 100:+8.2f} {v['lag']['Lag_mean'] - base_lag:+8.4f}")
    print(f"\nwritten: {stab_path}\nnext: python tools/eval_hota.py --tag {run_tag} "
          f"--half-val --dataset {args.dataset}")


if __name__ == "__main__":
    main()
