# -*- coding: utf-8 -*-
"""Controls on ByteTrack: transplanted R rules (NSA, AMN) and output-side smoothers (EMA, One Euro).

Table III: the NSA and AMN rows of (b), and the EMA row of (a) at the
jitter-matched alpha (0.767 on MOT17, 0.777 on MOT20). The One Euro row of (a)
comes from control_oneeuro_beta.

Protocol: the same as the other ByteTrack experiments (YOLOX-X ablation weights,
association on the main pool, half-val frames, shared ByteTrack host parameters).

Variants
--------
  base        GatedByteTrack with zero gains (= host ByteTrack)
  nsa         NSA, R = (1 - c)·R0: PAKF's PA-U rule with beta = 1.0, since 1 - c^1 = 1 - c
  amn         AMN, R = (1 - c)/(1 - o)·R0, o = largest IoU of the track's predicted
              box with the other predicted boxes
  amn_off     AMN switched off; self-check: must be byte-identical to base
  ema_a*      output-side EMA, a sweep of alpha
  oneeuro_c*  output-side One Euro, a sweep of min_cutoff (beta = 0)

The smoothers act on the tracker output and do not feed back into the tracker,
so they are applied to the result files of base, and a sweep costs almost
nothing. They are compared with GlideMOT at the same jitter reduction, not at
values recommended by their authors: with different amounts of smoothing the
accuracy costs are not comparable.

Usage
-----
  python experiments/control_rules_smoothers.py --dataset mot17
  python experiments/control_rules_smoothers.py --dataset mot20
  python tools/eval_hota.py --tag control_rules_smoothers_mot17 --half-val --variants base,nsa,amn,ema_a0767
  python experiments/eval_lag.py --dataset mot17     # Lag of these variants
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import matching_base_rj, prior_variants, reusable_tracks  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import mot17_io                              # noqa: E402
from glidemot import mot20_io                              # noqa: E402
from glidemot import stability_mot as sm                   # noqa: E402
from glidemot.amn_baseline import AMNByteTrack, AMNSTrack  # noqa: E402
from glidemot.boxmot_bridge import reset_track_ids         # noqa: E402
from glidemot.gated_bytetrack import GatedByteTrack        # noqa: E402
from glidemot.output_smoothers import make_smoother        # noqa: E402
from glidemot.pakf_baseline import PAKFByteTrack, PAKFSTrack  # noqa: E402
from experiments._shared import TRACKER_KWARGS  # noqa: E402

# dataset switch: the two io modules have the same functions; only the detection tag and the sequences differ.
# Reference RJ values from the main experiments (MOT17: main_bytetrack_mot17_owned, MOT20: main_bytetrack_mot20_owned);
# The paper baseline is a fallback for the complete split at IoU 0.5 only.
DATASETS = {
    "mot17": dict(io=mot17_io, seqs=mot17_io.FRCNN_TRAIN_SEQS,
                  det_tag="mot17",
                  base_rj=2.7135908915332396, ours_rj=2.5087,
                  ours_drop="−7.55%"),
    "mot20": dict(io=mot20_io, seqs=mot20_io.TRAIN_SEQS,
                  det_tag="mot20",
                  base_rj=1.2337157720330962, ours_rj=1.1103,
                  ours_drop="−10.00%"),
}

io = mot17_io          # rebound by main() from --dataset
BASE_RJ = DATASETS["mot17"]["base_rj"]
OURS_RJ = DATASETS["mot17"]["ours_rj"]
DET_TAG = DATASETS["mot17"]["det_tag"]

# ---- Kalman-filter variants: (name, note, constructor, kwargs) ---------------------------
KF_VARIANTS = [
    ("base", "GatedByteTrack, zero gains (= host ByteTrack)", "gated", dict()),
    ("nsa", "NSA: R=(1-c)·R₀ (PAKF PA-U with beta=1.0)", "pakf",
     dict(enable_u=True, enable_p=False, beta=1.0)),
    ("amn", "AMN: R=(1-c)/(1-o)·R₀", "amn", dict(enable=True)),
    ("amn_off", "AMN off (self-check: must equal base byte for byte)", "amn",
     dict(enable=False)),
]

# ---- output-side smoothers: (name, note, kind, kwargs) -----------------------------------
# sweep target: the RJ of GlideMOT, so that accuracy is compared at the same jitter
SMOOTH_VARIANTS = [
    ("ema_a09", "EMA alpha=0.9", "ema", dict(alpha=0.9)),
    ("ema_a08", "EMA alpha=0.8", "ema", dict(alpha=0.8)),
    # alpha 0.78 / 0.77 / 0.76 refine the sweep between alpha 0.8 (6.59% drop on MOT17) and 0.7 (9.44%),
    # between which GlideMOT's drop lies
    ("ema_a078", "EMA alpha=0.78", "ema", dict(alpha=0.78)),
    # jitter-matched to GlideMOT: alpha 0.767 on MOT17 (target 7.55%), 0.777 on MOT20 (target 10.00%);
    # interpolated between neighbouring grid points and checked after the run
    ("ema_a0777", "EMA alpha=0.777 (MOT20, jitter-matched to GlideMOT)", "ema", dict(alpha=0.777)),
    ("ema_a077", "EMA alpha=0.77", "ema", dict(alpha=0.77)),
    ("ema_a0767", "EMA alpha=0.767 (MOT17, jitter-matched to GlideMOT)", "ema", dict(alpha=0.767)),
    ("ema_a076", "EMA alpha=0.76", "ema", dict(alpha=0.76)),
    ("ema_a07", "EMA alpha=0.7", "ema", dict(alpha=0.7)),
    ("ema_a06", "EMA alpha=0.6", "ema", dict(alpha=0.6)),
    ("ema_a05", "EMA alpha=0.5", "ema", dict(alpha=0.5)),
    # a larger min_cutoff smooths less; min_cutoff 5.0 already reduces jitter by 13.44% on MOT17, more than GlideMOT,
    # so 8 / 10 / 12 extend the sweep upwards
    # (the jitter-matched One Euro of Table III, with beta > 0, is in control_oneeuro_beta)
    ("oneeuro_c120", "One Euro min_cutoff=12.0", "oneeuro",
     dict(min_cutoff=12.0, beta=0.0)),
    ("oneeuro_c100", "One Euro min_cutoff=10.0", "oneeuro",
     dict(min_cutoff=10.0, beta=0.0)),
    ("oneeuro_c80", "One Euro min_cutoff=8.0", "oneeuro",
     dict(min_cutoff=8.0, beta=0.0)),
    ("oneeuro_c50", "One Euro min_cutoff=5.0", "oneeuro",
     dict(min_cutoff=5.0, beta=0.0)),
    ("oneeuro_c30", "One Euro min_cutoff=3.0", "oneeuro",
     dict(min_cutoff=3.0, beta=0.0)),
    ("oneeuro_c20", "One Euro min_cutoff=2.0", "oneeuro",
     dict(min_cutoff=2.0, beta=0.0)),
    ("oneeuro_c15", "One Euro min_cutoff=1.5", "oneeuro",
     dict(min_cutoff=1.5, beta=0.0)),
    ("oneeuro_c10", "One Euro min_cutoff=1.0", "oneeuro",
     dict(min_cutoff=1.0, beta=0.0)),
]


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def run_kf_sequence(seq: str, out_path: Path, ctor: str, kwargs: dict) -> dict:
    """Run one sequence (half-val frames) with a Kalman-filter variant, write the result file
    and return the variant's diagnostics."""
    info = io.read_seqinfo(seq)
    lo, hi = io.half_val_range(seq)
    dets_by_frame = io.load_yolox_detections(seq, variant="main",
                                             frame_range=(lo, hi))
    dummy_img = np.zeros((info["height"], info["width"], 3), dtype=np.uint8)

    reset_track_ids()
    tracker_kwargs = dict(TRACKER_KWARGS)
    tracker_kwargs.update(kwargs)

    if ctor == "gated":
        tracker = GatedByteTrack(frame_rate=info["fps"], **tracker_kwargs)
    elif ctor == "pakf":
        tracker = PAKFByteTrack(frame_rate=info["fps"], **tracker_kwargs)
    elif ctor == "amn":
        tracker = AMNByteTrack(frame_rate=info["fps"], **tracker_kwargs)
    else:
        raise KeyError(f"unknown constructor {ctor!r}")

    rows = []
    for f in range(lo, hi + 1):
        dets = dets_by_frame.get(f, np.zeros((0, 6), dtype=np.float64))
        if ctor == "gated":
            # zero gains do not use the dispersion, but a zero array is still set every frame:
            # otherwise the previous frame's array would be reused,
            # which the length check cannot catch when the counts agree
            tracker.set_dispersion(np.zeros(len(dets)))
        out = tracker.update(dets, dummy_img)
        if out is None or len(out) == 0:
            continue
        for row in out:                     # x1,y1,x2,y2,id,conf,cls,det_ind
            rows.append([f, row[4], row[0], row[1], row[2], row[3], row[5]])
    io.write_mot_results(out_path, rows)

    if ctor == "pakf":
        r = np.asarray(PAKFSTrack.r_scale_log, dtype=float)
        return {"r_scale_mean": float(r.mean()) if len(r) else float("nan"),
                "r_scale_median": float(np.median(r)) if len(r) else float("nan"),
                "n_kf_updates": int(len(r)),
                "r_floor_hits": int(PAKFSTrack.r_floor_hits)}
    if ctor == "amn":
        r = np.asarray(AMNSTrack.r_scale_log, dtype=float)
        return {"r_scale_mean": float(r.mean()) if len(r) else float("nan"),
                "r_scale_median": float(np.median(r)) if len(r) else float("nan"),
                "n_kf_updates": int(len(r)),
                "cap_hits": int(AMNSTrack.cap_hits),
                "r_floor_hits": int(AMNSTrack.floor_hits)}
    return {"n_kf_updates": 0}


def smooth_sequence(seq: str, src_path: Path, out_path: Path,
                    kind: str, kwargs: dict) -> None:
    """Apply a smoother to the output of base and write it as a new MOT result file.

    The smoother does not feed back into the tracker, so applying it to the result
    file is the same as running it online. The fps is read per sequence (MOT17-05
    has 14 fps, not 30); One Euro's dt depends on it.
    """
    info = io.read_seqinfo(seq)
    pred = io.read_mot_results(src_path)
    smoother = make_smoother(kind, fps=float(info["fps"]), **kwargs)

    rows = []
    for f in sorted(pred.keys()):
        for tid in sorted(pred[f].keys()):
            box = smoother.smooth(f, int(tid), pred[f][tid])
            rows.append([f, tid, box[0], box[1], box[2], box[3], 1.0])
    io.write_mot_results(out_path, rows)


def evaluate(run_dir: Path, name: str, seqs: list, iou_thr: float) -> dict:
    per_seq = {}
    for seq in seqs:
        lo, hi = io.half_val_range(seq)
        per_seq[seq] = sm.evaluate_sequence(
            io.read_mot_results(run_dir / name / f"{seq}.txt"),
            io.load_gt(seq, frame_range=(lo, hi)), iou_thr)
    return {"per_seq": per_seq, "overall": sm.aggregate(per_seq)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="mot17",
                    choices=sorted(DATASETS))
    ap.add_argument("--seqs", type=str, default="")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()

    # the two io modules have the same functions; the detection tag comes from their defaults
    global io, BASE_RJ, OURS_RJ, DET_TAG
    cfg = DATASETS[args.dataset]
    io = cfg["io"]
    BASE_RJ, OURS_RJ, DET_TAG = cfg["base_rj"], cfg["ours_rj"], cfg["det_tag"]

    seqs = ([s.strip() for s in args.seqs.split(",") if s.strip()]
            or list(cfg["seqs"]))
    tag = args.tag or f"control_rules_smoothers_{args.dataset}"
    picked = {v.strip() for v in args.only.split(",") if v.strip()}

    kf_vars = [v for v in KF_VARIANTS if not picked or v[0] in picked]
    sm_vars = [v for v in SMOOTH_VARIANTS if not picked or v[0] in picked]

    run_dir = RUNS_ROOT / tag
    if not (kf_vars or sm_vars):
        raise SystemExit("no variant selected")
    merged = prior_variants(run_dir, seqs, args.iou_thr, dataset=args.dataset, host=None,
                            detections=DET_TAG, protocol="half-val")
    run_dir.mkdir(parents=True, exist_ok=True)
    # the smoother variants need the result files of base, also when base is filtered out by --only;
    # base is deterministic, so it is not rerun when all its result files exist (a MOT20 run takes over ten minutes).
    paper_split = set(seqs) == set(cfg["seqs"]) and args.iou_thr == 0.5
    need_base = ((sm_vars or not paper_split) and not any(v[0] == "base" for v in kf_vars)
                 and not reusable_tracks(run_dir, "base", merged, seqs))
    if need_base:
        kf_vars = [v for v in KF_VARIANTS if v[0] == "base"] + kf_vars
    print(f"dataset={args.dataset} | detections={DET_TAG} | association=main | "
          f"frames=half-val | {len(seqs)} sequences")
    if paper_split:
        print(f"paper reference: host ByteTrack RJ={BASE_RJ:.4f}, GlideMOT (tri1) RJ={OURS_RJ:.4f}"
              f" ({cfg['ours_drop']})\n")

    results = {}
    base_hashes = {}
    if not any(v[0] == "base" for v in kf_vars):
        base_rj = matching_base_rj(merged, seqs, args.iou_thr, cfg["seqs"], BASE_RJ)

    # ---------------------------------------------------------------- Kalman-filter variants
    for name, note, ctor, kw in kf_vars:
        diag: dict = {}
        per_seq_diag: dict = {}
        for seq in seqs:
            d = run_kf_sequence(seq, run_dir / name / f"{seq}.txt", ctor, kw)
            per_seq_diag[seq] = d
            for k, v in d.items():
                # counts are summed; means and medians must not be overwritten sequence by sequence: the r_scale_log
                # of each baseline is a class variable cleared at the start of every sequence (pakf_baseline.py,
                # amn_baseline.py), so overwriting would keep the value of the last sequence only.
                if k.endswith(("hits", "updates")):
                    diag[k] = diag.get(k, 0) + v
        n_upd = np.asarray([per_seq_diag[s].get("n_kf_updates", 0)
                            for s in seqs], dtype=float)
        for k in ("r_scale_mean", "r_scale_median", "q_scale_mean"):
            vals = np.asarray([per_seq_diag[s].get(k, np.nan) for s in seqs],
                              dtype=float)
            ok = np.isfinite(vals) & (n_upd > 0)
            if not ok.any():
                continue
            # micro-average (weighted by the number of KF updates): join the logs of all sequences,
            # then take the statistic
            diag[k] = float(np.average(vals[ok], weights=n_upd[ok]))
            diag[f"{k}_per_seq"] = {s: float(per_seq_diag[s][k])
                                    for s in seqs if k in per_seq_diag[s]}
        ev = evaluate(run_dir, name, seqs, args.iou_thr)
        rj = ev["overall"]["RJ_mean"]
        hashes = {s: _md5(run_dir / name / f"{s}.txt") for s in seqs}
        if name == "base":
            base_hashes = hashes
            base_rj = matching_base_rj({"base": ev}, seqs, args.iou_thr, cfg["seqs"], BASE_RJ)
        results[name] = {"note": note, "kind": "kf", "kwargs": kw, **diag,
                         "rj_drop_pct": float((1.0 - rj / base_rj) * 100.0),
                         "md5": hashes, **ev}
        line = (f"  [{name:12s}] RJ={rj:.4f} "
                f"jitter drop={results[name]['rj_drop_pct']:+6.2f}% "
                f"Cov={ev['overall']['Coverage']*100:.2f}%")
        if "r_scale_mean" in diag:
            line += f" mean r={diag['r_scale_mean']:.4f}"
        print(line)
        if diag.get("cap_hits"):
            print(f"                 ⚠ R hit the cap {diag['cap_hits']} times (state this when reporting)")
        if diag.get("r_floor_hits"):
            print(f"                 ⚠ R hit the floor {diag['r_floor_hits']} times (state this when reporting)")

    # self-check: amn_off must be byte-identical to base
    if "amn_off" in results and base_hashes:
        same = results["amn_off"]["md5"] == base_hashes
        print(f"\n  self-check, amn_off == base byte for byte: {'✅ pass' if same else '❌ differs'}")
        results["amn_off"]["byte_identical_to_base"] = bool(same)
        if not same:
            raise SystemExit("amn_off differs from base: the AMN integration is wrong, stopping")

    # ------------------------------------------------------------ output-side smoothers
    if sm_vars:
        print()
    for name, note, kind, kw in sm_vars:
        for seq in seqs:
            smooth_sequence(seq, run_dir / "base" / f"{seq}.txt",
                            run_dir / name / f"{seq}.txt", kind, kw)
        ev = evaluate(run_dir, name, seqs, args.iou_thr)
        rj = ev["overall"]["RJ_mean"]
        results[name] = {"note": note, "kind": "smoother", "kwargs": kw,
                         "rj_drop_pct": float((1.0 - rj / base_rj) * 100.0),
                         **ev}
        print(f"  [{name:12s}] RJ={rj:.4f} "
              f"jitter drop={results[name]['rj_drop_pct']:+6.2f}% "
              f"Cov={ev['overall']['Coverage']*100:.2f}%")

    # ---------------------------------------------------------------- write the summary
    stab_path = run_dir / "stability.json"
    merged.update(results)
    for row in merged.values():
        row["rj_drop_pct"] = (1.0 - row["overall"]["RJ_mean"] / base_rj) * 100.0
    with open(stab_path, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"seqs": seqs, "iou_thr": args.iou_thr,
                              "dataset": args.dataset,
                              "detections": DET_TAG,
                              "association_detection_pool":
                                  "main(conf>=0.10,NMS=0.70)",
                              "base_rj": base_rj, "ours_rj": OURS_RJ if paper_split else None,
                              "protocol": "half-val", **TRACKER_KWARGS},
                   "variants": merged}, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {stab_path}")
    print(f"next: python tools/eval_hota.py --tag {tag} --dataset {args.dataset} --half-val "
          f"--variants {','.join(results)}")


if __name__ == "__main__":
    main()
