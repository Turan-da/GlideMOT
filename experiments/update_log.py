# -*- coding: utf-8 -*-
"""Detailed log of every KF update, paired with GT: material for the figure that prints r on real frames,
and the training table of control_learned_r.

Purpose
-------
1. Figure of r on real frames: for every frame and track we need the r used in
   that update and where its detection box is, to pick frames and print r on
   the pedestrians.
2. control_learned_r (learned r): needs a training table with the four inputs (s, c, o, IoU)
   of every update and the centre offset of that detection box from GT (the target).

Method
------
`gated_bytetrack.GatedByteTrack(detail_log=True)` turns on a read-only hook; every
`update()` / `re_activate()` appends one row to `GatedSTrack.detail_log`:

    frame, track_id, det_ind, pred_x1..y2, det_x1..y2, conf, s_raw, o_raw, iou, r, reactivated

Two variants are run: `base` (zero-gain host) and `work_point` (three-signal
gains). Both are given the dispersion and overlap arrays: with zero gains these
take no part in the computation (`_disp_scale` / `_ovl_scale` return 1 at once
when the gain is 0), but the hook needs them to record s_raw / o_raw. The saved
tracking results are compared by md5, byte for byte, with base / tri1 of
main_bytetrack_mot17_owned (MOT17) / main_bytetrack_mot20_owned (MOT20): the hook must not change the tracking.

Pairing with GT: in every frame the detection boxes (not the posterior boxes)
are matched to pedestrian GT by Hungarian matching at IoU >= 0.5
(`stability_mot._match_frame`, the same as in the RJ evaluation), which gives

    gt_id, err_px (Euclidean distance from detection centre to GT centre, pixels),
    e2_norm = ((dx² + dy²) / 2) / (0.05 · h_pred)²   (a multiple of the variance of the position term of the host's R₀)

e2_norm is the regression target of control_learned_r (a single-sample observation of how
many times R₀ the calibrated R should be). Unmatched rows have gt_id = -1 and NaN
errors and are dropped in training.

Output
------
  runs/update_log_<ds>/<variant>/<seq>.txt          tracking results (for the md5 self-check)
  runs/update_log_<ds>/<variant>/<seq>_updates.csv  per-update log + GT pairing
  runs/update_log_<ds>/summary.json                 r distribution, match rate, candidate frames for the figure

Usage
-----
  python experiments/update_log.py --dataset mot17
  python experiments/update_log.py --dataset mot20
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import RUNS_ROOT  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import baseline_proxies as bp                     # noqa: E402
from glidemot import dispersion as dsp                          # noqa: E402
from glidemot import stability_mot as sm                        # noqa: E402
from glidemot.boxmot_bridge import reset_track_ids              # noqa: E402
from experiments._shared import CLUSTER_MODE, TRACKER_KWARGS, WORK_POINT  # noqa: E402

COLUMNS = ["frame", "track_id", "det_ind",
           "pred_x1", "pred_y1", "pred_x2", "pred_y2",
           "det_x1", "det_y1", "det_x2", "det_y2",
           "conf", "s_raw", "o_raw", "iou", "r", "reactivated",
           "gt_id", "gt_x1", "gt_y1", "gt_x2", "gt_y2", "err_px", "e2_norm"]

STD_WEIGHT_POSITION = 0.05      # std of the position term of ByteTrack's R₀ = 0.05·h (xyah_kf.py)

_DISP_CACHE: dict = {}
_OVL_CACHE: dict = {}


def dataset_ctx(ds: str):
    if ds == "mot17":
        from glidemot import mot17_io as io
        seqs = list(io.FRCNN_TRAIN_SEQS)
        det_tag = "mot17"
        ref_dir = RUNS_ROOT / "main_bytetrack_mot17_owned"
    elif ds == "mot20":
        from glidemot import mot20_io as io
        seqs = list(io.TRAIN_SEQS)
        det_tag = "mot20"
        ref_dir = RUNS_ROOT / "main_bytetrack_mot20_owned"
    else:
        raise SystemExit(f"unknown dataset {ds}")
    return io, seqs, det_tag, ref_dir


def dispersion_of(io, det_tag: str, seq: str) -> dict:
    key = (det_tag, seq)
    if key not in _DISP_CACHE:
        rng = io.half_val_range(seq)
        main = io.load_yolox_detections(seq, tag=det_tag, variant="main", frame_range=rng)
        loose = io.load_yolox_detections(seq, tag=det_tag, variant="loose", frame_range=rng)
        _DISP_CACHE[key] = dsp.sequence_dispersion(
            {f: v[:, :5] for f, v in main.items()},
            {f: v[:, :5] for f, v in loose.items()}, mode=CLUSTER_MODE)
    return _DISP_CACHE[key]


def overlap_of(io, det_tag: str, seq: str, kind: str = "ioi") -> dict:
    key = (det_tag, seq, kind)
    if key not in _OVL_CACHE:
        main = io.load_yolox_detections(seq, tag=det_tag, variant="main",
                                        frame_range=io.half_val_range(seq))
        _OVL_CACHE[key] = {f: bp.frame_proxy(v, kind) for f, v in main.items()}
    return _OVL_CACHE[key]


def run_sequence(io, det_tag: str, seq: str, out_path: Path, kw: dict) -> list:
    """Run one sequence, save the tracking results, and return the per-update log (list of tuples)."""
    from glidemot.gated_bytetrack import GatedByteTrack, GatedSTrack

    info = io.read_seqinfo(seq)
    lo, hi = io.half_val_range(seq)
    dets_by_frame = io.load_yolox_detections(seq, tag=det_tag, variant="main", frame_range=(lo, hi))
    disp_by_frame = dispersion_of(io, det_tag, seq)
    ovl_by_frame = overlap_of(io, det_tag, seq)
    dummy = np.zeros((info["height"], info["width"], 3), dtype=np.uint8)
    reset_track_ids()
    tk = dict(TRACKER_KWARGS)
    tk.update(kw)
    tracker = GatedByteTrack(frame_rate=info["fps"], detail_log=True, **tk)
    rows = []
    for f in range(lo, hi + 1):
        dets = dets_by_frame.get(f, np.zeros((0, 6), dtype=np.float64))
        e = disp_by_frame.get(f)
        tracker.set_dispersion(e[0] if e is not None else np.zeros(len(dets)))
        o = ovl_by_frame.get(f)
        tracker.set_overlap(o if o is not None else np.zeros(len(dets)))
        n_before = len(GatedSTrack.detail_log)
        out = tracker.update(dets, dummy)
        # the hook records the tracker's internal frame count (from 1);
        # convert it to the dataset frame number f so that GT lines up
        for k in range(n_before, len(GatedSTrack.detail_log)):
            GatedSTrack.detail_log[k] = (int(f),) + tuple(GatedSTrack.detail_log[k][1:])
        if out is None or len(out) == 0:
            continue
        for row in out:
            rows.append([f, row[4], row[0], row[1], row[2], row[3], row[5]])
    io.write_mot_results(out_path, rows)
    return list(GatedSTrack.detail_log)


def pair_with_gt(log: list, gts: dict, iou_thr: float) -> list:
    """Match detection boxes to GT frame by frame and add gt_id / GT box / err_px / e2_norm to every row."""
    by_frame: dict = {}
    for i, rec in enumerate(log):
        by_frame.setdefault(int(rec[0]), []).append(i)
    extra = [None] * len(log)
    for f, idxs in by_frame.items():
        gt = gts.get(f, {})
        pred = {i: np.asarray(log[i][7:11], dtype=np.float64) for i in idxs}
        pairs = sm._match_frame(pred, gt, iou_thr) if gt else {}
        for i in idxs:
            rec = log[i]
            if i in pairs:
                g = pairs[i]
                gb = gt[g]
                det = np.asarray(rec[7:11], dtype=np.float64)
                dx = 0.5 * (det[0] + det[2]) - 0.5 * (gb[0] + gb[2])
                dy = 0.5 * (det[1] + det[3]) - 0.5 * (gb[1] + gb[3])
                h_pred = max(float(rec[6] - rec[4]), 1e-6)
                sigma0 = STD_WEIGHT_POSITION * h_pred
                extra[i] = (int(g), float(gb[0]), float(gb[1]), float(gb[2]), float(gb[3]),
                            float(np.hypot(dx, dy)), float(0.5 * (dx * dx + dy * dy) / (sigma0 * sigma0)))
            else:
                extra[i] = (-1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    return [tuple(log[i]) + extra[i] for i in range(len(log))]


def write_csv(path: Path, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in r])


def md5_equal(a: Path, b: Path) -> bool:
    return hashlib.md5(a.read_bytes()).hexdigest() == hashlib.md5(b.read_bytes()).hexdigest()


def fig5_candidates(rows: list, seq: str, top: int = 12) -> list:
    """Candidate frames for the figure of r: frames that contain both a lone pedestrian with r≈1
    and a crowded or occluded one with r≥3."""
    by_frame: dict = {}
    for r in rows:
        by_frame.setdefault(int(r[0]), []).append(float(r[15]))
    cands = []
    for f, rs in by_frame.items():
        rs = np.asarray(rs)
        if len(rs) < 5:
            continue
        n_hi = int(np.sum(rs >= 3.0))
        n_lo = int(np.sum(rs <= 1.15))
        if n_hi >= 1 and n_lo >= 2:
            cands.append({"seq": seq, "frame": f, "n": int(len(rs)), "n_r_ge3": n_hi,
                          "n_r_le1.15": n_lo, "r_max": float(rs.max()), "r_min": float(rs.min())})
    cands.sort(key=lambda c: (-c["n_r_ge3"], -c["r_max"]))
    return cands[:top]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mot17", "mot20"], default="mot17")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    args = ap.parse_args()

    io, seqs, det_tag, ref_dir = dataset_ctx(args.dataset)
    run_dir = RUNS_ROOT / f"update_log_{args.dataset}"
    run_dir.mkdir(parents=True, exist_ok=True)
    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}

    variants = [("base", dict(), "base"), ("work_point", dict(WORK_POINT), "tri1")]
    summary = {"config": {"dataset": args.dataset, "seqs": seqs, "iou_thr": args.iou_thr,
                          "cluster_mode": CLUSTER_MODE, "work_point": WORK_POINT, **TRACKER_KWARGS},
               "variants": {}}
    print(f"ByteTrack | {args.dataset} half-val | clusters={CLUSTER_MODE} | gains {WORK_POINT}\n")

    for name, kw, ref_name in variants:
        vdir = run_dir / name
        vdir.mkdir(parents=True, exist_ok=True)
        all_r, n_rows, n_matched, per_seq, cands = [], 0, 0, {}, []
        for seq in seqs:
            log = run_sequence(io, det_tag, seq, vdir / f"{seq}.txt", kw)
            rows = pair_with_gt(log, gts[seq], args.iou_thr)
            write_csv(vdir / f"{seq}_updates.csv", rows)
            r = np.asarray([x[15] for x in rows], dtype=float)
            m = int(sum(1 for x in rows if x[17] >= 0))
            same = None
            ref = ref_dir / ref_name / f"{seq}.txt"
            if ref.is_file():
                same = md5_equal(vdir / f"{seq}.txt", ref)
            per_seq[seq] = {"n_updates": len(rows), "n_matched": m, "r_mean": float(r.mean()) if len(r) else 1.0,
                            "r_p50": float(np.median(r)) if len(r) else 1.0,
                            "r_p90": float(np.percentile(r, 90)) if len(r) else 1.0,
                            "r_max": float(r.max()) if len(r) else 1.0,
                            "byte_identical_to_ref": same}
            all_r.append(r)
            n_rows += len(rows)
            n_matched += m
            if name == "work_point":
                cands += fig5_candidates(rows, seq)
            flag = "✅" if same else ("❌" if same is False else "(no reference)")
            print(f"  {name:11s} {seq:14s} updates {len(rows):6d}  matched {m:6d}  "
                  f"r̄={per_seq[seq]['r_mean']:.3f}  p90={per_seq[seq]['r_p90']:.2f}  "
                  f"max={per_seq[seq]['r_max']:.2f}  md5 {flag}")
        r = np.concatenate(all_r) if all_r else np.zeros(0)
        dist = {}
        if len(r):
            dist = {"n": int(len(r)), "mean": float(r.mean()), "p50": float(np.median(r)),
                    "p75": float(np.percentile(r, 75)), "p90": float(np.percentile(r, 90)),
                    "p95": float(np.percentile(r, 95)), "p99": float(np.percentile(r, 99)),
                    "max": float(r.max()),
                    "frac_gt_1.5": float(np.mean(r > 1.5)), "frac_gt_2": float(np.mean(r > 2.0)),
                    "frac_gt_3": float(np.mean(r > 3.0)), "frac_gt_5": float(np.mean(r > 5.0))}
        summary["variants"][name] = {"kwargs": kw, "n_updates": n_rows, "n_matched": n_matched,
                                     "match_rate": n_matched / max(n_rows, 1), "r_dist": dist,
                                     "per_seq": per_seq,
                                     "all_byte_identical": all(v["byte_identical_to_ref"] for v in per_seq.values())
                                     if all(v["byte_identical_to_ref"] is not None for v in per_seq.values()) else None}
        if name == "work_point":
            cands.sort(key=lambda c: (-c["n_r_ge3"], -c["r_max"]))
            summary["fig5_candidates"] = cands[:30]
        print(f"  ── {name}: updates {n_rows}, matched {n_matched} ({100 * n_matched / max(n_rows, 1):.1f}%);"
              + (f" r distribution p50={dist['p50']:.2f} p90={dist['p90']:.2f}"
                 f" p99={dist['p99']:.2f} max={dist['max']:.2f};"
                 f" r>2: {100 * dist['frac_gt_2']:.1f}%, r>3: {100 * dist['frac_gt_3']:.1f}%" if dist else "") + "\n")

    with open(run_dir / "summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    if summary.get("fig5_candidates"):
        print("candidate frames for the figure of r (one frame with both r≤1.15 and r≥3):")
        for c in summary["fig5_candidates"][:12]:
            print(f"  {c['seq']:14s} frame {c['frame']:5d}  n={c['n']:3d}  r≥3: {c['n_r_ge3']:2d}  "
                  f"r≤1.15: {c['n_r_le1.15']:2d}  r_max={c['r_max']:.2f}")
    print(f"\nwritten: {run_dir}")


if __name__ == "__main__":
    main()
