# -*- coding: utf-8 -*-
"""Each of the three signals against the localisation error of the detection (Fig. 3).

The method enlarges R from three signals: ① candidate-cluster dispersion s,
② detection confidence c and ③ the largest IoI o with a neighbouring box. This
script measures, against the ground truth, how the localisation error changes
with each signal: the signal is binned and the error of every bin is
summarised. Detections and ground truth only; no tracking.

Definitions
-----------
* Sample: the main-pool detections (conf >= 0.10, i.e. all detections that
  enter the association) of the half-val frames that match a GT box with
  IoU >= 0.5 (greedy argmax).
* Error e: distance from the detection centre to the centre of the matched GT
  box, in pixels and as a percentage of the GT box height. Fig. 3 uses the
  normalised error: the pixel error grows with the box size, and so does the
  dispersion d of signal ①.
* ① s = d / (0.05·h): d from glidemot.dispersion.frame_dispersion on the loose
  pool, the function the tracker uses; h is the height of the detection box
  here (there is no Kalman prediction), while the tracker uses the height of
  the predicted box.
* ② c: the detection confidence as it comes from the detector (no EMA, no IoU
  gate; the gate decides when the signal is used and is not part of it).
* ③ o: the largest IoI with another main detection of the same frame
  (glidemot.baseline_proxies.max_ioi_with_others).
* Bins have fixed edges, not quantiles: each signal has a large point mass
  (s = 0 without a cluster, o = 0 without a neighbour, c above 0.9) that would
  make quantile bins degenerate. Each bin gives the median, the quartiles, the
  mean and the number of detections.

Usage
-----
  python experiments/signal_probes.py --dataset mot17 --mode owned     # Fig. 3 uses --mode owned
  python experiments/signal_probes.py --dataset mot20 --mode owned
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

from glidemot import mot17_io, mot20_io                          # noqa: E402
from glidemot.baseline_proxies import max_ioi_with_others          # noqa: E402
from glidemot.dispersion import frame_dispersion, iou_matrix       # noqa: E402

DATASETS = {"mot17": (mot17_io, mot17_io.FRCNN_TRAIN_SEQS),
            "mot20": (mot20_io, mot20_io.TRAIN_SEQS)}
GT_MATCH_IOU = 0.5
R_MIN_WEIGHT = 0.05          # ByteTrack's measurement std is 0.05·h

# fixed bin edges (closed on the left, open on the right; the last bin is closed).
# The first bin of s and of o is exactly 0.
BINS = {
    "s":    [0.0, 1e-9, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf],
    "conf": [0.10, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0 + 1e-9],
    "ioi":  [0.0, 1e-9, 0.2, 0.4, 0.6, 0.8, 1.0 + 1e-9],
}
LABELS = {
    "s":    ["0", "0–.25", ".25–.5", ".5–1", "1–2", "2–4", ">4"],
    "conf": [".10–.30", ".30–.45", ".45–.60", ".60–.75", ".75–.90", ".90–1"],
    "ioi":  ["0", "0–.2", ".2–.4", ".4–.6", ".6–.8", ".8–1"],
}


def _rank(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx, ry = _rank(x) - _rank(x).mean(), _rank(y) - _rank(y).mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def probe_sequence(io, seq: str, mode: str = "guarded") -> dict:
    lo, hi = io.half_val_range(seq)
    main = io.load_yolox_detections(seq, variant="main", frame_range=(lo, hi))
    loose = io.load_yolox_detections(seq, variant="loose", frame_range=(lo, hi))
    gts = io.load_gt(seq, frame_range=(lo, hi))
    rec = {k: [] for k in ("conf", "s", "d", "ioi", "h", "err_px", "err_h", "n_clu")}
    for f in range(lo, hi + 1):
        ds = main.get(f)
        if ds is None or len(ds) == 0:
            continue
        g = gts.get(f, {})
        if not g:
            continue
        gboxes = np.stack([g[k] for k in g])
        M = iou_matrix(ds[:, :4], gboxes)
        bi = M.argmax(axis=1)
        ok = M[np.arange(len(ds)), bi] >= GT_MATCH_IOU
        if not ok.any():
            continue
        lb = loose.get(f)
        d, n = frame_dispersion(ds[:, :5], lb if lb is not None else np.zeros((0, 5)), mode=mode)
        o = max_ioi_with_others(ds[:, :4])
        cx, cy = 0.5 * (ds[:, 0] + ds[:, 2]), 0.5 * (ds[:, 1] + ds[:, 3])
        h = ds[:, 3] - ds[:, 1]
        gcx = 0.5 * (gboxes[bi, 0] + gboxes[bi, 2])
        gcy = 0.5 * (gboxes[bi, 1] + gboxes[bi, 3])
        gh = gboxes[bi, 3] - gboxes[bi, 1]
        err = np.hypot(cx - gcx, cy - gcy)
        for i in np.flatnonzero(ok):
            rec["conf"].append(float(ds[i, 4]))
            rec["d"].append(float(d[i]))
            rec["s"].append(float(d[i] / max(R_MIN_WEIGHT * h[i], 1e-6)))
            rec["ioi"].append(float(o[i]))
            rec["h"].append(float(h[i]))
            rec["err_px"].append(float(err[i]))
            rec["err_h"].append(float(100.0 * err[i] / max(gh[i], 1e-6)))
            rec["n_clu"].append(int(n[i]))
    return {k: np.asarray(v) for k, v in rec.items()}


def binned(x: np.ndarray, e: np.ndarray, edges: list, labels: list) -> list:
    out = []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        sel = (x >= a) & (x < b) if k < len(edges) - 2 else (x >= a) & (x <= b)
        if sel.sum() == 0:
            out.append({"label": labels[k], "n": 0})
            continue
        q = np.percentile(e[sel], [25, 50, 75])
        out.append({"label": labels[k], "lo": float(a), "hi": float(b), "n": int(sel.sum()),
                    "frac": float(sel.mean()), "median": float(q[1]), "q25": float(q[0]),
                    "q75": float(q[2]), "mean": float(e[sel].mean())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mot17", choices=sorted(DATASETS))
    ap.add_argument("--mode", default="guarded", choices=("raw", "guarded", "owned"),
                    help="cluster mode (glidemot.dispersion.frame_dispersion); "
                         "a mode other than guarded adds a suffix to the output folder (Fig. 3: owned)")
    args = ap.parse_args()
    io, seqs = DATASETS[args.dataset]

    pool = None
    for seq in seqs:
        R = probe_sequence(io, seq, mode=args.mode)
        print(f"  [{seq}] matched boxes {len(R['conf']):6d}  with cluster {np.mean(R['n_clu'] >= 2)*100:5.1f}%  "
              f"with neighbour {np.mean(R['ioi'] > 0)*100:5.1f}%  median err {np.median(R['err_h']):.2f}% h")
        pool = R if pool is None else {k: np.concatenate([pool[k], R[k]]) for k in R}

    results = {"n": int(len(pool["conf"])), "signals": {}}
    for sig, key, direction in (("s", "s", +1), ("conf", "conf", -1), ("ioi", "ioi", +1)):
        x = pool[key]
        res = {"spearman_err_h": spearman(x, pool["err_h"]),
               "spearman_err_px": spearman(x, pool["err_px"]),
               "expected_sign": direction,
               "bins_err_h": binned(x, pool["err_h"], BINS[sig], LABELS[sig]),
               "bins_err_px": binned(x, pool["err_px"], BINS[sig], LABELS[sig])}
        results["signals"][sig] = res
        print(f"\nsignal {sig}: Spearman(err/h) = {res['spearman_err_h']:+.3f}  "
              f"(err px {res['spearman_err_px']:+.3f})   expected sign {'+' if direction > 0 else '−'}")
        print(f"  {'bin':>9s} {'n':>7s} {'share':>6s} {'median err (%h)':>14s} {'IQR':>13s} {'mean':>7s}")
        for b in res["bins_err_h"]:
            if b["n"] == 0:
                print(f"  {b['label']:>9s} {0:7d}")
                continue
            print(f"  {b['label']:>9s} {b['n']:7d} {b['frac']*100:5.1f}% {b['median']:14.2f} "
                  f"{b['q25']:6.2f}–{b['q75']:5.2f} {b['mean']:7.2f}")

    suffix = "" if args.mode == "guarded" else f"_{args.mode}"
    out_dir = RUNS_ROOT / f"signal_probes_{args.dataset}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "records.npz", **pool)
    with open(out_dir / "probes.json", "w", encoding="utf-8") as fp:
        json.dump({"config": {"dataset": args.dataset, "seqs": list(seqs), "gt_match_iou": GT_MATCH_IOU,
                              "sample": "main pool conf>=0.10 matched to GT (IoU>=0.5)",
                              "mode": args.mode,
                              "s": f"d/(0.05*h_det), d = frame_dispersion({args.mode}, loose pool)",
                              "conf": "raw detection confidence", "ioi": "max IoI with other main dets",
                              "err_h": "centre error / GT height * 100",
                              "bins": {k: [float(v) if np.isfinite(v) else None for v in e]
                                       for k, e in BINS.items()}},
                   **results}, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {out_dir / 'probes.json'}  ({results['n']} matched boxes)")


if __name__ == "__main__":
    main()
