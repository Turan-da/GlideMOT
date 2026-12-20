# -*- coding: utf-8 -*-
"""Cluster purity of the raw, guarded and owned cluster modes, checked against the ground truth
(Table VI, Purity and Cover.).

Sample: main-pool detections (conf >= 0.10) matched to a GT box with IoU >= 0.5,
as in signal_probes. Each loose member is assigned to the GT box it overlaps most
(IoU < 0.3: no GT box). Purity is the share of a cluster's members that belong
to the same GT box as the main detection (the main detection itself included),
averaged over the matched main detections that have a cluster of at least two
members. Also reported: the share of matched main detections that have such a
cluster (Cover.), and the share of clusters that contain another main
detection (IoU > 0.99 with another main box).

Usage
-----
  python experiments/cluster_purity.py --dataset mot17
  python experiments/cluster_purity.py --dataset mot20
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
from glidemot.dispersion import frame_dispersion, iou_matrix       # noqa: E402

DATASETS = {"mot17": (mot17_io, mot17_io.FRCNN_TRAIN_SEQS),
            "mot20": (mot20_io, mot20_io.TRAIN_SEQS)}
MODES = ("raw", "guarded", "owned")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mot17", choices=sorted(DATASETS))
    args = ap.parse_args()
    io, seqs = DATASETS[args.dataset]

    acc = {m: dict(n_main=0, n_clustered=0, purity_sum=0.0, n_pure=0, n_with_other_main=0,
                   n_members=0, n_foreign=0) for m in MODES}
    for seq in seqs:
        lo, hi = io.half_val_range(seq)
        main = io.load_yolox_detections(seq, variant="main", frame_range=(lo, hi))
        loose = io.load_yolox_detections(seq, variant="loose", frame_range=(lo, hi))
        gts = io.load_gt(seq, frame_range=(lo, hi))
        for f in range(lo, hi + 1):
            ds = main.get(f)
            g = gts.get(f, {})
            if ds is None or len(ds) == 0 or not g:
                continue
            gids = list(g)
            gboxes = np.stack([g[k] for k in gids])
            Mg = iou_matrix(ds[:, :4], gboxes)
            bi = Mg.argmax(axis=1)
            ok = Mg[np.arange(len(ds)), bi] >= 0.5
            lb = loose.get(f)
            if lb is None or len(lb) == 0:
                for m in MODES:
                    acc[m]["n_main"] += int(ok.sum())
                continue
            Lg = iou_matrix(lb[:, :4], gboxes)
            l_best = Lg.argmax(axis=1)
            l_id = np.where(Lg[np.arange(len(lb)), l_best] >= 0.3, l_best, -1)
            # is a loose box another main detection (IoU > 0.99)?
            Lm = iou_matrix(lb[:, :4], ds[:, :4])
            for m in MODES:
                d, n, mem = frame_dispersion(ds[:, :5], lb[:, :5], mode=m, return_members=True)
                a = acc[m]
                for i in np.flatnonzero(ok):
                    a["n_main"] += 1
                    if n[i] < 2:
                        continue
                    a["n_clustered"] += 1
                    ids = l_id[mem[i]]
                    same = ids == bi[i]
                    a["purity_sum"] += float(same.mean())
                    a["n_pure"] += int(same.all())
                    a["n_members"] += len(ids)
                    a["n_foreign"] += int((~same).sum())
                    others = (Lm[mem[i]] > 0.99)
                    others[:, i] = False
                    a["n_with_other_main"] += int(others.any())
        print(f"  [{seq}] done")

    print(f"\n== {args.dataset}  matched main boxes {acc['raw']['n_main']:,}")
    print(f"  {'clusters':8s} {'clust.%':>7s} {'mean pur.%':>10s} {'pure cl%':>8s} "
          f"{'foreign %':>11s} {'w/ other main%':>15s}")
    out = {}
    for m in MODES:
        a = acc[m]
        nc = max(a["n_clustered"], 1)
        row = dict(frac_clustered=a["n_clustered"] / max(a["n_main"], 1),
                   purity_mean=a["purity_sum"] / nc, frac_pure=a["n_pure"] / nc,
                   frac_foreign_members=a["n_foreign"] / max(a["n_members"], 1),
                   frac_with_other_main=a["n_with_other_main"] / nc, **a)
        out[m] = row
        print(f"  {m:8s} {row['frac_clustered']*100:7.1f} {row['purity_mean']*100:10.1f} "
              f"{row['frac_pure']*100:8.1f} {row['frac_foreign_members']*100:11.1f} "
              f"{row['frac_with_other_main']*100:15.1f}")
    out_dir = RUNS_ROOT / f"cluster_purity_{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_dir / "purity.json", "w", encoding="utf-8"), indent=2)
    print(f"\nwritten: {out_dir / 'purity.json'}")


if __name__ == "__main__":
    main()
