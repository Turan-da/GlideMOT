# -*- coding: utf-8 -*-
"""OC-SORT host: the host and GlideMOT, with OC-SORT's own output and with the KF posterior as output.

OC-SORT's Kalman filter differs from those of ByteTrack and BoT-SORT: it is
filterpy-style, with state (x, y, s, r) and a fixed measurement noise
R0 = diag(1, 1, 10, 10) that does not scale with the box. GlideMOT passes R = r·R0 to its
update (see glidemot/gated_ocsort.py).

Normalisation of signal ①: s = d / (0.05·h_pred) on every host. On ByteTrack and
BoT-SORT, 0.05·h is the standard deviation of R0; OC-SORT's R0 has no scale, so the
same 5% of the predicted box height is used, independent of the host's R0.
Signals ② and ③ (confidence, IoU, overlap) have no units.

Output: unmodified OC-SORT outputs the last matched detection, not the KF
posterior, so a change of R reaches its output only through the association. The
paper's OC-SORT results (Table II) switch the output to the KF posterior
(output_mode="kf") for both the host and GlideMOT; every variant is compared with
the base of its own output mode.

Variants
--------
  vanilla      unmodified OC-SORT (output = matched detection): reference for the self-check
  base         GatedOcSort with all gains 0; must be byte-identical to vanilla
  tri1         GatedOcSort, three signals, MOT17 gains; detection output
  base_kfout   KF-posterior output, all gains 0                 Table II, OC-SORT (host)
  tri1_kfout   KF-posterior output, three signals, MOT17 gains  Table II, OC-SORT + GlideMOT

The tracker parameters are OC-SORT's own defaults in BoxMOT.

Usage
-----
  python experiments/main_ocsort.py --dataset mot17
  python experiments/main_ocsort.py --dataset mot20
  python tools/eval_hota.py --tag main_ocsort_mot17_owned --half-val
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
from glidemot.run_inputs import prior_variants  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import lag_metric as lg                        # noqa: E402
from glidemot import stability_mot as sm                     # noqa: E402
from experiments._shared import CLUSTER_MODE, WORK_POINT  # noqa: E402
from experiments._shared.signals import DATASETS, sequence_signals  # noqa: E402

# (variant name, note, kwargs, overlap proxy, unmodified OC-SORT class?)
VARIANTS = [
    ("vanilla", "unmodified OC-SORT (output = matched detection)", dict(), None, True),
    ("base", "GatedOcSort, zero gains (self-check: must equal vanilla byte for byte)",
     dict(), None, False),
    ("tri1", "①+②+③ (MOT17 gains, unchanged)", dict(WORK_POINT), "ioi", False),
    # ---- the two variants below output the KF posterior, see `gated_ocsort._maybe_kf_output` ----
    # OC-SORT outputs last_observation (the matched detection box), not the KF posterior,
    # so unmodified OC-SORT has no smoothing path for GlideMOT to act on; only the output is changed
    ("base_kfout", "KF-posterior output, zero gains",
     dict(output_mode="kf"), None, False),
    ("tri1_kfout", "KF-posterior output + three signals",
     dict(output_mode="kf", **WORK_POINT),
     "ioi", False),
]

# the reference of each variant. Each output mode has its own base: comparing a KF-output
# result with the detection-output base would measure the effect of changing the output,
# not of adding the plug-in, so the two are kept apart
REF_OF = {
    "vanilla": "base", "base": "base", "tri1": "base",
    "base_kfout": "base_kfout", "tri1_kfout": "base_kfout",
}


def run_sequence(seq: str, out_path: Path, kwargs: dict,
                 proxy: str | None, is_vanilla: bool, *, cfg=None, cache=None) -> list:
    """Run one sequence (half-val frames), write the result file and return the logged R scales.

    OC-SORT resets its track ID counter itself (`KalmanBoxTracker.count = 0` in
    `OcSort.__init__`), so no `clear_count()` call is needed as for ByteTrack and
    BoT-SORT.
    """
    from glidemot.gated_bytetrack import GatedSTrack
    from glidemot.gated_ocsort import GatedOcSort

    if cfg is None:
        cfg = DATASETS["mot17"]
    if cache is None:
        cache = {}
    io = cfg["io"]
    info = io.read_seqinfo(seq)
    lo, hi = io.half_val_range(seq)
    dets_by_frame = io.load_yolox_detections(seq, tag=cfg["det_tag"], variant="main",
                                             frame_range=(lo, hi))
    dummy_img = np.zeros((info["height"], info["width"], 3), dtype=np.uint8)

    if is_vanilla:
        from boxmot.trackers.ocsort.ocsort import OcSort
        tracker = OcSort()
        disp_by_frame = ovl_by_frame = None
    else:
        tracker = GatedOcSort(**kwargs)
        disp_by_frame, ovl_by_frame = sequence_signals(cfg, seq, dets_by_frame, kwargs, proxy, cache)

    rows = []
    for f in range(lo, hi + 1):
        dets = dets_by_frame.get(f, np.zeros((0, 6), dtype=np.float64))
        if disp_by_frame is not None:
            e = disp_by_frame.get(f)
            tracker.set_dispersion(e[0] if e is not None else np.zeros(len(dets)))
        if ovl_by_frame is not None:
            o = ovl_by_frame.get(f)
            tracker.set_overlap(o if o is not None else np.zeros(len(dets)))
        out = tracker.update(dets, dummy_img)
        if out is None or len(out) == 0:
            continue
        for row in out:                     # x1,y1,x2,y2,id,conf,cls,det_ind
            rows.append([f, row[4], row[0], row[1], row[2], row[3], row[5]])
    io.write_mot_results(out_path, rows)
    return [] if is_vanilla else list(GatedSTrack.r_scale_log)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="mot17",
                    choices=sorted(DATASETS))
    ap.add_argument("--seqs", type=str, default="")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--lambdas", type=str, default="",
                    help="Comma-separated disp_gain values for tri1_kfout. Other gains and KF output stay fixed.")
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    io, det_tag = cfg["io"], cfg["det_tag"]
    cache = {}
    references = REF_OF.copy()
    seqs = ([s.strip() for s in args.seqs.split(",") if s.strip()]
            or list(cfg["seqs"]))
    # default output folder (owned clusters)
    tag = args.tag or f"main_ocsort_{args.dataset}_owned"

    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    variants = [v for v in VARIANTS if not picked or v[0] in picked]
    for lam in (float(v) for v in args.lambdas.split(",") if v.strip()):
        name = f"tri1_kfout_l{lam:g}"
        variants.append((name, f"KF-posterior output + three signals, λ={lam:g}",
                         dict(output_mode="kf", **dict(WORK_POINT, disp_gain=lam)), "ioi", False))
        references[name] = "base_kfout"

    run_dir = RUNS_ROOT / tag
    if not variants:
        raise SystemExit("no variant selected")
    results = prior_variants(run_dir, seqs, args.iou_thr, host="ocsort", dataset=args.dataset)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"host=OC-SORT (R0=diag(1, 1, 10, 10), fixed) | dataset={args.dataset} | "
          f"detections={det_tag} | {len(seqs)} sequences | clusters={CLUSTER_MODE}")
    print(f"gains from MOT17, not re-tuned: {WORK_POINT}")
    print("① normalised by 0.05·h_pred (independent of the host's R0, see the module docstring)\n")

    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}
    hashes_by_variant = {}
    refs = {k: (v["overall"]["RJ_mean"], v["lag"]["Lag_mean"]) for k, v in results.items()}

    print(f"  {'variant':12s} {'mean r':>9s} {'RJ':>8s} {'drop %':>8s} "
          f"{'Lag (fr)':>9s} {'ΔLag':>8s}  reference")
    for name, note, kw, proxy, is_vanilla in variants:
        r_logs = []
        for seq in seqs:
            r_logs += run_sequence(seq, run_dir / name / f"{seq}.txt",
                                   kw, proxy, is_vanilla, cfg=cfg, cache=cache)
        hashes_by_variant[name] = {s: _md5(run_dir / name / f"{s}.txt")
                                   for s in seqs}

        per_stab, per_lag = {}, {}
        for s in seqs:
            pred = io.read_mot_results(run_dir / name / f"{s}.txt")
            per_stab[s] = sm.evaluate_sequence(pred, gts[s], args.iou_thr)
            per_lag[s] = lg.sequence_lag(pred, gts[s], args.iou_thr)
        overall = sm.aggregate(per_stab)
        lag = lg.aggregate_lag(per_lag)

        rj = overall["RJ_mean"]
        refs[name] = (rj, lag["Lag_mean"])
        ref_name = references.get(name, "base")
        ref = refs.get(ref_name)
        drop = (1.0 - rj / ref[0]) * 100.0 if ref else float("nan")
        net = lag["Lag_mean"] - ref[1] if ref else float("nan")
        r = np.asarray(r_logs, dtype=float)

        results[name] = {
            "note": note, "kwargs": kw, "proxy": proxy, "ref": ref_name,
            "r_scale_mean": float(r.mean()) if len(r) else float("nan"),
            "n_kf_updates": int(len(r)),
            "rj_drop_pct": float(drop), "net_lag_vs_ref": float(net),
            "md5": hashes_by_variant[name],
            "per_seq": per_stab, "overall": overall, "lag": lag,
        }
        rm = results[name]["r_scale_mean"]
        print(f"  {name:12s} {rm:9.4f} {rj:8.4f} {drop:+8.2f} "
              f"{lag['Lag_mean']:+9.3f} {net:+8.3f}  {ref_name}")

    if "vanilla" in hashes_by_variant and "base" in hashes_by_variant:
        same = hashes_by_variant["base"] == hashes_by_variant["vanilla"]
        results["base"]["byte_identical_to_vanilla"] = bool(same)
        print(f"\n  self-check, base == unmodified host byte for byte: {'✅ pass' if same else '❌ differs'}")
        if not same:
            raise SystemExit("zero gains differ from the unmodified tracker: "
                             "the OC-SORT integration is wrong, stopping")

    stab_path = run_dir / "stability.json"
    with open(stab_path, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"host": "ocsort", "dataset": args.dataset,
                              "seqs": seqs, "iou_thr": args.iou_thr,
                              "detections": det_tag,
                              "association_detection_pool":
                                  "main(conf>=0.10,NMS=0.70)",
                              "tracker_params": "OC-SORT official defaults",
                              "disp_norm": "0.05 * h_pred (host-independent)",
                              "protocol": "half-val"},
                   "variants": results}, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {stab_path}")
    print(f"next: python tools/eval_hota.py --dataset {args.dataset} "
          f"--half-val --tag {tag} --variants {','.join(results)}")


if __name__ == "__main__":
    main()
