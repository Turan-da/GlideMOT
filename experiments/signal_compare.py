# -*- coding: utf-8 -*-
"""Signal comparison on ByteTrack / MOT17 half-val: candidate dispersion ① against two simple box-overlap proxies.

  ①           R = R0·(1 + λ·s),  s = dispersion / (0.05·h_pred)             needs the loose pool
  IoU proxy   R = R0·(1 + μ·o),  o = largest IoU with another main detection  main pool only
  IoI proxy   R = R0·(1 + μ·o),  o = largest IoI with another main detection  main pool only

Each signal is used alone, with the same multiplicative rule, Kalman filter,
association input and tracker parameters, and a sweep of its gain. The proxies
are simple signals of the main detections; they are not implementations of AMN
or MapTrack. Compare the accuracy at the same mean r and at the same jitter
reduction.

This comparison uses the same MOT17 runner as the main results and gain sweep.

Usage
-----
  python experiments/signal_compare.py
  python tools/eval_hota.py --tag signal_compare --half-val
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
sys.path.insert(0, str(_HERE.parent))

from glidemot import mot17_io as io, stability_mot as sm  # noqa: E402
from experiments._shared import CLUSTER_MODE, TRACKER_KWARGS  # noqa: E402
from experiments._shared.bytetrack import mot17, run_mot17 as run_sequence  # noqa: E402

# (variant name, group, kwargs, proxy kind); proxy None: no overlap signal needed
VARIANTS = [
    ("base",       "host",    dict(), None),
    # -- signal ①: candidate-cluster dispersion (needs the loose pool) --
    ("disp_l2",    "dispersion ①",   dict(disp_gain=2.0), None),
    ("disp_l4",    "dispersion ①",   dict(disp_gain=4.0), None),
    ("disp_l8",    "dispersion ①",   dict(disp_gain=8.0), None),
    # -- IoU proxy (main pool only) --
    ("iou_m1",     "IoU proxy", dict(ovl_gain=1.0), "iou"),
    ("iou_m2",     "IoU proxy", dict(ovl_gain=2.0), "iou"),
    ("iou_m4",     "IoU proxy", dict(ovl_gain=4.0), "iou"),
    ("iou_m8",     "IoU proxy", dict(ovl_gain=8.0), "iou"),
    # -- IoI proxy (main pool only) --
    ("ioi_m1",     "IoI proxy", dict(ovl_gain=1.0), "ioi"),
    ("ioi_m2",     "IoI proxy", dict(ovl_gain=2.0), "ioi"),
    ("ioi_m4",     "IoI proxy", dict(ovl_gain=4.0), "ioi"),
    ("ioi_m8",     "IoI proxy", dict(ovl_gain=8.0), "ioi"),
]

overlap_of = mot17.overlap_of
dispersion_of = mot17.dispersion_of


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=str, default=",".join(io.FRCNN_TRAIN_SEQS))
    ap.add_argument("--tag", type=str, default="signal_compare")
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
        if kw.get("disp_gain", 0.0) > 0.0 and kw.get("ovl_gain", 0.0) > 0.0:
            raise SystemExit(
                "signal_compare compares one signal at a time; run combinations of dispersion and overlap "
                "through another script (e.g. main_bytetrack_mot17), "
                "so that the share of updates with an active signal stays well defined")
        disp_active = kw.get("disp_gain", 0.0) > 0.0
        ovl_active = kw.get("ovl_gain", 0.0) > 0.0
        # a dispersion variant declares no proxy (the share of updates with an active signal would be ambiguous);
        # the exception is disp_gate_hi > 0, where the overlap gates the dispersion instead of scaling R
        # and therefore has to be passed in
        gate_active = kw.get("disp_gate_hi", 0.0) > 0.0
        if disp_active and proxy is not None and not gate_active:
            raise SystemExit("a disp_gain variant should not declare an IoU/IoI proxy"
                             " (unless the proxy is the gate input of disp_gate)")
        if ovl_active and proxy not in ("iou", "ioi"):
            raise SystemExit("an ovl_gain variant needs @iou or @ioi")
        if proxy is not None and not (ovl_active or gate_active):
            raise SystemExit("with @iou/@ioi declared, set ovl_gain > 0"
                             " (to scale R) or disp_gate_hi > 0 (to gate the dispersion)")
        for key in ("disp_gain", "ovl_gain", "r_gain"):
            if kw.get(key, 0.0) < 0.0:
                raise SystemExit(f"{key} must not be negative")
        variants.append((name.strip(), "matched", kw, proxy))
    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    if picked:
        variants = [v for v in variants if v[0] in picked]
    names = [v[0] for v in variants]
    if not seqs or len(set(seqs)) != len(seqs):
        raise SystemExit("--seqs must be non-empty and without duplicates")
    if not names:
        raise SystemExit("no variant selected; check --only and --extra")
    if len(set(names)) != len(names):
        raise SystemExit("variant names must be unique")
    run_dir = RUNS_ROOT / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)

    stale_dirs = sorted(
        d.name for d in run_dir.iterdir()
        if d.is_dir() and not d.name.startswith("_") and d.name not in names
    )
    if stale_dirs:
        print("warning: the output folder has variants that were not run in this batch: " + ", ".join(stale_dirs))
        print("      pass them to TrackEval explicitly: --variants " + ",".join(names))

    print(f"detections=YOLOX-X | association=main | frames=half-val | "
          f"{len(seqs)} sequences | {len(variants)} variants")

    results = {}
    for name, group, kw, proxy in variants:
        r_logs, s_logs, o_logs = [], [], []
        for seq in seqs:
            a, b, c = run_sequence(seq, run_dir / name / f"{seq}.txt", kw, proxy)
            if not a:
                raise RuntimeError(f"{name}/{seq}: empty Kalman update log; result not recorded")
            r_logs += a
            s_logs += b
            o_logs += c
        per_seq = {}
        for seq in seqs:
            lo, hi = io.half_val_range(seq)
            per_seq[seq] = sm.evaluate_sequence(
                io.read_mot_results(run_dir / name / f"{seq}.txt"),
                io.load_gt(seq, frame_range=(lo, hi)), args.iou_thr)
        r = np.asarray(r_logs, dtype=float)
        # The showdown intentionally has one signal source per variant.  Use
        # the declared source instead of ``s_logs or o_logs`` so an empty
        # dispersion log cannot silently fall through to another signal.
        disp_active = kw.get("disp_gain", 0.0) > 0.0
        ovl_active = kw.get("ovl_gain", 0.0) > 0.0
        nsa_active = kw.get("r_gain", 0.0) > 0.0
        signal_logs = s_logs if disp_active else (o_logs if ovl_active else [])
        sig = np.asarray(signal_logs) if signal_logs else np.zeros(1)
        active_kinds = []
        if disp_active:
            active_kinds.append("dispersion")
        if ovl_active:
            active_kinds.append(str(proxy))
        if nsa_active:
            active_kinds.append("nsa")
        signal_kind = "+".join(active_kinds) if active_kinds else "none"
        results[name] = {
            "group": group, "kwargs": kw, "proxy": proxy,
            "needs_loose_pool": bool(disp_active),
            "r_scale_mean": float(r.mean()),
            "r_scale_p95": float(np.percentile(r, 95)),
            "n_kf_updates": int(len(r_logs)),
            "signal_kind": signal_kind,
            "sig_frac": float(len(signal_logs) / max(len(r_logs), 1)),
            "sig_mean": float(sig.mean()),
            "per_seq": per_seq, "overall": sm.aggregate(per_seq),
        }
        o = results[name]["overall"]
        print(f"  [{name:10s}] mean r={r.mean():6.3f} signal active={results[name]['sig_frac']*100:5.1f}% "
              f"signal mean={results[name]['sig_mean']:.3f} RJ={o['RJ_mean']:.4f} "
              f"Cov={o['Coverage']*100:.2f}%")

    # Do not merge an existing JSON here.  ``--only`` is intentionally a
    # partial run, and carrying old entries forward can create variants that
    # have no corresponding result directory (or were produced under another
    # protocol).  A formal comparison should therefore be one complete run;
    # partial runs remain visibly partial instead of looking complete.
    stab_path = run_dir / "stability.json"
    merged = results
    with open(stab_path, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"seqs": seqs, "iou_thr": args.iou_thr,
                              "detections": "mot17",
                              "association_detection_pool": "main(conf>=0.10,NMS=0.70)",
                              "dispersion_detection_pool": "loose(conf>=0.01,NMS=0.95)",
                              "cluster_mode": CLUSTER_MODE,
                              "protocol": "half-val", **TRACKER_KWARGS},
                   "variants": merged}, fp, indent=2, ensure_ascii=False)

    order = [n for n, _, _, _ in variants if n in merged]
    base = merged.get("base", {}).get("overall")
    print("\n" + "=" * 104)
    print("  signal comparison: candidate dispersion (needs the loose pool) "
          "vs simple box-overlap proxies (main pool only)")
    print("  " + "-" * 100)
    print(f"  {'variant':<11s} {'group':<8s} {'loose?':>7s} {'mean r':>8s} "
          f"{'active':>7s} {'sig mean':>7s} {'RJ mean':>9s} {'RJ drop':>9s} "
          f"{'coverage':>8s} {'tracks':>7s}")
    print("  " + "-" * 100)
    for name in order:
        r = merged[name]
        o = r["overall"]
        d = ("—" if base is None or name == "base"
             else f"{(o['RJ_mean']/base['RJ_mean']-1)*100:+.1f}%")
        print(f"  {name:<11s} {r['group']:<8s} "
              f"{'yes' if r['needs_loose_pool'] else 'no':>7s} "
              f"{r['r_scale_mean']:>8.3f} {r['sig_frac']*100:>6.1f}% "
              f"{r['sig_mean']:>7.3f} {o['RJ_mean']:>9.4f} {d:>9s} "
              f"{o['Coverage']*100:>7.2f}% {int(o['n_tracks']):>7d}")
    print("  " + "-" * 100)
    print("  Next: run eval_hota, then compare HOTA/IDF1/IDSW at matched mean r (add matched points with --extra).")
    print("          The result compares simple box-overlap proxies with the candidate dispersion only;")
    print("          it is not a comparison with AMN or MapTrack.")
    print("=" * 104)
    print(f"\nwritten: {stab_path}")
    print(f"next: tools/eval_hota.py --tag {args.tag} --half-val "
          f"--variants {','.join(names)}")


if __name__ == "__main__":
    main()
