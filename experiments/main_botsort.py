# -*- coding: utf-8 -*-
"""BoT-SORT with real camera-motion compensation (CMC) on MOT17: is the accuracy cost caused by camera motion?

Motivation
----------
Per sequence (eval_uncertainty), almost all of the plugin's HOTA cost lies in MOT17-13
(vehicle-mounted, turning) and MOT17-10 (hand-held, at night): the two sequences
with strong camera motion, where a constant-velocity prediction fails in image
coordinates; jitter barely drops there either (2% / 5%). Enlarging R means
trusting the prediction more, which costs when the prediction is wrong.
BoT-SORT has its own CMC (it estimates the camera motion and moves the predicted
boxes before matching). This script turns it on and reads the real images.
The BoT-SORT results in Table II come from this script, with ECC on; control_botsort_identity_cmc runs
the same variants with CMC replaced by the identity (no images read) and is kept
as a control.

Variants (MOT17 half-val, seven sequences)
------------------------------------------
    vanilla_cmc  original BoT-SORT, ReID off, CMC = BoxMOT's default ECC (reads images)
    base_cmc     zero-gain GatedBotSort + the same ECC; must be byte-identical to vanilla_cmc
    tri1_cmc     three-signal gains (λ=6.4, μ=1.0, k=2.2, carried over unchanged) + the same ECC

ECC is deterministic (no RANSAC), so the byte-for-byte self-check is possible.
Everything else (detection files, gains, evaluation) is as in control_botsort_identity_cmc_owned.

Usage
-----
  python experiments/main_botsort.py                     # MOT17
  python experiments/main_botsort.py --dataset mot20     # MOT20 (four static-camera sequences)
  python tools/eval_hota.py --tag main_botsort_mot17 --half-val --dataset mot17
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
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

CMC_METHOD = "ecc"                                           # defaults of BoxMOT's BotSort
VARIANTS = [
    ("vanilla_cmc", "original BoT-SORT (ReID off, ECC on)", dict(), None, True),
    ("base_cmc", "zero-gain GatedBotSort + ECC (self-check: must be byte-identical to vanilla_cmc)",
     dict(), None, False),
    ("tri1_cmc", "①+②+③ gains + ECC", dict(WORK_POINT), "ioi", False),
]


def make_cmc():
    from boxmot.motion.cmc import get_cmc_method
    return get_cmc_method(CMC_METHOD)()


def make_vanilla(frame_rate: int):
    from boxmot.trackers.botsort.botsort import BotSort
    t = BotSort(None, "cpu", False, frame_rate=frame_rate, with_reid=False, cmc_method=CMC_METHOD)
    t.cmc = make_cmc()
    return t


def run_sequence(seq: str, out_path: Path, kwargs: dict, proxy: str | None, is_vanilla: bool,
                 *, cfg: dict | None = None, cache: dict | None = None) -> list:
    import cv2
    from glidemot.gated_botsort import GatedBotSort, reset_botsort_ids
    from glidemot.gated_bytetrack import GatedSTrack

    if cfg is None:
        cfg = DATASETS["mot17"]
    if cache is None:
        cache = {}
    io = cfg["io"]
    info = io.read_seqinfo(seq)
    lo, hi = io.half_val_range(seq)
    dets_by_frame = io.load_yolox_detections(seq, tag=cfg["det_tag"], variant="main", frame_range=(lo, hi))
    img_dir = io.seq_dir(seq) / "img1"
    reset_botsort_ids()
    if is_vanilla:
        tracker = make_vanilla(info["fps"])
        disp_by_frame = ovl_by_frame = None
    else:
        tracker = GatedBotSort(frame_rate=info["fps"], **kwargs)
        # replace the identity stub: the only change in this experiment
        tracker.cmc = make_cmc()
        disp_by_frame, ovl_by_frame = sequence_signals(cfg, seq, dets_by_frame, kwargs, proxy, cache)
    rows = []
    for f in range(lo, hi + 1):
        img = cv2.imread(str(img_dir / f"{f:06d}.jpg"))
        if img is None:
            raise FileNotFoundError(img_dir / f"{f:06d}.jpg")
        dets = dets_by_frame.get(f, np.zeros((0, 6), dtype=np.float64))
        if disp_by_frame is not None:
            e = disp_by_frame.get(f)
            tracker.set_dispersion(e[0] if e is not None else np.zeros(len(dets)))
        if ovl_by_frame is not None:
            o = ovl_by_frame.get(f)
            tracker.set_overlap(o if o is not None else np.zeros(len(dets)))
        out = tracker.update(dets, img)
        if out is None or len(out) == 0:
            continue
        for row in out:
            rows.append([f, row[4], row[0], row[1], row[2], row[3], row[5]])
    io.write_mot_results(out_path, rows)
    return [] if is_vanilla else list(GatedSTrack.r_scale_log)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--seqs", type=str, default="")
    ap.add_argument("--dataset", type=str, default="mot17", choices=sorted(DATASETS))
    ap.add_argument("--tag", type=str, default="", help="output folder name, default main_botsort_<dataset>")
    ap.add_argument("--only", type=str, default="", help="run only these variants (comma-separated)")
    ap.add_argument("--lambdas", type=str, default="",
                    help="Comma-separated disp_gain values for tri1_cmc. Other gains and ECC stay fixed.")
    args = ap.parse_args()
    cfg = DATASETS[args.dataset]
    io, det_tag = cfg["io"], cfg["det_tag"]
    cache = {}
    tag = args.tag or f"main_botsort_{args.dataset}"
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()] or list(cfg["seqs"])
    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    variants = [v for v in VARIANTS if not picked or v[0] in picked]
    for lam in (float(v) for v in args.lambdas.split(",") if v.strip()):
        variants.append((f"tri1_cmc_l{lam:g}", f"①+②+③, λ={lam:g} + ECC", dict(WORK_POINT, disp_gain=lam),
                         "ioi", False))
    run_dir = RUNS_ROOT / tag
    if not variants:
        raise SystemExit("no variant selected")
    results = prior_variants(run_dir, seqs, args.iou_thr, host="botsort", dataset=args.dataset,
                             cmc=f"boxmot {CMC_METHOD} (real images)", work_point=WORK_POINT)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"host=BoT-SORT (motion-only, CMC={CMC_METHOD}) | {args.dataset.upper()} half-val | "
          f"detections={det_tag} | clusters={CLUSTER_MODE} | gains {WORK_POINT}\n", flush=True)
    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}
    hashes = {}
    base_rj = base_lag = None
    if "base_cmc" in results:
        base_rj = results["base_cmc"]["overall"]["RJ_mean"]
        base_lag = results["base_cmc"]["lag"]["Lag_mean"]
    for name, note, kw, proxy, is_vanilla in variants:
        t0 = time.time()
        r_logs = []
        for seq in seqs:
            r_logs += run_sequence(seq, run_dir / name / f"{seq}.txt", kw, proxy, is_vanilla,
                                   cfg=cfg, cache=cache)
            print(f"    {name} {seq} done ({time.time() - t0:.0f}s)", flush=True)
        hashes[name] = {s: md5(run_dir / name / f"{s}.txt") for s in seqs}
        per_stab, per_lag = {}, {}
        for s in seqs:
            pred = io.read_mot_results(run_dir / name / f"{s}.txt")
            per_stab[s] = sm.evaluate_sequence(pred, gts[s], args.iou_thr)
            per_lag[s] = lg.sequence_lag(pred, gts[s], args.iou_thr)
        overall, lag = sm.aggregate(per_stab), lg.aggregate_lag(per_lag)
        rj = overall["RJ_mean"]
        if name == "base_cmc":
            base_rj, base_lag = rj, lag["Lag_mean"]
        drop = (1.0 - rj / base_rj) * 100.0 if base_rj else float("nan")
        net = lag["Lag_mean"] - base_lag if base_lag is not None else float("nan")
        r = np.asarray(r_logs, dtype=float)
        results[name] = {"note": note, "kwargs": kw, "proxy": proxy, "cmc": CMC_METHOD,
                         "r_scale_mean": float(r.mean()) if len(r) else float("nan"), "n_kf_updates": int(len(r)),
                         "rj_drop_pct": float(drop), "net_lag_vs_base": float(net), "md5": hashes[name],
                         "per_seq": per_stab, "overall": overall, "lag": lag}
        print(f"  {name:12s} R̄={results[name]['r_scale_mean']:7.3f}  RJ={rj:.4f}  Δjitter={drop:+.2f}%  "
              f"Lag={lag['Lag_mean']:+.3f}  net={net:+.3f}", flush=True)
    if "base_cmc" in hashes and "vanilla_cmc" in hashes:
        same = hashes["base_cmc"] == hashes["vanilla_cmc"]
        results["base_cmc"]["byte_identical_to_vanilla_cmc"] = bool(same)
        print(f"\n  self-check, base_cmc == vanilla_cmc byte for byte: {'✅' if same else '❌'}")
        if not same:
            raise SystemExit("Zero-gain BoT-SORT differs from the unmodified ECC host.")
    with open(run_dir / "stability.json", "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"host": "botsort", "dataset": args.dataset, "seqs": seqs, "iou_thr": args.iou_thr,
                              "detections": det_tag, "with_reid": False,
                              "cmc": f"boxmot {CMC_METHOD} (real images)",
                              "tracker_params": "BoT-SORT official defaults", "protocol": "half-val",
                              "work_point": WORK_POINT},
                   "variants": results}, fp, indent=2, ensure_ascii=False)
    print(f"written: {run_dir / 'stability.json'}\nnext: python tools/eval_hota.py --tag {tag} "
          f"--half-val --dataset {args.dataset}")


if __name__ == "__main__":
    main()
