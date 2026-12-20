# -*- coding: utf-8 -*-
"""BoT-SORT host with identity camera-motion compensation (the identity-CMC control).

The paper's BoT-SORT results (Table II) run with BoxMOT's default ECC camera-motion
compensation, see experiments/main_botsort.py. This script runs the same
comparison with the CMC replaced by an identity transform, which needs no images.
Section VI compares the two on the sequences with strong camera motion.

Variants
--------
  vanilla  unmodified BoT-SORT (ReID off, identity CMC): reference for the self-check
  base     GatedBotSort with all gains 0; must be byte-identical to vanilla
  tri1     GatedBotSort with the three signals and the MOT17 gains (λ=6.4, μ=1.0, k=2.2)

The tracker parameters are BoT-SORT's own defaults in BoxMOT, not ByteTrack's
TRACKER_KWARGS: the plug-in does not change the host's configuration, and every
comparison is a host against the same host with GlideMOT.

Usage
-----
  python experiments/control_botsort_identity_cmc.py --dataset mot17
  python experiments/control_botsort_identity_cmc.py --dataset mot20
  python tools/eval_hota.py --tag control_botsort_identity_cmc_mot17_owned --half-val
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
from glidemot.gated_botsort import (GatedBotSort,            # noqa: E402
                                    _IdentityCMC,
                                    reset_botsort_ids)
from glidemot.gated_bytetrack import GatedSTrack             # noqa: E402
from experiments._shared.signals import DATASETS, sequence_signals             # noqa: E402
from experiments._shared import CLUSTER_MODE, WORK_POINT              # noqa: E402

# (variant name, note, kwargs, overlap proxy, unmodified BoT-SORT class?)
VARIANTS = [
    ("vanilla", "unmodified BoT-SORT (ReID off, identity CMC)", dict(), None, True),
    ("base", "GatedBotSort, zero gains (self-check: must equal vanilla byte for byte)",
     dict(), None, False),
    ("tri1", "①+②+③ (MOT17 gains, unchanged)", dict(WORK_POINT), "ioi", False),
]


def _make_vanilla(frame_rate: int):
    """Unmodified BoT-SORT with ReID off and the identity CMC: the reference for the self-check.

    It uses the same identity CMC as the gated tracker. ECC on the placeholder
    image would behave unpredictably and break the byte-for-byte check.
    """
    from boxmot.trackers.botsort.botsort import BotSort
    t = BotSort(None, "cpu", False, frame_rate=frame_rate, with_reid=False)
    t.cmc = _IdentityCMC()
    return t


def run_sequence(seq: str, out_path: Path, kwargs: dict, proxy: str | None, is_vanilla: bool,
                 *, cfg: dict | None = None, cache: dict | None = None) -> list:
    """Run one sequence (half-val frames), write the result file and return the logged R scales."""
    if cfg is None:
        cfg = DATASETS["mot17"]
    if cache is None:
        cache = {}
    io = cfg["io"]
    info = io.read_seqinfo(seq)
    lo, hi = io.half_val_range(seq)
    dets_by_frame = io.load_yolox_detections(seq, tag=cfg["det_tag"], variant="main",
                                             frame_range=(lo, hi))
    # MOT20 image sizes differ per sequence, so they are read from seqinfo
    dummy_img = np.zeros((info["height"], info["width"], 3), dtype=np.uint8)

    reset_botsort_ids()          # botsort has its own BaseTrack._count
    if is_vanilla:
        tracker = _make_vanilla(info["fps"])
        disp_by_frame = ovl_by_frame = None
    else:
        tracker = GatedBotSort(frame_rate=info["fps"], **kwargs)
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
                    help="extra variants tri1_l<λ>: only disp_gain changed, the other gains as in tri1 "
                         "(λ sensitivity on this host)")
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    io, det_tag = cfg["io"], cfg["det_tag"]
    cache = {}
    seqs = ([s.strip() for s in args.seqs.split(",") if s.strip()]
            or list(cfg["seqs"]))
    # default output folder (owned clusters)
    tag = args.tag or f"control_botsort_identity_cmc_{args.dataset}_owned"

    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    variants = [v for v in VARIANTS if not picked or v[0] in picked]
    for lam in (float(v) for v in args.lambdas.split(",") if v.strip()):
        variants.append((f"tri1_l{lam:g}", f"①+②+③, λ={lam:g}",
                         dict(WORK_POINT, disp_gain=lam), "ioi", False))

    run_dir = RUNS_ROOT / tag
    if not variants:
        raise SystemExit("no variant selected")
    results = prior_variants(run_dir, seqs, args.iou_thr, host="botsort", dataset=args.dataset,
                             cmc="identity(no image)")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"host=BoT-SORT (ReID off, identity CMC) | dataset={args.dataset} | "
          f"detections={det_tag} | {len(seqs)} sequences | clusters={CLUSTER_MODE}")
    print(f"gains from MOT17, not re-tuned: {WORK_POINT}\n")

    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}
    hashes_by_variant = {}
    base_rj = base_lag = None
    if "base" in results:
        base_rj = results["base"]["overall"]["RJ_mean"]
        base_lag = results["base"]["lag"]["Lag_mean"]

    print(f"  {'variant':10s} {'mean r':>9s} {'RJ':>8s} {'drop %':>8s} "
          f"{'Lag (fr)':>9s} {'ΔLag':>8s}")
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
        if name == "base":
            base_rj, base_lag = rj, lag["Lag_mean"]
        drop = (1.0 - rj / base_rj) * 100.0 if base_rj else float("nan")
        net = lag["Lag_mean"] - base_lag if base_lag is not None else float("nan")
        r = np.asarray(r_logs, dtype=float)

        results[name] = {
            "note": note, "kwargs": kw, "proxy": proxy,
            "r_scale_mean": float(r.mean()) if len(r) else float("nan"),
            "n_kf_updates": int(len(r)),
            "rj_drop_pct": float(drop), "net_lag_vs_base": float(net),
            "md5": hashes_by_variant[name],
            "per_seq": per_stab, "overall": overall, "lag": lag,
        }
        rm = results[name]["r_scale_mean"]
        print(f"  {name:10s} {rm:9.4f} {rj:8.4f} {drop:+8.2f} "
              f"{lag['Lag_mean']:+9.3f} {net:+8.3f}")

    # self-check: base (zero gains) must be byte-identical to vanilla (unmodified class)
    if "vanilla" in hashes_by_variant and "base" in hashes_by_variant:
        same = hashes_by_variant["base"] == hashes_by_variant["vanilla"]
        results["base"]["byte_identical_to_vanilla"] = bool(same)
        print(f"\n  self-check, base == unmodified host byte for byte: {'✅ pass' if same else '❌ differs'}")
        if not same:
            raise SystemExit("zero gains differ from the unmodified tracker: "
                             "the BoT-SORT integration is wrong, stopping")

    stab_path = run_dir / "stability.json"
    with open(stab_path, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"host": "botsort", "dataset": args.dataset,
                              "seqs": seqs, "iou_thr": args.iou_thr,
                              "detections": det_tag,
                              "association_detection_pool":
                                  "main(conf>=0.10,NMS=0.70)",
                              "with_reid": False, "cmc": "identity(no image)",
                              "tracker_params": "BoT-SORT official defaults",
                              "protocol": "half-val"},
                   "variants": results}, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {stab_path}")
    print(f"next: python tools/eval_hota.py --dataset {args.dataset} "
          f"--half-val --tag {tag} --variants {','.join(results)}")


if __name__ == "__main__":
    main()
