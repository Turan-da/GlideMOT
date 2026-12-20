# -*- coding: utf-8 -*-
"""One Euro with β > 0: a grid over (min_cutoff, β), matched to GlideMOT's jitter reduction
(Table III (a), One Euro row).

With β = 0 the cutoff of the One Euro filter is constant and the filter reduces
to an EMA; the mechanism that lowers its lag for fast motion (cutoff =
min_cutoff + β·|ẋ|) only acts with β > 0. As in the One Euro paper (Casiez et
al., CHI 2012), the settings are compared at the same jitter reduction: the
target is GlideMOT's (7.55% on MOT17, 10.00% on MOT20), and on each β curve the
min_cutoff that reaches it is interpolated on a log axis.

Protocol
--------
* The smoother is applied to the output of base in control_rules_smoothers (host ByteTrack, half-val).
* d_cutoff is fixed at 1 Hz (the default of the One Euro paper).
* RJ and Lag as in eval_lag (IoU 0.5, segments of at least 20 frames, GT speed at least 0.5 px/frame).
* Speed in px/s (dt = 1/fps); pedestrians move at about 100-900 px/s, so β = 0.01 adds about 1-9 Hz.

Table III uses oe_c3.8_b0.1 on MOT17 and oe_c2.86_b0.3 on MOT20, two points
added to the grid with --extra.

Usage
-----
  python experiments/control_oneeuro_beta.py --dataset mot17
  python experiments/control_oneeuro_beta.py --dataset mot17 --extra 3.8:0.1
  python experiments/control_oneeuro_beta.py --dataset mot20
  python experiments/control_oneeuro_beta.py --dataset mot20 --extra 2.86:0.3
  python tools/eval_hota.py --tag control_oneeuro_beta_mot17 --half-val --variants oe_c3.8_b0.1
  python tools/eval_hota.py --tag control_oneeuro_beta_mot20 --dataset mot20 --half-val --variants oe_c2.86_b0.3
"""
from __future__ import annotations

import argparse
import json
import sys
from tempfile import TemporaryDirectory
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import require_tracks  # noqa: E402

from glidemot import lag_metric as lg                      # noqa: E402
from glidemot import mot17_io, mot20_io                    # noqa: E402
from glidemot import stability_mot as sm                   # noqa: E402
from glidemot.output_smoothers import make_smoother        # noqa: E402

DATASETS = {
    "mot17": dict(io=mot17_io, seqs=mot17_io.FRCNN_TRAIN_SEQS,
                  base_dir="control_rules_smoothers_mot17/base"),
    "mot20": dict(io=mot20_io, seqs=mot20_io.TRAIN_SEQS,
                  base_dir="control_rules_smoothers_mot20/base"),
}

# GlideMOT's RJ (the target of the jitter matching) per cluster mode; owned is the paper's
# (main_bytetrack_mot17_owned, main_bytetrack_mot20_owned).
# One Euro smooths only the output of base, which does not depend on the cluster mode:
# the grid results are shared, only the target and the matched points change.
OURS_RJ = {
    "raw":   {"mot17": 2.5130, "mot20": 1.0983521934461773},
    "owned": {"mot17": 2.5087, "mot20": 1.1103},
}

# grid: min_cutoff from 1 Hz (the default of the One Euro paper) to 12 Hz
# (the β = 0 value of control_rules_smoothers closest to GlideMOT's jitter);
# the β = 0 column is recomputed, so that every point uses the same code and thresholds
MIN_CUTOFFS = (1.0, 2.0, 3.0, 5.0, 8.0, 12.0)
BETAS = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3)


def vname(fc: float, beta: float) -> str:
    return f"oe_c{fc:g}_b{beta:g}"


def smooth_variant(io, seqs, base_dir: Path, out_dir: Path, fc: float, beta: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        info = io.read_seqinfo(seq)
        pred = io.read_mot_results(base_dir / f"{seq}.txt")
        smoother = make_smoother("oneeuro", fps=float(info["fps"]),
                                 min_cutoff=fc, beta=beta, d_cutoff=1.0)
        rows = []
        for f in sorted(pred.keys()):
            for tid in sorted(pred[f].keys()):
                box = smoother.smooth(f, int(tid), pred[f][tid])
                rows.append([f, tid, box[0], box[1], box[2], box[3], 1.0])
        io.write_mot_results(out_dir / f"{seq}.txt", rows)


def evaluate_dir(io, seqs, gts, d: Path, iou_thr, min_len, min_speed) -> dict:
    per_lag, per_stab = {}, {}
    for s in seqs:
        pred = io.read_mot_results(d / f"{s}.txt")
        per_lag[s] = lg.sequence_lag(pred, gts[s], iou_thr, min_len, min_speed)
        per_stab[s] = sm.evaluate_sequence(pred, gts[s], iou_thr)
    lag = lg.aggregate_lag(per_lag)
    stab = sm.aggregate(per_stab)
    return {"lag": lag, "stability": stab}


def keep_tracks(staged: Path, dest: Path) -> None:
    """Install only a new result, or reuse an identical set of previously saved tracks."""
    if not dest.exists():
        staged.rename(dest)
        return
    if (not dest.is_dir() or {p.name for p in staged.glob("*.txt")} != {p.name for p in dest.glob("*.txt")}
            or any(p.read_bytes() != (dest / p.name).read_bytes() for p in staged.glob("*.txt"))):
        raise FileExistsError(f"Different tracks already exist in {dest}. Use a fresh GLIDEMOT_RUNS_ROOT.")


def interp_matched(rows: list, target_drop: float):
    """Interpolate, on one curve with fixed β, the min_cutoff (log axis) at which the jitter drop equals the target.

    rows: [(fc, drop, lag)] sorted by fc; drop decreases as fc grows (a higher cutoff
    smooths less). Returns (fc*, lag*), or None if the target is outside the curve's range.
    """
    rows = sorted(rows)
    # a grid point within ±0.05 percentage points of the target is used directly, without interpolation
    for fc, d, l in rows:
        if abs(d - target_drop) <= 0.05:
            return float(fc), float(l)
    for (f0, d0, l0), (f1, d1, l1) in zip(rows[:-1], rows[1:]):
        lo, hi = min(d0, d1), max(d0, d1)
        if lo - 1e-9 <= target_drop <= hi + 1e-9 and d0 != d1:
            t = (target_drop - d0) / (d1 - d0)
            fc = float(np.exp(np.log(f0) + t * (np.log(f1) - np.log(f0))))
            return fc, float(l0 + t * (l1 - l0))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="mot17", choices=sorted(DATASETS))
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--min-len", type=int, default=20)
    ap.add_argument("--min-speed", type=float, default=0.5)
    ap.add_argument("--keep-within", type=float, default=2.0,
                    help="keep result files only for points within ± this many percentage points "
                         "of the target jitter drop. Existing tracks are preserved.")
    ap.add_argument("--only", type=str, default="", help="comma-separated variant names (for debugging)")
    ap.add_argument("--extra", type=str, default="",
                    help="extra points outside the grid, e.g. '4.1:0.1,4.3:0.1' (fcmin:β); "
                         "only these points are run and merged into the existing json. "
                         "With --match-only and an empty --extra, no point is run "
                         "and the matching is recomputed from the existing grid")
    ap.add_argument("--match-only", action="store_true",
                    help="run no smoothing: recompute the jitter-matched points from the existing grid results "
                         "for the target of the current cluster mode, and write them")
    ap.add_argument("--mode", type=str, default="owned", choices=sorted(OURS_RJ),
                    help="cluster mode of GlideMOT's results: sets the target RJ, the eval_lag json that is read "
                         "and the control_oneeuro_beta json that is written "
                         "(owned: *_owned.json, the paper's; raw: no suffix)")
    args = ap.parse_args()
    if args.match_only and args.extra:
        ap.error("--match-only cannot be used with --extra")

    cfg = DATASETS[args.dataset]
    io, seqs = cfg["io"], list(cfg["seqs"])
    runs = RUNS_ROOT
    base_dir = runs / cfg["base_dir"]
    require_tracks(base_dir, seqs)
    tag = f"control_oneeuro_beta_{args.dataset}"
    sfx = "" if args.mode == "raw" else f"_{args.mode}"
    ours_dir = runs / f"main_bytetrack_{args.dataset}{sfx}" / "tri1"
    if args.iou_thr != 0.5:
        require_tracks(ours_dir, seqs)
    # variant folders are named by (fcmin, β) and do not depend on the cluster mode; the modes share one folder
    run_dir = runs / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}

    print(f"dataset={args.dataset} | clusters={args.mode} | {len(seqs)} sequences | base={cfg['base_dir']}")
    t0 = time.time()
    base = evaluate_dir(io, seqs, gts, base_dir, args.iou_thr, args.min_len, args.min_speed)
    base_rj, base_lag = base["stability"]["RJ_mean"], base["lag"]["Lag_mean"]
    ours_rj = OURS_RJ[args.mode][args.dataset]
    if args.iou_thr != 0.5:
        # Re-score the target at the requested threshold, keeping the paper default unchanged.
        ours_rj = sm.aggregate({s: sm.evaluate_sequence(io.read_mot_results(ours_dir / f"{s}.txt"),
                                                       gts[s], args.iou_thr) for s in seqs})["RJ_mean"]
    target = (1.0 - ours_rj / base_rj) * 100.0
    print(f"base RJ={base_rj:.4f} Lag={base_lag:+.3f}  ({time.time()-t0:.0f}s)")
    print(f"target jitter drop (GlideMOT, tri1, {args.mode}) = {target:+.2f}%\n")

    # references: GlideMOT and the jitter-matched EMA, from eval_lag
    ref = {}
    p27 = runs / f"eval_lag_{args.dataset}{sfx}.json"
    ema_key = {"raw": "ema_a077",
               "owned": {"mot17": "ema_a0767", "mot20": "ema_a0777"}[args.dataset]}[args.mode]
    if p27.exists():
        lag_run = json.loads(p27.read_text(encoding="utf-8"))
        lag_cfg = lag_run["config"]
        compatible = (lag_cfg.get("iou_thr") == args.iou_thr and lag_cfg.get("min_len") == args.min_len
                      and lag_cfg.get("min_speed") == args.min_speed and set(lag_cfg.get("seqs", [])) == set(seqs))
        v27 = lag_run["variants"] if compatible else {}
        for k in ("ours_tri1", ema_key):
            if k in v27:
                ref[k] = {"rj_drop_pct": v27[k]["rj_drop_pct"],
                          "net_lag_vs_base": v27[k]["net_lag_vs_base"]}
                print(f"  reference {k:10s} jitter drop {v27[k]['rj_drop_pct']:+6.2f}%  "
                      f"added lag {v27[k]['net_lag_vs_base']:+.3f} frames")
    print()

    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    out = runs / f"{tag}{sfx}.json"
    results = {}
    grid = [(fc, beta) for beta in BETAS for fc in MIN_CUTOFFS]
    if args.extra or args.match_only:
        # --extra / --match-only: run only the given points, and read the existing grid results back for the matching.
        # Without a json for this cluster mode yet, the grid is taken from the raw json
        # (grid results do not depend on the mode).
        grid = [(float(a), float(b)) for a, b in
                (p.split(":") for p in args.extra.split(",") if p.strip())]
    if picked - {vname(fc, beta) for fc, beta in grid}:
        ap.error("--only must name points from the selected grid.")
    if args.extra or args.match_only or out.exists():
        seed = out if out.exists() else runs / f"{tag}.json"
        if seed.exists():
            previous = json.loads(seed.read_text(encoding="utf-8"))
            config = previous["config"]
            if (set(config["seqs"]) != set(seqs) or config["iou_thr"] != args.iou_thr
                    or config["min_len"] != args.min_len or config["min_speed"] != args.min_speed
                    or config["base_rj"] != base_rj or config["base_lag"] != base_lag):
                raise ValueError(f"Incompatible grid in {seed}. Use a fresh GLIDEMOT_RUNS_ROOT.")
            results = previous["variants"]
            print(f"  existing grid results: {len(results)} points, from {seed.name}")
        elif args.match_only and not grid:
            raise FileNotFoundError(f"No saved grid for {tag}. Run the default grid first.")
    print(f"  {'variant':16s} {'fcmin':>6s} {'β':>6s} {'RJ':>8s} {'drop %':>8s} "
          f"{'Lag':>8s} {'ΔLag':>8s} {'segments':>11s} {'time':>5s}")
    for fc, beta in grid:
        name = vname(fc, beta)
        if picked and name not in picked:
            continue
        t1 = time.time()
        with TemporaryDirectory(dir=run_dir, prefix="_oneeuro_") as tmp:
            d = Path(tmp) / name
            smooth_variant(io, seqs, base_dir, d, fc, beta)
            ev = evaluate_dir(io, seqs, gts, d, args.iou_thr, args.min_len, args.min_speed)
            rj = ev["stability"]["RJ_mean"]
            drop = (1.0 - rj / base_rj) * 100.0
            keep = abs(drop - target) <= args.keep_within
            if keep:
                keep_tracks(d, run_dir / name)
        net = ev["lag"]["Lag_mean"] - base_lag
        results[name] = {"min_cutoff": fc, "beta": beta, "d_cutoff": 1.0,
                         "rj_drop_pct": float(drop), "net_lag_vs_base": float(net),
                         **ev}
        print(f"  {name:16s} {fc:6g} {beta:6g} {rj:8.4f} {drop:+8.2f} "
              f"{ev['lag']['Lag_mean']:+8.3f} {net:+8.3f} "
              f"{int(ev['lag']['n_seg_used']):5d}/{int(ev['lag']['n_seg_total']):5d} "
              f"{time.time()-t1:4.0f}s")
        results[name]["files_kept"] = keep

    # ---- jitter matching: one curve per β, interpolated to drop = target, giving (fcmin*, lag*)
    print(f"\njitter-matched points ({target:+.2f}%), per β:")
    matched = {}
    betas_present = sorted({v["beta"] for v in results.values()})
    for beta in betas_present:
        rows = [(v["min_cutoff"], v["rj_drop_pct"], v["net_lag_vs_base"])
                for v in results.values() if v["beta"] == beta]
        if len(rows) < 2:
            continue
        m = interp_matched(rows, target)
        if m is None:
            drops = [r[1] for r in rows]
            print(f"  β={beta:<6g} target outside the range (jitter drop at this β: "
                  f"{min(drops):+.2f}% … {max(drops):+.2f}%)")
            matched[str(beta)] = None
            continue
        fc_star, lag_star = m
        line = f"  β={beta:<6g} fcmin*={fc_star:6.2f} Hz  added lag*={lag_star:+.3f} frames"
        if "ours_tri1" in ref and ref["ours_tri1"]["net_lag_vs_base"] > 0:
            line += f"  = {lag_star / ref['ours_tri1']['net_lag_vs_base']:.2f}× GlideMOT's"
        if ema_key in ref:
            line += f"  = jitter-matched EMA ({ema_key}) × {lag_star / ref[ema_key]['net_lag_vs_base']:.2f}"
        print(line)
        matched[str(beta)] = {"min_cutoff_star": fc_star, "net_lag_star": lag_star}

    ok = {k: v for k, v in matched.items() if v}
    if ok:
        kb = min(ok, key=lambda k: ok[k]["net_lag_star"])
        print(f"\n  → lowest added lag at the same jitter: β = {kb}, fcmin*={ok[kb]['min_cutoff_star']:.2f} Hz, "
              f"added lag {ok[kb]['net_lag_star']:+.3f} frames")

    with open(out, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {"dataset": args.dataset, "seqs": seqs, "cluster_mode": args.mode,
                              "ours_rj": ours_rj, "ema_ref": ema_key,
                              "base_dir": cfg["base_dir"], "iou_thr": args.iou_thr,
                              "min_len": args.min_len, "min_speed": args.min_speed,
                              "d_cutoff": 1.0, "min_cutoffs": MIN_CUTOFFS, "betas": BETAS,
                              "speed_unit": "px/s (dt=1/fps)",
                              "target_rj_drop_pct": target,
                              "base_rj": base_rj, "base_lag": base_lag},
                   "reference": ref, "matched_by_beta": matched,
                   "variants": results}, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {out}   total time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
