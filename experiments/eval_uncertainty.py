# -*- coding: utf-8 -*-
"""Uncertainty of the main results, and two checks.

1. Common-pair RJ (Table II (a), column "on common pairs" and the Jaccard
   overlap; Table S3). Jitter is compared only on the frame pairs where host and
   GlideMOT follow the same GT box (the `restrict` option of stability_mot). The
   denominator is then the same for both, so the difference can only come from
   the boxes they output. The interval computed here resamples frame pairs
   within each sequence; the interval printed in the paper resamples GT identities.
2. Further bootstrap intervals, not printed in the paper (it gives the paired
   intervals over GT identities and the per-sequence ranges of Table II (b) instead):
   ΔLag, segments resampled within each sequence, independently for the two
   methods; ΔHOTA, sequences resampled, paired, from TrackEval's per-sequence
   HOTA (pedestrian_detailed.csv). 1000 resamples, 2.5 / 97.5 percentiles.
3. Lag resolution (Section IV): the host output is delayed by known fractions
   of a frame, δ ∈ {0.02, 0.05, 0.1, 0.2, 0.5}, by linear interpolation,
   box'(t) = (1−δ)·box(t) + δ·box(t−1), and Lag is measured again.
4. md5 check (Section III): BoxMOT's ByteTrack on the same detections must give
   the same files as zero-gain GatedByteTrack (main_bytetrack_mot17_owned/base).

Output: runs/eval_uncertainty/uncertainty.json

Usage
-----
  python experiments/eval_uncertainty.py
  python experiments/eval_uncertainty.py --n-boot 1000 --skip-md5 --skip-lagres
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
from glidemot.run_inputs import require_tracks  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import mot17_io as io17                       # noqa: E402
from glidemot import mot20_io as io20                       # noqa: E402
from glidemot import stability_mot as sm                    # noqa: E402
from glidemot import lag_metric as lm                       # noqa: E402
from glidemot.boxmot_bridge import get_tracker_class, reset_track_ids  # noqa: E402

RUNS = RUNS_ROOT
OUT_DIR = RUNS / "eval_uncertainty"

# the six host-dataset pairs of Table II: (run folder, host variant, GlideMOT variant, dataset)
PAIRS = {
    "bytetrack_mot17": ("main_bytetrack_mot17_owned", "base", "tri1", "mot17"),
    "bytetrack_mot20": ("main_bytetrack_mot20_owned", "base", "tri1", "mot20"),
    # BoT-SORT as in Table II: BoxMOT's default ECC camera-motion compensation (main_botsort);
    # the identity-CMC runs (control_botsort_identity_cmc) are a control
    "botsort_mot17": ("main_botsort_mot17", "base_cmc", "tri1_cmc", "mot17"),
    "botsort_mot20": ("main_botsort_mot20", "base_cmc", "tri1_cmc", "mot20"),
    "ocsort_mot17": ("main_ocsort_mot17_owned", "base_kfout", "tri1_kfout", "mot17"),
    "ocsort_mot20": ("main_ocsort_mot20_owned", "base_kfout", "tri1_kfout", "mot20"),
}
# jitter-matched output smoothers on ByteTrack: their ΔLag intervals
SMOOTHERS = {
    "mot17": {"ema": "control_rules_smoothers_mot17/ema_a0767", "oneeuro": "control_oneeuro_beta_mot17/oe_c3.8_b0.1"},
    "mot20": {"ema": "control_rules_smoothers_mot20/ema_a0777", "oneeuro": "control_oneeuro_beta_mot20/oe_c2.86_b0.3"},
}
DELAYS = [0.02, 0.05, 0.1, 0.2, 0.5]


def io_of(ds: str):
    return io17 if ds == "mot17" else io20


def seqs_of(ds: str):
    return list(io17.FRCNN_TRAIN_SEQS) if ds == "mot17" else list(io20.TRAIN_SEQS)


def check_tracks():
    for run, host, ours, ds in PAIRS.values():
        for variant in (host, ours):
            require_tracks(RUNS / run / variant, seqs_of(ds))
    for ds, variants in SMOOTHERS.items():
        for folder in variants.values():
            require_tracks(RUNS / folder, seqs_of(ds))


def load_pred(path: Path):
    pred = io17.read_mot_results(path)
    if not pred:
        raise ValueError(f"No track rows in {path}")
    return pred


def load_gt(ds: str, seq: str):
    io = io_of(ds)
    return io.load_gt(seq, io.half_val_range(seq))


# ---------------------------------------------------------------------------
# 1 + 2a common-pair RJ and its paired bootstrap
def rj_pairs(pred, gt, iou_thr=0.5):
    """Return {pair_key: rj}: the RJ value of every frame pair that counts, keyed by (prev_f, tid, gid)."""
    pairs_by_frame = sm.match_all_frames(pred, gt, iou_thr)
    own = sm.admissible_pairs(pairs_by_frame)
    vals = {}
    for prev_f, tid, gid in own:
        cur_f = prev_f + 1
        dp = 0.5 * (pred[cur_f][tid][:2] + pred[cur_f][tid][2:]) - 0.5 * (pred[prev_f][tid][:2] + pred[prev_f][tid][2:])
        dg = 0.5 * (gt[cur_f][gid][:2] + gt[cur_f][gid][2:]) - 0.5 * (gt[prev_f][gid][:2] + gt[prev_f][gid][2:])
        vals[(prev_f, tid, gid)] = float(np.linalg.norm(dp - dg))
    return vals


def paired_rj(run: str, base_v: str, ours_v: str, ds: str, n_boot: int, rng) -> dict:
    per_seq = {}
    for seq in seqs_of(ds):
        gt = load_gt(ds, seq)
        pb = load_pred(RUNS / run / base_v / f"{seq}.txt")
        po = load_pred(RUNS / run / ours_v / f"{seq}.txt")
        vb, vo = rj_pairs(pb, gt), rj_pairs(po, gt)
        # common pairs: both methods follow the same GT identity over the same frame pair (prev_f, gid);
        # track ids may differ
        kb = {(k[0], k[2]): v for k, v in vb.items()}
        ko = {(k[0], k[2]): v for k, v in vo.items()}
        common = sorted(set(kb) & set(ko))
        if not common:
            raise ValueError(f"No common frame pairs for {run}/{seq}: {base_v} vs {ours_v}")
        per_seq[seq] = dict(
            sys_base=float(np.mean(list(vb.values()))), sys_ours=float(np.mean(list(vo.values()))),
            n_base=len(vb), n_ours=len(vo), n_common=len(common),
            mech_base=float(np.mean([kb[k] for k in common])), mech_ours=float(np.mean([ko[k] for k in common])),
            _cb=np.array([kb[k] for k in common]), _co=np.array([ko[k] for k in common]),
        )
    sys_drop = 100 * (1 - np.mean([v["sys_ours"] for v in per_seq.values()])
                          / np.mean([v["sys_base"] for v in per_seq.values()]))
    mech_drop = 100 * (1 - np.mean([v["mech_ours"] for v in per_seq.values()])
                           / np.mean([v["mech_base"] for v in per_seq.values()]))
    # paired bootstrap: common frame pairs resampled within each sequence, the same indices for both methods
    boots = []
    for _ in range(n_boot):
        mb, mo = [], []
        for v in per_seq.values():
            idx = rng.integers(0, len(v["_cb"]), len(v["_cb"]))
            mb.append(v["_cb"][idx].mean())
            mo.append(v["_co"][idx].mean())
        boots.append(100 * (1 - np.mean(mo) / np.mean(mb)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    for v in per_seq.values():
        v.pop("_cb")
        v.pop("_co")
    return dict(system_drop_pct=sys_drop, mechanism_drop_pct=mech_drop, mechanism_ci95=[float(lo), float(hi)],
                n_common=int(sum(v["n_common"] for v in per_seq.values())),
                n_base=int(sum(v["n_base"] for v in per_seq.values())),
                n_ours=int(sum(v["n_ours"] for v in per_seq.values())),
                per_seq=per_seq)


# --------------------------------------------------------------------------- 2b ΔLag, bootstrap over segments
def lag_segments(pred, gt, iou_thr=0.5, min_len=20, min_speed=0.5):
    """Segments selected as in lag_metric; return [(tau*, len)] for every segment that counts."""
    taus = lm.DEFAULT_TAUS
    pairs_by_frame = sm.match_all_frames(pred, gt, iou_thr)
    link = {}
    for f, m in pairs_by_frame.items():
        for tid, gid in m.items():
            link.setdefault((int(tid), int(gid)), []).append(int(f))
    segs = []
    for (tid, gid), fs in link.items():
        for seg in lm._segments(sorted(fs)):
            if len(seg) < min_len:
                continue
            frames = np.asarray(seg, float)
            cp = np.asarray([0.5 * (pred[f][tid][:2] + pred[f][tid][2:]) for f in seg])
            cg = np.asarray([0.5 * (gt[f][gid][:2] + gt[f][gid][2:]) for f in seg])
            step = np.hypot(*(np.diff(cg, axis=0).T))
            if float(step.mean()) < min_speed:
                continue
            got = lm._best_tau(cp, frames, cg, frames, taus)
            if got is None:
                continue
            segs.append((got[0], float(len(seg))))
    return segs


def lag_of(per_seq_segs) -> float:
    vals = []
    for segs in per_seq_segs.values():
        if segs:
            t = np.array([s[0] for s in segs])
            w = np.array([s[1] for s in segs])
            vals.append(float(np.average(t, weights=w)))
    return float(np.mean(vals))


def boot_lag(per_seq_segs, rng):
    vals = []
    for segs in per_seq_segs.values():
        if not segs:
            continue
        t = np.array([s[0] for s in segs])
        w = np.array([s[1] for s in segs])
        idx = rng.integers(0, len(t), len(t))
        vals.append(float(np.average(t[idx], weights=w[idx])))
    return float(np.mean(vals))


def dlag_ci(ds: str, base_dir: str, other_dirs: dict, n_boot: int, rng) -> dict:
    gts = {s: load_gt(ds, s) for s in seqs_of(ds)}
    segs = {}
    segs["base"] = {s: lag_segments(load_pred(RUNS / base_dir / f"{s}.txt"), gts[s]) for s in gts}
    for name, d in other_dirs.items():
        segs[name] = {s: lag_segments(load_pred(RUNS / d / f"{s}.txt"), gts[s]) for s in gts}
    for name, by_seq in segs.items():
        if not any(by_seq.values()):
            raise ValueError(f"No eligible Lag segments for {ds}/{name}")
    out = {"base_lag": lag_of(segs["base"])}
    for name in other_dirs:
        point = lag_of(segs[name]) - out["base_lag"]
        boots = [boot_lag(segs[name], rng) - boot_lag(segs["base"], rng) for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[name] = dict(net_lag=point, ci95=[float(lo), float(hi)],
                         n_seg=int(sum(len(v) for v in segs[name].values())))
    return out


# --------------------------------------------------------------------------- 2c ΔHOTA, paired bootstrap over sequences
def per_seq_hota(run: str, variant: str) -> dict:
    p = RUNS / run / "_trackeval" / variant / "pedestrian_detailed.csv"
    out = {}
    with open(p, encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row.get("seq", "").upper() == "COMBINED":
                continue
            # TrackEval's per-sequence HOTA is a fraction in [0, 1]
            out[row["seq"]] = 100.0 * float(row["HOTA___AUC"])
    return out


def dhota_ci(run: str, base_v: str, ours_v: str, n_boot: int, rng) -> dict:
    hb, ho = per_seq_hota(run, base_v), per_seq_hota(run, ours_v)
    if not hb or hb.keys() != ho.keys():
        raise ValueError(f"Inconsistent TrackEval sequence lists for {run}: {base_v} vs {ours_v}")
    seqs = sorted(hb)
    d = np.array([ho[s] - hb[s] for s in seqs])
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(per_seq_delta={s: float(x) for s, x in zip(seqs, d)}, mean_delta=float(d.mean()),
                ci95=[float(lo), float(hi)], n_neg=int((d < 0).sum()), n_pos=int((d > 0).sum()))


# --------------------------------------------------------------------------- 3 Lag resolution
def delay_pred(pred, delta: float):
    """Delay every track by a fraction δ of a frame by linear interpolation: box'(t) = (1−δ)·box(t) + δ·box(t−1)."""
    by_track = {}
    for f in sorted(pred):
        for tid, b in pred[f].items():
            by_track.setdefault(tid, []).append((f, b))
    out = {}
    for tid, lst in by_track.items():
        prev_f, prev_b = None, None
        for f, b in lst:
            nb = b if (prev_f is None or f != prev_f + 1) else (1 - delta) * b + delta * prev_b
            out.setdefault(f, {})[tid] = nb
            prev_f, prev_b = f, b
    return out


def lag_resolution(ds: str, base_dir: str) -> dict:
    gts = {s: load_gt(ds, s) for s in seqs_of(ds)}
    preds = {s: load_pred(RUNS / base_dir / f"{s}.txt") for s in gts}
    base = lag_of({s: lag_segments(preds[s], gts[s]) for s in gts})
    res = {"base_lag": base, "recovered": {}}
    for d in DELAYS:
        lag_d = lag_of({s: lag_segments(delay_pred(preds[s], d), gts[s]) for s in gts})
        res["recovered"][str(d)] = lag_d - base
    return res


# --------------------------------------------------------------------------- 4 md5 of zero-gain ByteTrack
def md5_check(n_seq: int | None = None) -> dict:
    from experiments._shared import TRACKER_KWARGS
    ByteTrack = get_tracker_class("bytetrack")
    out = {}
    seqs = seqs_of("mot17")[:n_seq] if n_seq else seqs_of("mot17")
    tmp = OUT_DIR / "_bytetrack_vanilla"
    tmp.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        info = io17.read_seqinfo(seq)
        lo, hi = io17.half_val_range(seq)
        dets_by_frame = io17.load_yolox_detections(seq, variant="main", frame_range=(lo, hi))
        dummy = np.zeros((info["height"], info["width"], 3), dtype=np.uint8)
        reset_track_ids()
        tracker = ByteTrack(frame_rate=info["fps"], **TRACKER_KWARGS)
        rows = []
        for f in range(lo, hi + 1):
            dets = dets_by_frame.get(f, np.zeros((0, 6), dtype=np.float64))
            o = tracker.update(dets, dummy)
            if o is None or len(o) == 0:
                continue
            for row in o:
                rows.append([f, row[4], row[0], row[1], row[2], row[3], row[5]])
        p = tmp / f"{seq}.txt"
        io17.write_mot_results(p, rows)
        ref = RUNS / "main_bytetrack_mot17_owned" / "base" / f"{seq}.txt"
        same = hashlib.md5(p.read_bytes()).hexdigest() == hashlib.md5(ref.read_bytes()).hexdigest()
        out[seq] = bool(same)
        print(f"  md5 {seq}: {'identical' if same else 'DIFFERENT'}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-md5", action="store_true")
    ap.add_argument("--skip-lagres", action="store_true")
    args = ap.parse_args()
    if args.n_boot < 1:
        ap.error("--n-boot must be positive")
    try:
        check_tracks()
    except FileNotFoundError as exc:
        ap.error(str(exc))
    rng = np.random.default_rng(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {"config": dict(n_boot=args.n_boot, seed=args.seed, delays=DELAYS, note=__doc__.split("\n")[0])}

    print("== 1/2a common-pair RJ and paired bootstrap")
    result["rj"] = {}
    for name, (run, bv, ov, ds) in PAIRS.items():
        r = paired_rj(run, bv, ov, ds, args.n_boot, rng)
        result["rj"][name] = r
        print(f"  {name:16s} all pairs −{r['system_drop_pct']:.2f}%  common pairs −{r['mechanism_drop_pct']:.2f}% "
              f"[{r['mechanism_ci95'][0]:.2f}, {r['mechanism_ci95'][1]:.2f}]  "
              f"frame pairs common / host / GlideMOT {r['n_common']} / {r['n_base']} / {r['n_ours']}")

    print("== 2b ΔLag, bootstrap over segments (ByteTrack, with the jitter-matched smoothers)")
    result["lag"] = {}
    for ds, (run, bv, ov, _) in (("mot17", PAIRS["bytetrack_mot17"]), ("mot20", PAIRS["bytetrack_mot20"])):
        others = {"ours": f"{run}/{ov}", **SMOOTHERS[ds]}
        r = dlag_ci(ds, f"{run}/{bv}", others, args.n_boot, rng)
        result["lag"][ds] = r
        for k in others:
            print(f"  {ds} {k:8s} Δlag {r[k]['net_lag']:+.4f} [{r[k]['ci95'][0]:+.4f}, {r[k]['ci95'][1]:+.4f}]  "
                  f"segments {r[k]['n_seg']}")

    print("== 2c ΔHOTA, paired bootstrap over sequences")
    result["hota"] = {}
    for name, (run, bv, ov, ds) in PAIRS.items():
        try:
            r = dhota_ci(run, bv, ov, args.n_boot, rng)
        except FileNotFoundError as e:
            print(f"  {name}: pedestrian_detailed.csv missing ({e})")
            continue
        result["hota"][name] = r
        print(f"  {name:16s} ΔHOTA (mean over sequences) {r['mean_delta']:+.2f} "
              f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  sequences down/up {r['n_neg']}/{r['n_pos']}")

    if not args.skip_lagres:
        print("== 3 Lag resolution (known fractional delays injected)")
        result["lag_resolution"] = {}
        for ds, (run, bv, _, _) in (("mot17", PAIRS["bytetrack_mot17"]), ("mot20", PAIRS["bytetrack_mot20"])):
            r = lag_resolution(ds, f"{run}/{bv}")
            result["lag_resolution"][ds] = r
            print(f"  {ds}: " + "  ".join(f"injected {d} → measured {v:+.4f}" for d, v in r["recovered"].items()))

    if not args.skip_md5:
        print("== 4 md5: zero-gain ByteTrack vs BoxMOT's ByteTrack")
        result["md5_bytetrack_vs_vanilla"] = md5_check()

    with open(OUT_DIR / "uncertainty.json", "w", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {OUT_DIR / 'uncertainty.json'}")


if __name__ == "__main__":
    main()
