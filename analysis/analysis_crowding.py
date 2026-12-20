# -*- coding: utf-8 -*-
"""Is the cost of enlarging R concentrated in crowded situations?

Question: the enlarge-only rule may conflict with association in crowds. How large is that cost per crowding
level, and how do stability and accuracy relate there?

For each of the six host-dataset pairs of Table II, every ground-truth (GT) box is assigned a crowding level by its
largest intersection-over-own-area (IoI, the overlap convention of the paper's signal (iii)) with any other GT box of
the same frame:  low  o < 0.2,  mid  0.2 <= o < 0.5,  high  o >= 0.5.
Per level, for host and for host + GlideMOT, using the SAME matching as the paper's RJ (per-frame Hungarian at
IoU >= 0.5 against class-1 GT, glidemot/stability_mot.py):
  - RJ over counted frame pairs, level taken at the earlier frame of the pair; reduction on common pairs;
  - GT-side identity changes: a GT identity matched to track a at its previous matched frame and to track b != a now
    (the CLEAR-style ID switch, counted under this matching), level at the current frame;
  - of these, "onto a neighbour's track": track b was matched to a DIFFERENT GT identity at some frame of the
    preceding 10 frames, i.e. the track drifted from another person (the mechanism named in Section III-D);
  - misses: GT boxes with no matched output, level at that frame.
Reads stored outputs and GT only; no tracker is run; nothing existing is overwritten.

Output: runs/analysis/crowding.json / .txt (new files).
Run from the repository root:
  python analysis/analysis_crowding.py
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import require_tracks  # noqa: E402
sys.path.insert(0, str(WORKSPACE / "experiments"))

from glidemot import mot17_io as io17      # noqa: E402
from glidemot import mot20_io as io20      # noqa: E402
from glidemot import stability_mot as sm   # noqa: E402
import eval_uncertainty as e38            # noqa: E402

RUNS = RUNS_ROOT
OUT = RUNS_ROOT / "analysis"
PAIRS = [
    ("ByteTrack, MOT17", "mot17", "main_bytetrack_mot17_owned", "base", "tri1"),
    ("BoT-SORT, MOT17", "mot17", "main_botsort_mot17", "base_cmc", "tri1_cmc"),
    ("OC-SORT, MOT17", "mot17", "main_ocsort_mot17_owned", "base_kfout", "tri1_kfout"),
    ("ByteTrack, MOT20", "mot20", "main_bytetrack_mot20_owned", "base", "tri1"),
    ("BoT-SORT, MOT20", "mot20", "main_botsort_mot20", "base_cmc", "tri1_cmc"),
    ("OC-SORT, MOT20", "mot20", "main_ocsort_mot20_owned", "base_kfout", "tri1_kfout"),
]
LEVELS = ("low", "mid", "high")
EDGES = (0.2, 0.5)
LOOKBACK = 10
lines = []


def say(s=""):
    lines.append(s)
    print(s, flush=True)


def seqs_of(ds):
    return list(io17.FRCNN_TRAIN_SEQS) if ds == "mot17" else list(io20.TRAIN_SEQS)


def level_of(o):
    return 0 if o < EDGES[0] else (1 if o < EDGES[1] else 2)


def crowding(gt):
    """{frame: {gid: level}} from the largest IoI of each GT box with another GT box of the frame."""
    out = {}
    for f, boxes in gt.items():
        gids = list(boxes.keys())
        B = np.stack([boxes[g] for g in gids])
        area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
        ix1 = np.maximum(B[:, None, 0], B[None, :, 0])
        iy1 = np.maximum(B[:, None, 1], B[None, :, 1])
        ix2 = np.minimum(B[:, None, 2], B[None, :, 2])
        iy2 = np.minimum(B[:, None, 3], B[None, :, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        np.fill_diagonal(inter, 0.0)
        o = (inter / area[:, None]).max(axis=1) if len(gids) > 1 else np.zeros(len(gids))
        out[f] = {g: level_of(float(v)) for g, v in zip(gids, o)}
    return out


def analyse(pred, gt, lev):
    """Per-level counts for one method on one sequence."""
    pairs_by_frame = sm.match_all_frames(pred, gt, 0.5)           # {frame: {tid: gid}}
    frames = sorted(gt.keys())
    n_gt = np.zeros(3)
    n_miss = np.zeros(3)
    n_sw = np.zeros(3)
    n_sw_nb = np.zeros(3)
    last_tid = {}                                                 # gid -> track at its previous matched frame
    hist = {}                                                     # tid -> list of (frame, gid), recent
    for f in frames:
        m = pairs_by_frame.get(f, {})
        inv = {g: t for t, g in m.items()}
        for g in gt[f]:
            L = lev[f][g]
            n_gt[L] += 1
            t = inv.get(g)
            if t is None:
                n_miss[L] += 1
                continue
            if g in last_tid and last_tid[g] != t:
                n_sw[L] += 1
                if any(g2 != g for (f2, g2) in hist.get(t, ()) if f - f2 <= LOOKBACK):
                    n_sw_nb[L] += 1
            last_tid[g] = t
        for t, g in m.items():
            h = hist.setdefault(t, [])
            h.append((f, g))
            if len(h) > LOOKBACK + 2:
                del h[0]
    rj = {}
    for prev_f, tid, gid in sm.admissible_pairs(pairs_by_frame):
        cur_f = prev_f + 1
        dp = 0.5 * (pred[cur_f][tid][:2] + pred[cur_f][tid][2:]) - 0.5 * (pred[prev_f][tid][:2] + pred[prev_f][tid][2:])
        dg = 0.5 * (gt[cur_f][gid][:2] + gt[cur_f][gid][2:]) - 0.5 * (gt[prev_f][gid][:2] + gt[prev_f][gid][2:])
        rj[(prev_f, gid)] = float(np.linalg.norm(dp - dg))
    return dict(n_gt=n_gt, n_miss=n_miss, n_sw=n_sw, n_sw_nb=n_sw_nb, rj=rj)


def main():
    for _, ds, run, host, var in PAIRS:
        for variant in (host, var):
            require_tracks(RUNS / run / variant, seqs_of(ds))
    OUT.mkdir(parents=True, exist_ok=True)
    for f in ("crowding.json", "crowding.txt"):
        if (OUT / f).exists():
            raise FileExistsError(f"Refusing to overwrite {OUT / f}")
    res = {"config": dict(edges=EDGES, lookback=LOOKBACK,
                          overlap="max IoI of a GT box with another GT box of the frame",
                          matching="per-frame Hungarian, IoU >= 0.5, class-1 GT (as for RJ)"), "pairs": {}}
    say("crowding level of a GT box: largest IoI with another GT box; low < %.1f <= mid < %.1f <= high" % EDGES)
    for label, ds, run, host, var in PAIRS:
        t0 = time.time()
        acc = {m: dict(n_gt=np.zeros(3), n_miss=np.zeros(3), n_sw=np.zeros(3), n_sw_nb=np.zeros(3))
               for m in ("host", "ours")}
        seq_rj = {L: [] for L in range(3)}        # per sequence: (mean host, mean ours, n) on common pairs
        seq_rj_all = []
        for seq in seqs_of(ds):
            gt = e38.load_gt(ds, seq)
            lev = crowding(gt)
            out = {}
            for m, v in (("host", host), ("ours", var)):
                out[m] = analyse(e38.load_pred(RUNS / run / v / (seq + ".txt")), gt, lev)
                for k in ("n_gt", "n_miss", "n_sw", "n_sw_nb"):
                    acc[m][k] += out[m][k]
            common = set(out["host"]["rj"]) & set(out["ours"]["rj"])
            by = {L: ([], []) for L in range(3)}
            for (pf, g) in common:
                L = lev[pf][g]
                by[L][0].append(out["host"]["rj"][(pf, g)])
                by[L][1].append(out["ours"]["rj"][(pf, g)])
            for L in range(3):
                if by[L][0]:
                    seq_rj[L].append((float(np.mean(by[L][0])), float(np.mean(by[L][1])), len(by[L][0])))
            seq_rj_all.append((float(np.mean([out["host"]["rj"][k] for k in common])),
                               float(np.mean([out["ours"]["rj"][k] for k in common]))))
        block = {"levels": {}}
        overall = 100.0 * (1.0 - np.mean([b for _, b in seq_rj_all]) / np.mean([a for a, _ in seq_rj_all]))
        block["common_pair_reduction_pct_all"] = float(overall)
        say()
        say("-- %s   (common-pair RJ reduction, all levels: %.2f%%; %.0f s)" % (label, overall, time.time() - t0))
        say("   %-5s %10s %9s %12s %22s %24s %20s" % (
            "level", "GT boxes", "share", "RJ reduct.",
            "ID changes host>ours", "onto neighbour host>ours", "misses host>ours"))
        tot = acc["host"]["n_gt"].sum()
        for L, nm in enumerate(LEVELS):
            a = np.mean([x[0] for x in seq_rj[L]]) if seq_rj[L] else float("nan")
            b = np.mean([x[1] for x in seq_rj[L]]) if seq_rj[L] else float("nan")
            red = 100.0 * (1.0 - b / a)
            d = dict(n_gt=int(acc["host"]["n_gt"][L]), share=float(acc["host"]["n_gt"][L] / tot),
                     rj_host=float(a), rj_ours=float(b), rj_reduction_pct=float(red),
                     n_seq_with_pairs=len(seq_rj[L]), n_common_pairs=int(sum(x[2] for x in seq_rj[L])),
                     idsw_host=int(acc["host"]["n_sw"][L]), idsw_ours=int(acc["ours"]["n_sw"][L]),
                     idsw_nb_host=int(acc["host"]["n_sw_nb"][L]), idsw_nb_ours=int(acc["ours"]["n_sw_nb"][L]),
                     miss_host=int(acc["host"]["n_miss"][L]), miss_ours=int(acc["ours"]["n_miss"][L]))
            block["levels"][nm] = d
            say("   %-5s %10d %8.1f%% %11.2f%% %12d > %-7d %14d > %-7d %12d > %-7d" % (
                nm, d["n_gt"], 100 * d["share"], red, d["idsw_host"], d["idsw_ours"],
                d["idsw_nb_host"], d["idsw_nb_ours"], d["miss_host"], d["miss_ours"]))
        d = dict(idsw_host=int(acc["host"]["n_sw"].sum()), idsw_ours=int(acc["ours"]["n_sw"].sum()),
                 idsw_nb_host=int(acc["host"]["n_sw_nb"].sum()), idsw_nb_ours=int(acc["ours"]["n_sw_nb"].sum()),
                 miss_host=int(acc["host"]["n_miss"].sum()), miss_ours=int(acc["ours"]["n_miss"].sum()), n_gt=int(tot))
        block["total"] = d
        say("   %-5s %10d %9s %12s %12d > %-7d %14d > %-7d %12d > %-7d" % (
            "all", d["n_gt"], "", "", d["idsw_host"], d["idsw_ours"], d["idsw_nb_host"], d["idsw_nb_ours"],
            d["miss_host"], d["miss_ours"]))
        res["pairs"][label] = block
    (OUT / "crowding.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "crowding.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    main()
