# -*- coding: utf-8 -*-
# CLEAR matching adapted from TrackEval 1.0.0, Copyright (c) 2020 Jonathon Luiten.
# See the repository's NOTICE for the MIT license.
"""The paper's OWN ID-switch counts, attributed to crowding levels.

analysis_crowding.py counted identity changes under the matching used for RJ; its totals therefore differ from the
IDSW column of Table II, which is TrackEval's CLEAR count (with distractor preprocessing and the continuity-biased
matching). This script uses TrackEval's own data pipeline and replicates the CLEAR loop of
trackeval/metrics/clear.py (TrackEval 1.0.0) line by line, recording for every ID switch and
every miss (CLR_FN) the crowding level of the ground-truth (GT) box involved. The per-variant totals must reproduce
the stored TrackEval IDSW and CLR_FN exactly (the script stops otherwise), so the level counts add up to the numbers
printed in Table II.

Crowding level of a GT box (pedestrian, non-zero-marked, i.e. the boxes TrackEval scores): largest
intersection-over-own-area (IoI) with another such GT box of the frame; low < 0.2 <= mid < 0.5 <= high.
Two attributions are reported:
  now  : the level of the GT box in the frame of the event;
  peak : the highest level of that GT identity over the current and the 10 preceding frames (a switch often happens
         when a person re-appears from behind another one, where the overlap of the current frame is already low).
"onto a neighbour's track": the track taken over was matched (by CLEAR) to a different GT identity within the 10
preceding frames - the drift onto a neighbour named in Section III-D.

Reads stored tracker outputs and GT only; TrackEval's evaluator is not run and nothing is written into runs/.
Output: runs/analysis/crowding_idsw.json / .txt (new files).
Run from the repository root:
  python analysis/analysis_crowding_idsw.py
"""
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import GT_ROOT, RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import validate_score_inputs  # noqa: E402
from glidemot.mot17_io import FRCNN_TRAIN_SEQS  # noqa: E402
from glidemot.mot20_io import TRAIN_SEQS  # noqa: E402
from glidemot.paths import add_source_to_path  # noqa: E402
add_source_to_path("TRACKEVAL_SRC")
import trackeval  # noqa: E402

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
THRESHOLD = 0.5            # CLEAR default
lines = []


def say(s=""):
    lines.append(s)
    print(s, flush=True)


def level_of(o):
    return 0 if o < EDGES[0] else (1 if o < EDGES[1] else 2)


def ioi_levels(dets):
    """dets: N x 4 (x, y, w, h). Largest IoI of each box with another box of the frame."""
    n = len(dets)
    if n == 0:
        return np.zeros(0)
    x1, y1 = dets[:, 0], dets[:, 1]
    x2, y2 = dets[:, 0] + dets[:, 2], dets[:, 1] + dets[:, 3]
    area = dets[:, 2] * dets[:, 3]
    ix = np.clip(np.minimum(x2[:, None], x2[None, :]) - np.maximum(x1[:, None], x1[None, :]), 0, None)
    iy = np.clip(np.minimum(y2[:, None], y2[None, :]) - np.maximum(y1[:, None], y1[None, :]), 0, None)
    inter = ix * iy
    np.fill_diagonal(inter, 0.0)
    return (inter / area[:, None]).max(axis=1) if n > 1 else np.zeros(n)


def clear_with_levels(data):
    """The CLEAR loop of TrackEval (metrics/clear.py, eval_sequence), plus attribution by crowding level."""
    z = lambda: np.zeros((2, 3))                      # [now / peak, level]
    res = dict(IDSW=0, CLR_FN=0, n_gt=z(), idsw=z(), idsw_nb=z(), fn=z())
    num_gt_ids = data["num_gt_ids"]
    prev_tracker_id = np.nan * np.zeros(num_gt_ids)
    prev_timestep_tracker_id = np.nan * np.zeros(num_gt_ids)
    recent = {}                                        # gid -> list of (t, level) of its recent frames
    hist = {}                                          # tracker id -> list of (t, gid) of its recent matches
    for t, (gt_ids_t, tracker_ids_t) in enumerate(zip(data["gt_ids"], data["tracker_ids"])):
        if len(gt_ids_t) == 0:
            continue
        lev_now = np.array([level_of(o) for o in ioi_levels(np.asarray(data["gt_dets"][t], dtype=float))])
        lev_peak = np.zeros(len(gt_ids_t), dtype=int)
        for i, g in enumerate(gt_ids_t):
            r = recent.setdefault(int(g), [])
            r.append((t, int(lev_now[i])))
            while r and t - r[0][0] > LOOKBACK:
                del r[0]
            lev_peak[i] = max(v for _, v in r)
        for i in range(len(gt_ids_t)):
            res["n_gt"][0, lev_now[i]] += 1
            res["n_gt"][1, lev_peak[i]] += 1
        if len(tracker_ids_t) == 0:
            res["CLR_FN"] += len(gt_ids_t)
            for i in range(len(gt_ids_t)):
                res["fn"][0, lev_now[i]] += 1
                res["fn"][1, lev_peak[i]] += 1
            continue
        similarity = data["similarity_scores"][t]
        score_mat = (tracker_ids_t[np.newaxis, :] == prev_timestep_tracker_id[gt_ids_t[:, np.newaxis]])
        score_mat = 1000 * score_mat + similarity
        score_mat[similarity < THRESHOLD - np.finfo("float").eps] = 0
        match_rows, match_cols = linear_sum_assignment(-score_mat)
        actually_matched_mask = score_mat[match_rows, match_cols] > 0 + np.finfo("float").eps
        match_rows = match_rows[actually_matched_mask]
        match_cols = match_cols[actually_matched_mask]
        matched_gt_ids = gt_ids_t[match_rows]
        matched_tracker_ids = tracker_ids_t[match_cols]
        prev_matched_tracker_ids = prev_tracker_id[matched_gt_ids]
        is_idsw = (np.logical_not(np.isnan(prev_matched_tracker_ids))) & (
            np.not_equal(matched_tracker_ids, prev_matched_tracker_ids))
        res["IDSW"] += int(np.sum(is_idsw))
        for k in np.flatnonzero(is_idsw):
            row, g, b = match_rows[k], int(matched_gt_ids[k]), int(matched_tracker_ids[k])
            nb = any(g2 != g for (t2, g2) in hist.get(b, ()) if t - t2 <= LOOKBACK)
            for j, L in ((0, lev_now[row]), (1, lev_peak[row])):
                res["idsw"][j, L] += 1
                res["idsw_nb"][j, L] += int(nb)
        matched = np.zeros(len(gt_ids_t), dtype=bool)
        matched[match_rows] = True
        res["CLR_FN"] += int((~matched).sum())
        for i in np.flatnonzero(~matched):
            res["fn"][0, lev_now[i]] += 1
            res["fn"][1, lev_peak[i]] += 1
        prev_tracker_id[matched_gt_ids] = matched_tracker_ids
        prev_timestep_tracker_id[:] = np.nan
        prev_timestep_tracker_id[matched_gt_ids] = matched_tracker_ids
        for g, b in zip(matched_gt_ids, matched_tracker_ids):
            h = hist.setdefault(int(b), [])
            h.append((t, int(g)))
            while h and t - h[0][0] > LOOKBACK:
                del h[0]
    return res


def dataset_for(ds, run, variants, seqs):
    OUT.mkdir(parents=True, exist_ok=True)
    seqmap = OUT / ("_seqmap_%s.txt" % ds)
    if not seqmap.exists():
        seqmap.write_text("name\n" + "\n".join(seqs) + "\n", encoding="utf-8")
    cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    cfg.update({
        "GT_FOLDER": str(GT_ROOT / ("gt_halfval_mot20" if ds == "mot20" else "gt_halfval")),
        "TRACKERS_FOLDER": str(RUNS_ROOT / run),
        "OUTPUT_FOLDER": str(OUT / "_trackeval_unused"),
        "TRACKERS_TO_EVAL": list(variants),
        "BENCHMARK": "MOT20" if ds == "mot20" else "MOT17",
        "SPLIT_TO_EVAL": "train", "SKIP_SPLIT_FOL": True, "TRACKER_SUB_FOLDER": "", "OUTPUT_SUB_FOLDER": "",
        "SEQMAP_FILE": str(seqmap), "DO_PREPROC": True, "PRINT_CONFIG": False,
    })
    return trackeval.datasets.MotChallenge2DBox(cfg)


def stored(run, variant):
    f = RUNS_ROOT / run / "_trackeval" / variant / "pedestrian_detailed.csv"
    rows = {r["seq"]: r for r in csv.DictReader(open(f, encoding="utf-8"))}
    return {s: (int(round(float(r["IDSW"]))), int(round(float(r["CLR_FN"])))) for s, r in rows.items()}


def main():
    for f in ("crowding_idsw.json", "crowding_idsw.txt"):
        if (OUT / f).exists():
            raise FileExistsError(f"Refusing to overwrite {OUT / f}")
    res = {"config": dict(edges=EDGES, lookback=LOOKBACK, threshold=THRESHOLD), "pairs": {}}
    say("TrackEval CLEAR ID switches and misses by crowding level of the GT box (largest IoI with another GT box;")
    say("low < %.1f <= mid < %.1f <= high). 'now' = level in the frame of the event; "
        "'peak' = highest level of that" % EDGES)
    say("identity over the current and the %d preceding frames. "
        "Totals reproduce the stored TrackEval IDSW / CLR_FN." % LOOKBACK)
    for label, ds, run, host, var in PAIRS:
        t0 = time.time()
        ref = {v: stored(run, v) for v in (host, var)}
        seqs = sorted(s for s in ref[host] if s != "COMBINED")
        expected = set(FRCNN_TRAIN_SEQS if ds == "mot17" else TRAIN_SEQS)
        if set(seqs) != expected or set(ref[var]) != set(ref[host]):
            raise ValueError(f"Incomplete TrackEval results for {run}. Score both variants on the full split.")
        validate_score_inputs(RUNS_ROOT / run, (host, var), seqs)
        dataset = dataset_for(ds, run, (host, var), seqs)
        acc = {}
        for v in (host, var):
            tot = None
            for seq in seqs:
                data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(v, seq), "pedestrian")
                r = clear_with_levels(data)
                assert (r["IDSW"], r["CLR_FN"]) == ref[v][seq], (label, v, seq, r["IDSW"], r["CLR_FN"], ref[v][seq])
                if tot is None:
                    tot = r
                else:
                    for k in r:
                        tot[k] = tot[k] + r[k]
            assert (tot["IDSW"], tot["CLR_FN"]) == ref[v]["COMBINED"], (label, v)
            acc[v] = tot
        h, o = acc[host], acc[var]
        block = {"IDSW": [int(h["IDSW"]), int(o["IDSW"])], "CLR_FN": [int(h["CLR_FN"]), int(o["CLR_FN"])], "by": {}}
        say()
        say("-- %s   IDSW %d > %d   misses %d > %d   (reproduces TrackEval; %.0f s)" % (
            label, h["IDSW"], o["IDSW"], h["CLR_FN"], o["CLR_FN"], time.time() - t0))
        for j, how in enumerate(("now", "peak")):
            say("   by level '%s':  %-5s %9s %7s %18s %24s %20s" % (
                how, "level", "GT boxes", "share", "IDSW host>ours", "onto neighbour host>ours", "misses host>ours"))
            tot_gt = h["n_gt"][j].sum()
            block["by"][how] = {}
            for L, nm in enumerate(LEVELS):
                d = dict(n_gt=int(h["n_gt"][j, L]), share=float(h["n_gt"][j, L] / tot_gt),
                         idsw=[int(h["idsw"][j, L]), int(o["idsw"][j, L])],
                         idsw_nb=[int(h["idsw_nb"][j, L]), int(o["idsw_nb"][j, L])],
                         fn=[int(h["fn"][j, L]), int(o["fn"][j, L])])
                block["by"][how][nm] = d
                say("   %-18s %-5s %9d %6.1f%% %9d > %-6d %14d > %-7d %12d > %-7d" % (
                    "", nm, d["n_gt"], 100 * d["share"], d["idsw"][0], d["idsw"][1],
                    d["idsw_nb"][0], d["idsw_nb"][1], d["fn"][0], d["fn"][1]))
        res["pairs"][label] = block
    (OUT / "crowding_idsw.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "crowding_idsw.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    main()
