# -*- coding: utf-8 -*-
"""Learned r (MLP probe): why not let a neural network learn r? (Table S1, Section S-II)

Question
--------
GlideMOT's r = (1+λs)(1+μo)(1+k(1−c)·IoU) is hand-written. If the same four
inputs are given to a small network that learns r from how far each detection
box is actually off, is the result more stable than the hand-written rule, and
does it still hold on another dataset?

What is learned
---------------
* Input x = (s, c, o, IoU): exactly the same four quantities as GlideMOT, nothing
  more (anything more would make the comparison unfair).
* Target: normalised squared error of the detection centre relative to GT,
  e² = ((dx²+dy²)/2) / (0.05·h_pred)², a single-sample observation of how many
  times the position term of the host's R₀ the error variance of this box is
  (the training table of update_log, host run). Capped at E2_CAP=36 (error <= 6σ₀ =
  30% of the box height; beyond that the GT match is most likely wrong).
* Model: 4 → 32 → 32 → 1 MLP (ReLU), output log r̂.
* Loss: negative log-likelihood of an isotropic 2-D Gaussian (constants dropped),
  L = log r̂ + e²/r̂, minimised at r̂ = E[e² | x], i.e. a calibrated relative
  variance. Not MSE: the long tail of e² would pull the network off.
* Split: leave-one-sequence-out on the 7 MOT17 half-val sequences (train on 6,
  test on 1, so the model used on a sequence has never seen it); in addition one
  model trained on all 7 is transferred to MOT20 without retraining. 3 random seeds.
* Side check: a non-parametric lookup table over 4-D bins (shrunk towards the
  global mean) on the same training table; comparing held-out NLL shows that the
  MLP is not under-trained.

How it is used
--------------
* `r_mode="learned_free"`: r = r̂ (may shrink or enlarge; lower bound 1e-3, upper
  bound 36): a purely calibrated R.
* `r_mode="learned_amp"` : r = max(1, r̂): enlarge only, the same rule as
  GlideMOT, and the fair opponent.
* The mismatch between training and use (in training IoU is computed with the
  host's predicted boxes, in use with the learned filter's own predictions) is
  shared with the hand-written rule and is stated as it is.

Pre-registered criterion for "learning wins" (fixed before the runs): on both
MOT17 (leave-one-out) and MOT20 (transfer), at equal HOTA / IDSW, learned_amp
lowers jitter by at least 2 percentage points more than the hand-written rule,
with no worse lag.

Usage
-----
  python experiments/control_learned_r.py --stage train
  python experiments/control_learned_r.py --stage run --dataset mot17
  python experiments/control_learned_r.py --stage run --dataset mot20
  python tools/eval_hota.py --tag control_learned_r_mot17 --half-val --dataset mot17
  python tools/eval_hota.py --tag control_learned_r_mot20 --half-val --dataset mot20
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
from glidemot.run_inputs import prior_variants, require_tracks, reusable_tracks  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import lag_metric as lm                           # noqa: E402
from glidemot import stability_mot as sm                        # noqa: E402
from glidemot.boxmot_bridge import reset_track_ids              # noqa: E402
from glidemot.gated_bytetrack import GatedByteTrack, GatedSTrack  # noqa: E402
from experiments._shared import CLUSTER_MODE, TRACKER_KWARGS, WORK_POINT  # noqa: E402
from update_log import dataset_ctx, dispersion_of, overlap_of  # noqa: E402

RUN = RUNS_ROOT / "control_learned_r"
LOG17 = RUNS_ROOT / "update_log_mot17" / "base"
SEQS17 = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN", "MOT17-09-FRCNN",
          "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN"]
FEATS = ["s_raw", "conf", "o_raw", "iou"]
E2_CAP = 36.0
SEEDS = [0, 1, 2]
HIDDEN = 32
LAM, MU, K = WORK_POINT["disp_gain"], WORK_POINT["ovl_gain"], WORK_POINT["r_gain"]


# ============================================================================ training table
def load_table() -> dict:
    """Log of the update_log host run → {seq: (X[n,4], y[n])}, only the rows matched to GT."""
    out = {}
    for seq in SEQS17:
        X, y = [], []
        with open(LOG17 / f"{seq}_updates.csv", encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                if int(r["gt_id"]) < 0:
                    continue
                f = [float(r[k]) for k in FEATS]
                if not all(np.isfinite(f)):
                    continue
                X.append(f)
                y.append(min(float(r["e2_norm"]), E2_CAP))
        out[seq] = (np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return out


def stack(table: dict, seqs) -> tuple:
    X = np.concatenate([table[s][0] for s in seqs])
    y = np.concatenate([table[s][1] for s in seqs])
    return X, y


def nll(log_r: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(log_r + y * np.exp(-log_r)))


# ============================================================================ MLP
def train_mlp(X: np.ndarray, y: np.ndarray, seed: int, epochs: int = 200, patience: int = 12) -> dict:
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(X)
    perm = rng.permutation(n)
    n_val = max(int(0.1 * n), 1)
    va, tr = perm[:n_val], perm[n_val:]
    mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(4, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)

    def loss_on(idx):
        out = net(Xt[idx]).squeeze(-1).clamp(-7.0, 5.0)
        return (out + yt[idx] * torch.exp(-out)).mean()

    best, best_state, bad, hist = float("inf"), None, 0, []
    bs = 1024
    for ep in range(epochs):
        net.train()
        order = torch.tensor(rng.permutation(tr))
        for i in range(0, len(order), bs):
            opt.zero_grad()
            loss_on(order[i:i + bs]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_on(torch.tensor(va)))
        hist.append(v)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    W = [net[0].weight, net[0].bias, net[2].weight, net[2].bias, net[4].weight, net[4].bias]
    W1, b1, W2, b2, W3, b3 = [w.detach().numpy().astype(np.float64) for w in W]
    with torch.no_grad():
        tr_nll = float(loss_on(torch.tensor(tr)))
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3.reshape(-1), "b3": np.array(float(b3[0])),
            "mu": mu, "sd": sd, "train_nll": tr_nll, "val_nll": best, "epochs": len(hist), "n_train": int(len(tr))}


def mlp_predict(m: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - m["mu"]) / m["sd"]
    H = np.maximum(Z @ m["W1"].T + m["b1"], 0.0)
    H = np.maximum(H @ m["W2"].T + m["b2"], 0.0)
    return np.clip(H @ m["W3"] + float(m["b3"]), -7.0, 5.0)          # log r̂


def hand_rule_log_r(X: np.ndarray) -> np.ndarray:
    s, c, o, iou = X.T
    return np.log1p(LAM * s) + np.log1p(MU * o) + np.log1p(K * (1.0 - c) * iou)


# ============================================================================ binned lookup table (side check)
S_EDGES = np.array([-1e-9, 1e-9, 0.25, 0.5, 1.0, 10.0])
C_EDGES = np.array([0.0, 0.3, 0.45, 0.6, 0.75, 0.9, 1.01])
O_EDGES = np.array([-1e-9, 1e-9, 0.2, 0.4, 0.6, 0.8, 1.01])
I_EDGES = np.array([-1e-9, 0.5, 0.7, 0.85, 1.01])


def _cells(X: np.ndarray) -> np.ndarray:
    idx = [np.clip(np.searchsorted(E, X[:, j], side="right") - 1, 0, len(E) - 2)
           for j, E in enumerate((S_EDGES, C_EDGES, O_EDGES, I_EDGES))]
    dims = [len(E) - 1 for E in (S_EDGES, C_EDGES, O_EDGES, I_EDGES)]
    return np.ravel_multi_index(idx, dims)


def fit_table(X: np.ndarray, y: np.ndarray, shrink: float = 20.0) -> dict:
    n_cells = int(np.prod([len(E) - 1 for E in (S_EDGES, C_EDGES, O_EDGES, I_EDGES)]))
    cells = _cells(X)
    cnt = np.bincount(cells, minlength=n_cells).astype(np.float64)
    tot = np.bincount(cells, weights=y, minlength=n_cells)
    g = float(y.mean())
    mean = (tot + shrink * g) / (cnt + shrink)                      # shrink towards the global mean
    return {"mean": mean, "global": g}


def table_predict(t: dict, X: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(t["mean"][_cells(X)], 1e-3))


# ============================================================================ train
def stage_train() -> None:
    table = load_table()
    n_all = sum(len(v[1]) for v in table.values())
    print(f"training table: {n_all} rows (MOT17 half-val, host run, updates matched to GT); e² capped at {E2_CAP}")
    for s in SEQS17:
        y = table[s][1]
        print(f"  {s}: n={len(y):6d}  e² mean={y.mean():.3f}  median={np.median(y):.3f}  P(e²>1)={np.mean(y > 1):.2f}")
    models_dir = RUN / "models"
    report = {"config": {"feats": FEATS, "e2_cap": E2_CAP, "hidden": HIDDEN, "seeds": SEEDS,
                         "loss": "gaussian NLL: log r + e2/r", "split": "leave-one-sequence-out + all"},
              "n_rows": n_all, "per_holdout": {}}
    holdouts = SEQS17 + ["all"]
    heldout_pred = {sd: {"mlp": [], "table": [], "hand": [], "y": []} for sd in SEEDS}
    for ho in holdouts:
        train_seqs = [s for s in SEQS17 if s != ho] if ho != "all" else SEQS17
        Xtr, ytr = stack(table, train_seqs)
        rep = {"n_train": int(len(ytr)), "seeds": {}}
        tab = fit_table(Xtr, ytr)
        for sd in SEEDS:
            m = train_mlp(Xtr, ytr, sd)
            d = models_dir / f"seed{sd}"
            d.mkdir(parents=True, exist_ok=True)
            np.savez(d / f"{ho}.npz", **{k: m[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3", "mu", "sd")})
            entry = {"train_nll": m["train_nll"], "val_nll": m["val_nll"], "epochs": m["epochs"]}
            if ho != "all":
                Xte, yte = table[ho]
                lr_mlp, lr_tab, lr_hand = mlp_predict(m, Xte), table_predict(tab, Xte), hand_rule_log_r(Xte)
                entry.update({"heldout_nll_mlp": nll(lr_mlp, yte), "heldout_nll_table": nll(lr_tab, yte),
                              "heldout_nll_hand_rule_as_variance": nll(lr_hand, yte),
                              "heldout_nll_const_R0": nll(np.zeros_like(yte), yte),
                              "heldout_mean_pred_r_mlp": float(np.exp(lr_mlp).mean()),
                              "heldout_mean_e2": float(yte.mean())})
                heldout_pred[sd]["mlp"].append(lr_mlp)
                heldout_pred[sd]["table"].append(lr_tab)
                heldout_pred[sd]["hand"].append(lr_hand)
                heldout_pred[sd]["y"].append(yte)
            rep["seeds"][str(sd)] = entry
            tag = (f"heldout NLL mlp {entry['heldout_nll_mlp']:.4f} / table {entry['heldout_nll_table']:.4f} / "
                   f"hand-as-var {entry['heldout_nll_hand_rule_as_variance']:.4f} / "
                   f"R0 {entry['heldout_nll_const_R0']:.4f}"
                   if ho != "all" else "")
            print(f"  holdout={ho:14s} seed={sd}  ep={m['epochs']:3d}  val {m['val_nll']:.4f}  {tag}")
        report["per_holdout"][ho] = rep

    # held-out summary: calibration (by deciles of the predicted r̂) and the relation to the hand-written rule
    summ = {}
    for sd in SEEDS:
        P = np.concatenate(heldout_pred[sd]["mlp"])
        T = np.concatenate(heldout_pred[sd]["table"])
        Hd = np.concatenate(heldout_pred[sd]["hand"])
        Y = np.concatenate(heldout_pred[sd]["y"])
        q = np.quantile(P, np.linspace(0, 1, 11))
        calib = []
        for i in range(10):
            msk = (P >= q[i]) & (P <= q[i + 1] if i == 9 else P < q[i + 1])
            if msk.sum():
                calib.append({"pred_r_mean": float(np.exp(P[msk]).mean()), "actual_e2_mean": float(Y[msk].mean()),
                              "hand_r_mean": float(np.exp(Hd[msk]).mean()), "n": int(msk.sum())})
        rho = float(np.corrcoef(np.argsort(np.argsort(P)), np.argsort(np.argsort(Hd)))[0, 1])
        summ[str(sd)] = {"heldout_nll_mlp": nll(P, Y), "heldout_nll_table": nll(T, Y),
                         "heldout_nll_hand_rule_as_variance": nll(Hd, Y),
                         "heldout_nll_const_R0": nll(np.zeros_like(Y), Y),
                         "spearman_mlp_vs_hand": rho, "frac_pred_r_lt_1": float(np.mean(P < 0)),
                         "pred_r_p50": float(np.exp(np.median(P))), "pred_r_p90": float(np.exp(np.percentile(P, 90))),
                         "calibration_deciles": calib}
        print(f"\n  seed {sd} held-out summary: NLL mlp {summ[str(sd)]['heldout_nll_mlp']:.4f} | "
              f"table {summ[str(sd)]['heldout_nll_table']:.4f} | "
              f"hand rule as variance {summ[str(sd)]['heldout_nll_hand_rule_as_variance']:.4f} | "
              f"constant R0 {summ[str(sd)]['heldout_nll_const_R0']:.4f}; "
              f"Spearman(mlp, hand rule)={rho:.3f}; predicted r̂<1: {summ[str(sd)]['frac_pred_r_lt_1']:.2f}; "
              f"r̂ p50={summ[str(sd)]['pred_r_p50']:.2f} p90={summ[str(sd)]['pred_r_p90']:.2f}")
        print("    calibration (deciles):"
              + "  ".join(f"[{c['pred_r_mean']:.2f}→{c['actual_e2_mean']:.2f}]" for c in calib))
    report["heldout_summary"] = summ

    # grid for the figure: s∈{0,0.5}, IoU=0.9, hand-written r and learned r̂ on a c×o grid (seed0, model trained on all)
    m_all = dict(np.load(models_dir / "seed0" / "all.npz"))
    cs, os_ = np.linspace(0.1, 1.0, 46), np.linspace(0.0, 1.0, 41)
    grids = {}
    for s_val in (0.0, 0.5):
        C, O = np.meshgrid(cs, os_, indexing="ij")
        Xg = np.stack([np.full(C.size, s_val), C.ravel(), O.ravel(), np.full(C.size, 0.9)], axis=1)
        grids[f"s={s_val}"] = {"c": cs.tolist(), "o": os_.tolist(),
                               "hand_r": np.exp(hand_rule_log_r(Xg)).reshape(C.shape).tolist(),
                               "learned_r": np.exp(mlp_predict(m_all, Xg)).reshape(C.shape).tolist()}
    report["grids_iou0.9"] = grids
    RUN.mkdir(parents=True, exist_ok=True)
    with open(RUN / "train_report.json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)
    print(f"\nmodels and report written: {models_dir}  /  {RUN / 'train_report.json'}")


# ============================================================================ run
def load_model(seed: int, holdout: str) -> dict:
    p = RUN / "models" / f"seed{seed}" / f"{holdout}.npz"
    if not p.is_file():
        raise SystemExit(f"model missing: {p}; run --stage train first")
    return dict(np.load(p))


def run_sequence(io, det_tag: str, seq: str, out_path: Path, kw: dict) -> list:
    info = io.read_seqinfo(seq)
    lo, hi = io.half_val_range(seq)
    dets_by_frame = io.load_yolox_detections(seq, tag=det_tag, variant="main", frame_range=(lo, hi))
    disp_by_frame = dispersion_of(io, det_tag, seq)
    ovl_by_frame = overlap_of(io, det_tag, seq)
    dummy = np.zeros((info["height"], info["width"], 3), dtype=np.uint8)
    reset_track_ids()
    tk = dict(TRACKER_KWARGS)
    tk.update(kw)
    tracker = GatedByteTrack(frame_rate=info["fps"], **tk)
    rows = []
    for f in range(lo, hi + 1):
        dets = dets_by_frame.get(f, np.zeros((0, 6), dtype=np.float64))
        e = disp_by_frame.get(f)
        tracker.set_dispersion(e[0] if e is not None else np.zeros(len(dets)))
        o = ovl_by_frame.get(f)
        tracker.set_overlap(o if o is not None else np.zeros(len(dets)))
        out = tracker.update(dets, dummy)
        if out is None or len(out) == 0:
            continue
        for row in out:
            rows.append([f, row[4], row[0], row[1], row[2], row[3], row[5]])
    io.write_mot_results(out_path, rows)
    return list(GatedSTrack.r_scale_log)


def md5_equal(a: Path, b: Path) -> bool:
    return hashlib.md5(a.read_bytes()).hexdigest() == hashlib.md5(b.read_bytes()).hexdigest()


def stage_run(ds: str, iou_thr: float) -> None:
    io, seqs, det_tag, ref_dir = dataset_ctx(ds)
    require_tracks(ref_dir / "base", seqs)
    run_dir = RUNS_ROOT / f"control_learned_r_{ds}"
    results = prior_variants(run_dir, seqs, iou_thr, dataset=ds, cluster_mode=CLUSTER_MODE,
                             work_point=WORK_POINT, protocol="half-val", **TRACKER_KWARGS)
    run_dir.mkdir(parents=True, exist_ok=True)
    gts = {s: io.load_gt(s, frame_range=io.half_val_range(s)) for s in seqs}
    stab_path = run_dir / "stability.json"

    def save():
        with open(stab_path, "w", encoding="utf-8") as fp:
            json.dump({"config": {"dataset": ds, "seqs": seqs, "iou_thr": iou_thr, "cluster_mode": CLUSTER_MODE,
                                  "work_point": WORK_POINT, "protocol": "half-val",
                                  "models": "MOT17: leave-one-sequence-out; "
                                            "MOT20: trained on all 7 MOT17 seqs (no retraining)",
                                  **TRACKER_KWARGS}, "variants": results}, fp, indent=2, ensure_ascii=False)

    def run(name, kw_of_seq, note):
        if reusable_tracks(run_dir, name, results, seqs, ref_dir / "base" if name == "base" else None):
            if name == "base" and not results[name].get("byte_identical_to_ref"):
                results[name]["byte_identical_to_ref"] = True
                save()
            return results[name]
        r_logs, same_all = [], True
        for seq in seqs:
            out_path = run_dir / name / f"{seq}.txt"
            r_logs += run_sequence(io, det_tag, seq, out_path, kw_of_seq(seq))
            if name == "base":
                ref = ref_dir / "base" / f"{seq}.txt"
                same_all = same_all and ref.is_file() and md5_equal(out_path, ref)
        preds = {s: io.read_mot_results(run_dir / name / f"{s}.txt") for s in seqs}
        per_seq = {s: sm.evaluate_sequence(preds[s], gts[s], iou_thr) for s in seqs}
        overall = sm.aggregate(per_seq)
        lag = lm.aggregate_lag({s: lm.sequence_lag(preds[s], gts[s], iou_thr) for s in seqs})
        r = np.asarray(r_logs, dtype=float)
        results[name] = {"note": note, "r_scale_mean": float(r.mean()) if len(r) else 1.0,
                         "r_scale_median": float(np.median(r)) if len(r) else 1.0,
                         "r_scale_frac_lt_1": float(np.mean(r < 1.0 - 1e-9)) if len(r) else 0.0,
                         "per_seq": per_seq, "overall": overall, "lag": lag}
        if name == "base":
            results[name]["byte_identical_to_ref"] = bool(same_all)
        save()
        print(f"  {name:18s} R̄={results[name]['r_scale_mean']:7.3f}  RJ={overall['RJ_mean']:.4f}  "
              f"Lag={lag['Lag_mean']:+.4f}"
              + (f"  md5 {'✅' if same_all else '❌'}" if name == "base" else ""))
        return results[name]

    print(f"ByteTrack | {ds} half-val | learned r (control_learned_r)\n")
    base = run("base", lambda s: dict(), "host (zero gains)")
    if not results["base"]["byte_identical_to_ref"]:
        raise SystemExit("base differs from the reference; fix that before running")
    wp = run("work_point", lambda s: dict(WORK_POINT), "three-signal gains (hand-written rule)")
    for sd in SEEDS:
        def kw_free(seq, sd=sd):
            ho = seq if ds == "mot17" else "all"
            return dict(r_mode="learned_free", learned_model=load_model(sd, ho))

        def kw_amp(seq, sd=sd):
            ho = seq if ds == "mot17" else "all"
            return dict(r_mode="learned_amp", learned_model=load_model(sd, ho))
        run(f"learned_free_s{sd}", kw_free, f"learned r, may shrink or enlarge, seed {sd}")
        run(f"learned_amp_s{sd}", kw_amp, f"learned r, enlarge only, seed {sd}")

    # third variant, learned order + hand-written magnitude: r = max(1, α·r̂), α bisected to the jitter
    # of the gains (set on MOT17, MOT20 reuses the same α unchanged, as for the main gains).
    # Answers: why not simply scale the learned r up?
    target = wp["overall"]["RJ_mean"]
    alpha_path = RUN / "learned_scaled_alpha.json"
    if ds == "mot17":
        def rj_at(alpha, sd=0):
            v = run(f"learned_scaled_a{alpha:g}_s{sd}",
                    lambda seq: dict(r_mode="learned_amp", learned_model=load_model(sd, seq), learned_gain=alpha),
                    f"learned order + hand-written magnitude: r = max(1, {alpha:g}·r̂), seed {sd}")
            return v["overall"]["RJ_mean"]
        lo_a, hi_a = 1.0, 8.0
        rj_hi = rj_at(hi_a)
        while rj_hi > target and hi_a < 256:
            lo_a, hi_a = hi_a, hi_a * 2
            rj_hi = rj_at(hi_a)
        for _ in range(7):
            mid = round(0.5 * (lo_a + hi_a), 3)
            rj_mid = rj_at(mid)
            if abs(rj_mid - target) / target <= 0.0005:
                break
            if rj_mid > target:
                lo_a = mid
            else:
                hi_a = mid
        cands = [n for n in results if n.startswith("learned_scaled_a") and n.endswith("_s0")]
        best = min(cands, key=lambda n: abs(results[n]["overall"]["RJ_mean"] - target))
        alpha_star = float(best.split("_a")[1].split("_s")[0])
        results[best]["matched"] = True
        save()
        json.dump({"alpha": alpha_star, "matched_variant": best, "target_rj": target}, open(alpha_path, "w"), indent=2)
        print(f"  matched point {best}: RJ={results[best]['overall']['RJ_mean']:.4f} "
              f"(target {target:.4f}) → α* = {alpha_star:g}")
    else:
        if not alpha_path.is_file():
            raise SystemExit("run --dataset mot17 first to get α*")
        alpha_star = float(json.load(open(alpha_path))["alpha"])
    for sd in SEEDS:
        run(f"learned_scaled_a{alpha_star:g}_s{sd}",
            lambda seq, sd=sd: dict(r_mode="learned_amp", learned_model=load_model(sd, seq if ds == "mot17" else "all"),
                                    learned_gain=alpha_star),
            f"learned order + hand-written magnitude: r = max(1, {alpha_star:g}·r̂), seed {sd}")

    base_rj, base_lag = base["overall"]["RJ_mean"], base["lag"]["Lag_mean"]
    print(f"\n  {'variant':18s} {'R̄':>7s} {'r<1':>7s} {'RJ':>8s} {'ΔRJ%':>8s} {'Δlag':>8s}")
    for name, v in results.items():
        rj = v["overall"]["RJ_mean"]
        print(f"  {name:18s} {v['r_scale_mean']:7.3f} {v.get('r_scale_frac_lt_1', 0.0):7.2f} {rj:8.4f} "
              f"{(1 - rj / base_rj) * 100:+8.2f} {v['lag']['Lag_mean'] - base_lag:+8.4f}")
    print(f"\nwritten: {stab_path}\nnext: python tools/eval_hota.py --tag control_learned_r_{ds} "
          f"--half-val --dataset {ds}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "run"], required=True)
    ap.add_argument("--dataset", choices=["mot17", "mot20"], default="mot17")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    args = ap.parse_args()
    if args.stage == "train":
        stage_train()
    else:
        stage_run(args.dataset, args.iou_thr)


if __name__ == "__main__":
    main()
