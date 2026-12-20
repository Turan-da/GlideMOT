# -*- coding: utf-8 -*-
"""Downstream proxy: a second-order servo loop follows the tracker output; its aiming error and actuator effort
are measured (Table IV, Table S4).

Motivation
----------
Box jitter makes a control loop oscillate, and the lag of an added smoother
slows the response of the system. This script turns both statements into
numbers in the cheapest way: a standard second-order position loop (visual-servo
position bandwidth 3–7 Hz, as given by Radke et al.) takes the box centre output
by the tracker as its reference, and two quantities are measured:

* aiming error (px): RMS distance between the actuator position and the GT
  centre at the frame instants. Lag is paid for here.
* effort (px/s²): RMS of the actuator acceleration command, proportional to
  the motor torque on an inertial load. Jitter is paid for here.

Servo model
-----------
    p̈ = ω²(r − p) − 2ζω ṗ,   ω = 2π f_b,  ζ = 0.7,  f_b ∈ {2, 3, 5, 7, 10} Hz (5 Hz is the main setting)

x and y are independent and use the same model. Two ways to hold the reference r(t):
* zoh: the output of a frame is held until the next frame (the standard
  assumption for a sampled system; main setting);
* lin: within an interval the reference moves linearly from the previous
  frame's output to the current one (linear interpolation with a one-frame
  delay, a common way to smooth a reference).
Exact discretisation (matrix exponential), 10 sub-steps per frame, the reference
treated as constant within a sub-step.
Initial state: p(0) = r₀, ṗ(0) = (r₁ − r₀)·fps. The first 10 frames are warm-up
and are not counted in either metric.

Samples
-------
Segments are selected exactly as for the Lag metric (lag_metric): contiguous
segments of one (track, GT) chain, >= 20 frames, mean GT speed >= 0.5 px/frame.
The segments are first pooled by frame count into a per-sequence RMS, then
macro-averaged over sequences (the same aggregation as RJ / Lag).
Methods: ByteTrack host / GlideMOT / jitter-matched EMA / jitter-matched One
Euro / NSA (the opposite direction, as a control), on MOT17 and MOT20. An extra
row, gt, feeds the GT centre directly to the servo as its reference on the
host's segments: the servo's own error and effort under perfect measurement,
i.e. the floor.

Usage
-----
  python experiments/servo_proxy.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import require_tracks  # noqa: E402

from glidemot import lag_metric as lm                           # noqa: E402
from glidemot import mot17_io as io17                           # noqa: E402
from glidemot import mot20_io as io20                           # noqa: E402
from glidemot import stability_mot as sm                        # noqa: E402

RUNS = RUNS_ROOT
OUT_DIR = RUNS / "servo_proxy"
METHODS = {
    "mot17": {"base": "main_bytetrack_mot17_owned/base", "ours": "main_bytetrack_mot17_owned/tri1",
              "ema": "control_rules_smoothers_mot17/ema_a0767", "oneeuro": "control_oneeuro_beta_mot17/oe_c3.8_b0.1",
              "nsa": "control_rules_smoothers_mot17/nsa"},
    "mot20": {"base": "main_bytetrack_mot20_owned/base", "ours": "main_bytetrack_mot20_owned/tri1",
              "ema": "control_rules_smoothers_mot20/ema_a0777", "oneeuro": "control_oneeuro_beta_mot20/oe_c2.86_b0.3",
              "nsa": "control_rules_smoothers_mot20/nsa"},
}
BANDWIDTHS = [2.0, 3.0, 5.0, 7.0, 10.0]
ZETA = 0.7
N_SUB = 10
WARMUP = 10
HOLDS = ("zoh", "lin")


def io_of(ds):
    return io17 if ds == "mot17" else io20


def seqs_of(ds):
    return list(io17.FRCNN_TRAIN_SEQS) if ds == "mot17" else list(io20.TRAIN_SEQS)


def centres(boxes):
    b = np.asarray(boxes, dtype=np.float64)
    return 0.5 * (b[:, :2] + b[:, 2:])


def segments(pred, gt, iou_thr=0.5, min_len=20, min_speed=0.5):
    """[(c_pred L×2, c_gt L×2)], with the same thresholds as lag_metric.sequence_lag."""
    pairs_by_frame = sm.match_all_frames(pred, gt, iou_thr)
    link = {}
    for f, m in pairs_by_frame.items():
        for tid, gid in m.items():
            link.setdefault((int(tid), int(gid)), []).append(int(f))
    out = []
    for (tid, gid), fs in link.items():
        for seg in lm._segments(sorted(fs)):
            if len(seg) < min_len:
                continue
            cp = centres([pred[f][tid] for f in seg])
            cg = centres([gt[f][gid] for f in seg])
            step = np.hypot(*(np.diff(cg, axis=0).T))
            if float(step.mean()) < min_speed:
                continue
            out.append((cp, cg))
    return out


def simulate(segs, fps, f_b, zeta=ZETA, hold="zoh", n_sub=N_SUB, warm=WARMUP):
    """Simulate all segments of one sequence in a batch. Returns four (n_seg,) arrays:
    (aim_sq_sum, n_frames, acc_sq_sum, n_sub_steps).

    Augmented state z = [p, v, r, ṟ]: within a frame r changes at the constant rate ṟ
    (ṟ = 0 for zoh), so the whole system is autonomous and linear; the transition
    matrices of a sub-step and of a whole frame are given exactly by the matrix
    exponential, and the accelerations of all sub-steps in a frame are computed at once.
    """
    w = 2.0 * np.pi * f_b
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [-w * w, -2.0 * zeta * w, w * w, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, 0.0, 0.0]])
    T = 1.0 / fps
    C = np.array([-w * w, -2.0 * zeta * w, w * w, 0.0])                      # acceleration = C · z
    # (n_sub, 4): acceleration of sub-step j = C_sub[j] · z_k
    C_sub = np.stack([C @ expm(A * (j * T / n_sub)) for j in range(n_sub)])
    Phi_T = expm(A * T)

    n = len(segs)
    lens = np.array([len(cp) for cp, _ in segs])
    L = int(lens.max())
    R = np.empty((n, L, 2))
    G = np.empty((n, L, 2))
    for i, (cp, cg) in enumerate(segs):
        # pad the tail with the last value only to avoid NaN; not counted in the metrics
        R[i, :len(cp)] = cp
        R[i, len(cp):] = cp[-1]
        G[i, :len(cg)] = cg
        G[i, len(cg):] = cg[-1]

    p = R[:, 0].copy()
    v = (R[:, 1] - R[:, 0]) * fps
    aim_sq = np.zeros(n)
    n_fr = np.zeros(n)
    acc_sq = np.zeros(n)
    n_st = np.zeros(n)
    for k in range(L):
        valid = (k < lens) & (k >= warm)
        if valid.any():
            e2 = np.sum((p - G[:, k]) ** 2, axis=1)
            aim_sq[valid] += e2[valid]
            n_fr[valid] += 1
        if k == L - 1:
            break
        if hold == "zoh":
            r0, rdot = R[:, k], np.zeros_like(p)
        else:                                                   # within a frame, move linearly from r_{k-1} to r_k
            r_prev = R[:, k - 1] if k > 0 else R[:, k]
            r0, rdot = r_prev, (R[:, k] - r_prev) / T
        z = np.stack([p, v, r0, rdot], axis=1)                              # (n, 4, 2)
        # the interval after the last frame of a segment is not counted
        valid_int = (k < lens - 1) & (k >= warm)
        if valid_int.any():
            acc = np.tensordot(C_sub, z, axes=([1], [1]))                   # (n_sub, n, 2)
            a2 = np.sum(acc ** 2, axis=(0, 2))
            acc_sq[valid_int] += a2[valid_int]
            n_st[valid_int] += n_sub
        z = np.matmul(Phi_T, z)
        p, v = z[:, 0], z[:, 1]
    return aim_sq, n_fr, acc_sq, n_st


def pooled(aim_sq, n_fr, acc_sq, n_st):
    return float(np.sqrt(aim_sq.sum() / n_fr.sum())), float(np.sqrt(acc_sq.sum() / n_st.sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iou-thr", type=float, default=0.5)
    args = ap.parse_args()
    for ds, variants in METHODS.items():
        for directory in variants.values():
            require_tracks(RUNS / directory, seqs_of(ds))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {"config": {"iou_thr": args.iou_thr, "zeta": ZETA, "bandwidths_hz": BANDWIDTHS, "n_sub": N_SUB,
                         "warmup_frames": WARMUP, "holds": list(HOLDS),
                         "segments": "lag_metric protocol: contiguous (track,GT) link, >=20 frames, "
                                     "GT mean speed >=0.5 px/frame",
                         "aggregation": "per-sequence pooled RMS over evaluated frames / sub-steps, "
                                        "macro mean over sequences"}}
    for ds in ("mot17", "mot20"):
        io = io_of(ds)
        seqs = seqs_of(ds)
        fps = {s: float(io.read_seqinfo(s)["fps"]) for s in seqs}
        gts = {s: io.load_gt(s, io.half_val_range(s)) for s in seqs}
        segs = {m: {s: segments(io17.read_mot_results(RUNS / d / f"{s}.txt"), gts[s], args.iou_thr) for s in seqs}
                for m, d in METHODS[ds].items()}
        segs["gt"] = {s: [(cg, cg) for _, cg in segs["base"][s]] for s in seqs}
        counts = {m: int(sum(len(v) for v in segs[m].values())) for m in segs}
        print(f"== {ds}  segments " + "  ".join(f"{m}:{c}" for m, c in counts.items())
              + "  fps " + ", ".join(f"{s[-8:]}={int(f)}" for s, f in fps.items()))
        res = {"n_segments": counts, "fps": fps, "runs": {}}
        for hold in HOLDS:
            for fb in BANDWIDTHS:
                block = {}
                for m in segs:
                    per_seq = {}
                    for s in seqs:
                        if not segs[m][s]:
                            continue
                        aim, eff = pooled(*simulate(segs[m][s], fps[s], fb, hold=hold))
                        per_seq[s] = {"aim_rms_px": aim, "effort_rms_px_s2": eff, "n_seg": len(segs[m][s])}
                    block[m] = {"aim_rms_px": float(np.mean([v["aim_rms_px"] for v in per_seq.values()])),
                                "effort_rms_px_s2": float(np.mean([v["effort_rms_px_s2"] for v in per_seq.values()])),
                                "per_seq": per_seq}
                b = block["base"]
                for m, v in block.items():
                    v["aim_rel_pct"] = (v["aim_rms_px"] / b["aim_rms_px"] - 1.0) * 100.0
                    v["effort_rel_pct"] = (v["effort_rms_px_s2"] / b["effort_rms_px_s2"] - 1.0) * 100.0
                res["runs"][f"{hold}_{fb:g}hz"] = block
                print(f"  {hold} {fb:>4g} Hz | " + " | ".join(
                    f"{m}: aim {v['aim_rms_px']:.2f}px ({v['aim_rel_pct']:+.1f}%) "
                    f"eff {v['effort_rms_px_s2']:.0f} ({v['effort_rel_pct']:+.1f}%)"
                    for m, v in block.items()))
        result[ds] = res
    with open(OUT_DIR / "servo.json", "w", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2, ensure_ascii=False)
    print(f"\nwritten: {OUT_DIR / 'servo.json'}")


if __name__ == "__main__":
    main()
