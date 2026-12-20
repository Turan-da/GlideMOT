"""Shared ByteTrack loop for MOT17, MOT20 and DanceTrack paper runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from glidemot import baseline_proxies as bp
from glidemot import boxmot_bridge, dispersion as dsp, mot17_io, stability_mot as sm
from . import CLUSTER_MODE, TRACKER_KWARGS, WORK_POINT


def default_variants() -> list:
    # Each entry point owns its mutable variant settings.
    return [
        ("base", "host ByteTrack", {}, None, False),
        ("tri1", "①+②+③ (MOT17 gains, unchanged)", dict(WORK_POINT), "ioi", False),
        ("pakf", "PAKF noise rule (control)", dict(enable_u=True, enable_p=True), None, True),
    ]


class ByteTrackRunner:
    """One dataset and split per runner. Only detection signals survive a sequence run."""

    def __init__(self, io, det_tag: str, frame_range):
        self.io = io
        self.det_tag = det_tag
        self.frame_range = frame_range
        self.disp_cache = {}
        self.ovl_cache = {}

    def _detections(self, seq, variant, bounds):
        return self.io.load_yolox_detections(seq, tag=self.det_tag, variant=variant,
                                             frame_range=bounds)

    def dispersion_of(self, seq: str) -> dict:
        """Cache (dispersion, count) by frame, aligned with the main detection rows."""
        if seq not in self.disp_cache:
            bounds = self.frame_range(seq)
            main = self._detections(seq, "main", bounds)
            loose = self._detections(seq, "loose", bounds)
            self.disp_cache[seq] = dsp.sequence_dispersion(
                {f: v[:, :5] for f, v in main.items()},
                {f: v[:, :5] for f, v in loose.items()}, mode=CLUSTER_MODE)
        return self.disp_cache[seq]

    def overlap_of(self, seq: str, kind: str) -> dict:
        key = (seq, kind)
        if key not in self.ovl_cache:
            main = self._detections(seq, "main", self.frame_range(seq))
            self.ovl_cache[key] = {f: bp.frame_proxy(v, kind) for f, v in main.items()}
        return self.ovl_cache[key]

    def run_sequence(self, seq: str, out_path: Path, kwargs: dict,
                     proxy: str | None, is_pakf: bool, *, collect_dispersion=False,
                     measurement_var=None) -> list:
        """Write MOT rows for the inclusive frame range and return a copy of the R log."""
        info = self.io.read_seqinfo(seq)
        lo, hi = self.frame_range(seq)
        dets_by_frame = self._detections(seq, "main", (lo, hi))
        dummy_img = np.zeros((info["height"], info["width"], 3), dtype=np.uint8)

        # Keep BoxMOT optional when loading the protocol or inspecting --help.
        if is_pakf:
            from glidemot.pakf_baseline import PAKFByteTrack as Tracker, PAKFSTrack as Track
        else:
            from glidemot.gated_bytetrack import GatedByteTrack as Tracker, GatedSTrack as Track

        boxmot_bridge.reset_track_ids()
        tracker = Tracker(frame_rate=info["fps"], **{**TRACKER_KWARGS, **kwargs})
        # The sweep supplies dispersion even at zero gain. Only active updates log it.
        use_dispersion = not is_pakf and (collect_dispersion or kwargs.get("disp_gain", 0))
        disp_by_frame = self.dispersion_of(seq) if use_dispersion else None
        ovl_by_frame = self.overlap_of(seq, proxy) if not is_pakf and proxy else None

        rows = []
        for f in range(lo, hi + 1):
            dets = dets_by_frame.get(f, np.zeros((0, 6), dtype=np.float64))
            # Reset every active signal each frame, including empty or same-sized frames.
            if disp_by_frame is not None:
                e = disp_by_frame.get(f)
                tracker.set_dispersion(e[0] if e is not None else np.zeros(len(dets)))
            if ovl_by_frame is not None:
                o = ovl_by_frame.get(f)
                tracker.set_overlap(o if o is not None else np.zeros(len(dets)))
            if measurement_var is not None:
                var = measurement_var.get(f)
                tracker.set_measurement_var(var if var is not None else np.full((len(dets), 4), np.nan))
            out = tracker.update(dets, dummy_img)
            if out is None or len(out) == 0:
                continue
            for row in out:  # x1,y1,x2,y2,id,conf,cls,det_ind
                rows.append([f, row[4], row[0], row[1], row[2], row[3], row[5]])
        self.io.write_mot_results(out_path, rows)
        return list(Track.r_scale_log)

    def evaluate(self, run_sequence, run_dir: Path, variants, seqs, iou_thr: float) -> dict:
        print(f"tracker parameters as on MOT17: {TRACKER_KWARGS}\n")
        results = {}
        for name, note, kw, proxy, is_pakf in variants:
            r_logs = []
            for seq in seqs:
                r_logs += run_sequence(seq, run_dir / name / f"{seq}.txt", kw, proxy, is_pakf)
                print(f"    {seq} done", end="\r")
            if not r_logs:
                raise RuntimeError(f"{name}: empty Kalman update log")
            per_seq = {}
            for seq in seqs:
                per_seq[seq] = sm.evaluate_sequence(
                    self.io.read_mot_results(run_dir / name / f"{seq}.txt"),
                    self.io.load_gt(seq, frame_range=self.frame_range(seq)), iou_thr)
            overall = sm.aggregate(per_seq)
            results[name] = {
                "note": note, "kwargs": kw, "proxy": proxy, "is_pakf": is_pakf,
                "r_scale_mean": float(np.mean(r_logs)), "n_kf_updates": int(len(r_logs)),
                "per_seq": per_seq, "overall": overall,
            }
            print(f"  [{name:6s}] RJ={overall['RJ_mean']:.4f} "
                  f"mean r={results[name]['r_scale_mean']:.4f} "
                  f"Cov={overall['Coverage']*100:.2f}%   ")
        return results


mot17 = ByteTrackRunner(mot17_io, "mot17", mot17_io.half_val_range)


def run_mot17(seq: str, out_path: Path, kwargs: dict, proxy: str | None, *, collect_dispersion=False) -> tuple:
    """Return the R, dispersion and overlap logs used by the MOT17 reports."""
    from glidemot.gated_bytetrack import GatedSTrack

    scales = mot17.run_sequence(seq, out_path, kwargs, proxy, False, collect_dispersion=collect_dispersion)
    return scales, list(GatedSTrack.disp_log), list(GatedSTrack.ovl_log)


def parse_args(default_seqs, default_tag: str, variants):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=str, default=",".join(default_seqs))
    ap.add_argument("--tag", type=str, default=default_tag, help="output folder under runs/")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()
    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    picked = {v.strip() for v in args.only.split(",") if v.strip()}
    selected = [v for v in variants if not picked or v[0] in picked]
    if not selected:
        raise SystemExit("no variant selected")
    return args, seqs, selected


def write_summary(run_dir: Path, config: dict, protocol: str, merged: dict, variants) -> Path:
    """Persist all variants, but print only the variants selected for this invocation."""
    stab_path = run_dir / "stability.json"
    with open(stab_path, "w", encoding="utf-8") as fp:
        json.dump({"schema_version": 1,
                   "config": {**config,
                              "association_detection_pool": "main(conf>=0.10,NMS=0.70)",
                              "dispersion_detection_pool": "loose(conf>=0.01,NMS=0.95)",
                              "cluster_mode": CLUSTER_MODE,
                              "protocol": protocol,
                              "gains_source": "MOT17 half-val, not tuned on this dataset",
                              **TRACKER_KWARGS},
                   "variants": merged}, fp, indent=2, ensure_ascii=False)

    base = merged.get("base", {}).get("overall")
    print("\n" + "=" * 78)
    print(f"  {config['dataset']}, gains set on MOT17 and used unchanged")
    print("  " + "-" * 74)
    print(f"  {'variant':<8s} {'mean r':>9s} {'RJ':>9s} {'RJ drop':>10s} {'coverage':>9s}")
    print("  " + "-" * 74)
    for name, *_ in variants:
        r, o = merged[name], merged[name]["overall"]
        d = ("—" if base is None or name == "base"
             else f"{(1 - o['RJ_mean']/base['RJ_mean'])*100:+.2f}%")
        print(f"  {name:<8s} {r['r_scale_mean']:>9.4f} {o['RJ_mean']:>9.4f} "
              f"{d:>10s} {o['Coverage']*100:>8.2f}%")
    print("  " + "-" * 74)
    return stab_path
