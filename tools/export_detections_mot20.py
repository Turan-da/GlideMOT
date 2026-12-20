# -*- coding: utf-8 -*-
"""YOLOX-X detection export for MOT20 (by default only the half-val frames).

The post-processing settings, normalisation, input size and the two detection
pools are the same as for MOT17 (export_detections_mot17.py): ByteTrack's yolox_x_mix_mot20_ch.py and
yolox_x_ablation.py agree on these fields (test_size (800, 1440), test_conf 0.1,
nmsthre 0.7, one class, YOLOX-X depth 1.33 / width 1.25). Only two things change:

    weights  yolox_x_MOT17_ablation.pt  ->  yolox_x_MOT20_ablation.pt
    data     mot17_io                   ->  mot20_io

One difference from export_detections_mot17.py: by default only the half-val frames are exported
(--frames halfval). The first half of each sequence is training data of these
weights and is never evaluated, and skipping it halves the export time. The
density statistics in meta.json therefore describe the half-val frames, and
meta.json records the frame policy and the frame range of every sequence.
Use --frames full for whole sequences.

Usage
-----
  python tools/export_detections_mot20.py
  python tools/export_detections_mot20.py --skip-existing     # resume
  python tools/export_detections_mot20.py --frames full       # whole sequences
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import DET_ROOT, WEIGHTS_ROOT  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import mot20_io as io                             # noqa: E402
from glidemot.yolox_detector import (YoloXDetector,             # noqa: E402
                                     max_pairwise_iou)
# statistics and hashes reuse export_detections_mot17.py, so the three datasets are summarised the same way
from export_detections_mot17 import (SETTINGS, _summarize,      # noqa: E402
                                     sha256_of)


def frame_range_of(seq: str, policy: str) -> tuple:
    """Frame range (inclusive) to export under the given policy."""
    if policy == "halfval":
        return io.half_val_range(seq)
    if policy == "full":
        return (1, io.read_seqinfo(seq)["length"])
    raise ValueError(f"unknown frames policy: {policy}")


def export_sequence(det, seq: str, out_dir: Path, policy: str,
                    skip_existing: bool = False) -> dict:
    """Run one sequence over the given frames, write the .npz file and return statistics.

    `length` in the statistics is the number of exported frames, not the sequence
    length; otherwise the fps and the share of frames with duplicates would be
    diluted by frames that were not exported.
    """
    lo, hi = frame_range_of(seq, policy)
    n_export = hi - lo + 1
    npz_path = out_dir / f"{seq}.npz"

    if skip_existing and npz_path.is_file():
        z = np.load(npz_path)
        payload = {k: z[k] for k in z.files}
        stat = _summarize(seq, n_export, payload, None)
        stat["frame_range"] = [lo, hi]
        print(f"  [{seq}] exists, skipped | frames {lo}..{hi} | "
              f"main={stat['n_main']:7d} loose={stat['n_loose']:8d} | "
              f"max pairwise IoU={stat['max_pairwise_iou']:.3f}")
        return stat

    acc = {k: {"frames": [], "boxes": []} for k in SETTINGS}
    t0 = time.time()
    peak_loose = 0

    for f in range(lo, hi + 1):
        path = io.image_path(seq, f)
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"{seq}: cannot read frame {f}: {path}")
        out = det.detect_multi(img, SETTINGS)
        for k, d in out.items():
            if len(d):
                acc[k]["frames"].append(np.full(len(d), f, dtype=np.int32))
                acc[k]["boxes"].append(d)
        peak_loose = max(peak_loose, len(out.get("loose", [])))

    payload = {}
    for k in SETTINGS:
        fr = (np.concatenate(acc[k]["frames"]) if acc[k]["frames"]
              else np.zeros(0, dtype=np.int32))
        bx = (np.concatenate(acc[k]["boxes"]) if acc[k]["boxes"]
              else np.zeros((0, 5), dtype=np.float32))
        payload[f"{k}_frames"], payload[f"{k}_boxes"] = fr, bx
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **payload)

    stat = _summarize(seq, n_export, payload, time.time() - t0)
    stat["frame_range"] = [lo, hi]
    stat["peak_loose_per_frame"] = int(peak_loose)
    print(f"  [{seq}] frames {lo}..{hi} ({n_export} frames) {stat['seconds']:7.1f}s "
          f"({stat['fps']:.2f} fps) | "
          f"main={stat['n_main']:7d} loose={stat['n_loose']:8d} | "
          f"loose peak={peak_loose:4d}/frame | "
          f"max pairwise IoU={stat['max_pairwise_iou']:.3f} | "
          f"frames with duplicates={stat['frames_with_dup']}/{n_export}")
    return stat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=str, default=",".join(io.TRAIN_SEQS))
    ap.add_argument("--tag", type=str, default="mot20")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--weights", type=str, default=str(
        WEIGHTS_ROOT / "yolox_x_MOT20_ablation.pt"))
    ap.add_argument("--frames", type=str, default="halfval",
                    choices=("halfval", "full"),
                    help="halfval = only the second half, which is evaluated (default; half the time)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip sequences that already have an .npz file (resume)")
    args = ap.parse_args()

    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    out_dir = DET_ROOT / args.tag
    wpath = Path(args.weights)
    if not wpath.is_file():
        raise SystemExit(f"weights not found: {wpath}")

    need_run = (any(not (out_dir / f"{s}.npz").is_file() for s in seqs)
                or not args.skip_existing)
    print(f"[1/2] loading YOLOX-X ({wpath.name})" if need_run
          else "[1/2] all sequences exist; the model is not loaded")
    det = YoloXDetector(wpath, device=args.device) if need_run else None
    if det is not None:
        print(f"  input={det.input_size} num_classes={det.num_classes} "
              f"device={args.device}")
    print("  two post-processing settings: " + "  ".join(
        f"{k}(conf>={c}, nms={n})" for k, (c, n) in SETTINGS.items()))

    ranges = {s: frame_range_of(s, args.frames) for s in seqs}
    total = sum(hi - lo + 1 for lo, hi in ranges.values())
    print(f"\n[2/2] exporting {len(seqs)} sequences / {total} frames"
          f" (frames={args.frames}) -> {out_dir}")
    if args.frames == "halfval":
        print("  Protocol: the first half is training data of these weights and is not exported, "
              "so it cannot be evaluated by mistake.")
    stats = {seq: export_sequence(det, seq, out_dir, args.frames,
                                  args.skip_existing) for seq in seqs}

    meta = {
        "weights": wpath.name,
        "weights_sha256": sha256_of(wpath),
        "detector": "YOLOX-X (SparseTrack MOT20 ablation)",
        "trained_on": "CrowdHuman + MOT20 train first half",
        "protocol_note": ("trained on the first half of MOT20 train; by default this export covers only "
                          "the half-val frames (second half), so training frames cannot be evaluated"),
        "frame_policy": args.frames,
        "split": "train (4 sequences, half-val range)",
        "input_size": list(YoloXDetector.TEST_SIZE),
        "num_classes": YoloXDetector.NUM_CLASSES,
        "normalization": {"mean": [0.485, 0.456, 0.406],
                          "std": [0.229, 0.224, 0.225]},
        "settings": {k: {"conf_thre": c, "nms_thre": n}
                     for k, (c, n) in SETTINGS.items()},
        "per_seq": stats,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2, ensure_ascii=False)

    tot_m = sum(s["n_main"] for s in stats.values())
    tot_l = sum(s["n_loose"] for s in stats.values())
    tot_f = sum(s["length"] for s in stats.values())
    dup_f = sum(s["frames_with_dup"] for s in stats.values())
    secs = [s["seconds"] for s in stats.values() if s["seconds"]]
    print("\n" + "=" * 82)
    print(f"  export done: {len(seqs)} sequences / {tot_f} frames ({args.frames})")
    print(f"  boxes: main={tot_m} loose={tot_l} ({tot_l - tot_m} more)")
    print(f"  density: main={tot_m/tot_f:.1f} boxes/frame  loose={tot_l/tot_f:.1f} boxes/frame"
          f"   ← MOT17: 24.7 / 90.5")
    print(f"  frames with near-duplicates (IoU>=0.5): {dup_f}/{tot_f} = {dup_f/tot_f*100:.1f}%"
          f"   ← source of signal ①; if this is too low, the dispersion carries no information")
    print(f"  mean (1 - conf): "
          f"{np.mean([s['mean_one_minus_conf'] for s in stats.values()]):.4f}"
          f"   ← source of signal ②")
    if secs:
        print(f"  total time {sum(secs)/3600:.2f} h")
    print("=" * 82)
    print(f"\nwritten: {out_dir}")
    print("next: experiments/main_bytetrack_mot20.py")


if __name__ == "__main__":
    main()
