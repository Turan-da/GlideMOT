# -*- coding: utf-8 -*-
"""Export YOLOX-X detections for MOT17: the main pool and the loose pool.

Why the detections are exported again
-------------------------------------
The public MOT17 detections (det/det.txt) carry almost no detector uncertainty:

                                 public detections    YOLOX-X loose pool (one frame)
  share with conf == 1.000            74.2%         ->        0.0%
  max pairwise IoU in a frame         0.300         ->        0.949

With the public detections, (1 - conf) is 0 for most boxes, so signal ② has
nothing to work with (measured: even k = 50 reduces the jitter by only 1.2%),
and there are no near-duplicate boxes from which a candidate cluster could be
formed, so there is no signal ①.

Two pools from one forward pass
-------------------------------
  main   conf >= 0.10, NMS 0.70   ByteTrack's inference setting; the association
                                  input of every host and every control
  loose  conf >= 0.01, NMS 0.95   keeps near-duplicate and low-score boxes; used
                                  only for the dispersion signal
Both pools come from the same network forward pass and differ only in the
post-processing.

Protocol
--------
The weights were trained on the first half of each MOT17 train sequence. All
frames are exported, but only the second half is evaluated
(`mot17_io.half_val_range`).

Usage
-----
  python tools/export_detections_mot17.py
  options: --seqs ... --tag ... --device cpu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)  # fuse_model / meshgrid warnings

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import DET_ROOT, WEIGHTS_ROOT  # noqa: E402

from glidemot import mot17_io as io                              # noqa: E402
from glidemot.yolox_detector import YoloXDetector, max_pairwise_iou  # noqa: E402

# the two post-processing settings; the main values come from yolox_x_ablation.py:23-24
# (ByteTrack's inference setting); other values would change the association input of every method
SETTINGS = {"main": (0.10, 0.70), "loose": (0.01, 0.95)}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            b = fp.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _summarize(seq: str, length: int, payload: dict, seconds: float | None) -> dict:
    """Statistics computed from the file on disk, so that a fresh run and a resumed run report them the same way."""
    conf_loose = payload["loose_boxes"][:, 4]
    lf, lb = payload["loose_frames"], payload["loose_boxes"]
    max_ious = [max_pairwise_iou(lb[lf == f]) for f in np.unique(lf)] if len(lf) else []
    return {
        "length": length,
        "n_main": int(len(payload["main_boxes"])),
        "n_loose": int(len(payload["loose_boxes"])),
        "conf_eq_one_pct": float((conf_loose >= 0.9999).mean() * 100) if len(conf_loose) else 0.0,
        "mean_one_minus_conf": float((1 - conf_loose).mean()) if len(conf_loose) else 0.0,
        "max_pairwise_iou": float(np.max(max_ious)) if max_ious else 0.0,
        "frames_with_dup": int(sum(1 for v in max_ious if v >= 0.5)),
        "seconds": None if seconds is None else round(seconds, 1),
        "fps": None if seconds is None else round(length / seconds, 2),
    }


def export_sequence(det, seq: str, out_dir: Path,
                    skip_existing: bool = False) -> dict:
    """Run one sequence (all frames), write the .npz file and return its statistics.

    skip_existing: if the .npz file exists, do not run again; recompute the
    statistics from the file (resume). The statistics are not stored in the .npz
    file but recomputed every time, so that a fresh run and a file read back both
    go through `_summarize`.
    """
    info = io.read_seqinfo(seq)
    npz_path = out_dir / f"{seq}.npz"

    if skip_existing and npz_path.is_file():
        z = np.load(npz_path)
        payload = {k: z[k] for k in z.files}
        stat = _summarize(seq, info["length"], payload, None)
        print(f"  [{seq}] exists, skipped | main={stat['n_main']:6d} "
              f"loose={stat['n_loose']:6d} | conf==1 share={stat['conf_eq_one_pct']:.2f}% "
              f"| max pairwise IoU={stat['max_pairwise_iou']:.3f}")
        return stat

    img_dir = io.seq_dir(seq) / "img1"
    acc = {k: {"frames": [], "boxes": []} for k in SETTINGS}
    t0 = time.time()

    for f in range(1, info["length"] + 1):
        img = cv2.imread(str(img_dir / f"{f:06d}.jpg"))
        if img is None:
            raise FileNotFoundError(f"{seq}: cannot read frame {f}: {img_dir}")
        out = det.detect_multi(img, SETTINGS)
        for k, d in out.items():
            if len(d):
                acc[k]["frames"].append(np.full(len(d), f, dtype=np.int32))
                acc[k]["boxes"].append(d)

    payload = {}
    for k in SETTINGS:
        fr = (np.concatenate(acc[k]["frames"]) if acc[k]["frames"]
              else np.zeros(0, dtype=np.int32))
        bx = (np.concatenate(acc[k]["boxes"]) if acc[k]["boxes"]
              else np.zeros((0, 5), dtype=np.float32))
        payload[f"{k}_frames"], payload[f"{k}_boxes"] = fr, bx
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **payload)

    stat = _summarize(seq, info["length"], payload, time.time() - t0)
    print(f"  [{seq}] {info['length']:4d} frames {stat['seconds']:6.1f}s "
          f"({stat['fps']:.2f} fps) | "
          f"main={stat['n_main']:6d} loose={stat['n_loose']:6d} | "
          f"conf==1 share={stat['conf_eq_one_pct']:.2f}% | "
          f"max pairwise IoU={stat['max_pairwise_iou']:.3f} | "
          f"frames with duplicates={stat['frames_with_dup']}/{info['length']}")
    return stat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=str, default=",".join(io.FRCNN_TRAIN_SEQS))
    ap.add_argument("--tag", type=str, default="mot17")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--weights", type=str,
                    default=str(WEIGHTS_ROOT / "yolox_x_MOT17_ablation.pt"))
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip sequences that already have an .npz file (resume)")
    args = ap.parse_args()

    seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    out_dir = DET_ROOT / args.tag
    wpath = Path(args.weights)

    need_run = any(not (out_dir / f"{s_}.npz").is_file() for s_ in seqs)         or not args.skip_existing
    print(f"[1/2] loading YOLOX-X ({wpath.name})" if need_run
          else "[1/2] all sequences exist; the model is not loaded")
    det = YoloXDetector(wpath, device=args.device) if need_run else None
    if det is not None:
        print(f"  input={det.input_size} num_classes={det.num_classes} "
              f"device={args.device}")
    print(f"  two post-processing settings: " + "  ".join(
        f"{k}(conf>={c}, nms={n})" for k, (c, n) in SETTINGS.items()))

    print(f"\n[2/2] exporting {len(seqs)} sequences -> {out_dir}")
    stats = {seq: export_sequence(det, seq, out_dir, args.skip_existing)
             for seq in seqs}

    meta = {
        "weights": wpath.name,
        "weights_sha256": sha256_of(wpath),
        "detector": "YOLOX-X (ByteTrack MOT17 ablation)",
        "trained_on": "CrowdHuman + MOT17 train first half",
        "protocol_warning": "trained on the first half of MOT17 train; evaluate on the second half (half-val) only",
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
    print("\n" + "=" * 78)
    print("  export done. Compared with the public MOT17 detections (same measures):")
    print("  " + "-" * 74)
    print(f"  {'':22s} {'MOT17 public':>16s} {'this YOLOX-X':>16s}")
    print(f"  {'share conf == 1.000':22s} {'74.20%':>16s} "
          f"{np.mean([s['conf_eq_one_pct'] for s in stats.values()]):>15.2f}%")
    print(f"  {'mean (1 - conf)':22s} {'0.0173':>16s} "
          f"{np.mean([s['mean_one_minus_conf'] for s in stats.values()]):>16.4f}")
    print(f"  {'max pairwise IoU':22s} {'0.300':>16s} "
          f"{max(s['max_pairwise_iou'] for s in stats.values()):>16.3f}")
    print("  " + "-" * 74)
    print(f"  boxes: main={tot_m} loose={tot_l} ({tot_l - tot_m} more)")
    print(f"  frames with near-duplicates (IoU>=0.5): {dup_f}/{tot_f} = {dup_f/tot_f*100:.1f}%")
    print("=" * 78)
    print(f"\nwritten: {out_dir}")
    print("Note: evaluate on half-val (the second half) only; the first half is training data of these weights.")


if __name__ == "__main__":
    main()
