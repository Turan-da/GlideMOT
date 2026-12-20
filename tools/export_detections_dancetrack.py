# -*- coding: utf-8 -*-
"""Export YOLOX-X detections for the DanceTrack val split: the main pool and the loose pool.

The post-processing, normalisation, input size and pool definitions are those of
export_detections_mot17.py (MOT17): ByteTrack's `exps/example/dancetrack/yolox_x.py` and the MOT17
`yolox_x_ablation.py` agree on these fields (input/test_size (800, 1440),
test_conf 0.1, nmsthre 0.7, one class, YOLOX-X depth 1.33 / width 1.25).
Only two things change:

    weights  yolox_x_MOT17_ablation.pt  ->  yolox_x_dancetrack_ablation.pt
    data     mot17_io                   ->  dancetrack_io

It is a separate script, not an option of export_detections_mot17.py, so that the MOT17 export
stays exactly as it is.

Protocol
--------
No half-val split is needed: val is DanceTrack's official held-out split
(`train_ann="train.json"`, `val_ann="val.json"` in yolox_x.py), so the weights
have not seen it, and the whole val split (25 sequences, 25,508 frames) is used.

Usage
-----
  python tools/export_detections_dancetrack.py
  python tools/export_detections_dancetrack.py --skip-existing     # resume

About 3.3 fps on a GTX 1060 (302 ms per frame without fp16); the 25,508 frames
take about 2.1 h.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import DET_ROOT, WEIGHTS_ROOT  # noqa: E402
sys.path.insert(0, str(_HERE.parent))

from glidemot import dancetrack_io as dio                   # noqa: E402
from glidemot.yolox_detector import (YoloXDetector,         # noqa: E402
                                     max_pairwise_iou)
# statistics and hashes are reused from export_detections_mot17.py, so both datasets are summarised the same way
from export_detections_mot17 import (SETTINGS, _summarize,  # noqa: E402
                                     sha256_of)


def export_sequence(det, seq: str, out_dir: Path,
                    skip_existing: bool = False) -> dict:
    """Run one sequence (all frames), write the .npz file and return its statistics.

    The same as `export_sequence` in export_detections_mot17.py except for two things: `dio` instead of
    `io`, and the image names from `dio.image_path` (DanceTrack uses 8 digits,
    MOT17 6).
    """
    info = dio.read_seqinfo(seq)
    npz_path = out_dir / f"{seq}.npz"

    if skip_existing and npz_path.is_file():
        z = np.load(npz_path)
        payload = {k: z[k] for k in z.files}
        stat = _summarize(seq, info["length"], payload, None)
        print(f"  [{seq}] exists, skipped | main={stat['n_main']:6d} "
              f"loose={stat['n_loose']:6d} | max pairwise IoU={stat['max_pairwise_iou']:.3f}")
        return stat

    acc = {k: {"frames": [], "boxes": []} for k in SETTINGS}
    t0 = time.time()

    for f in range(1, info["length"] + 1):
        path = dio.image_path(seq, f)
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"{seq}: cannot read frame {f}: {path}")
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
          f"max pairwise IoU={stat['max_pairwise_iou']:.3f} | "
          f"frames with duplicates={stat['frames_with_dup']}/{info['length']}")
    return stat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=str, default=",".join(dio.VAL_SEQS))
    ap.add_argument("--tag", type=str, default="dancetrack")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--weights", type=str, default=str(
        WEIGHTS_ROOT / "yolox_x_dancetrack_ablation.pt"))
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

    total = sum(dio.read_seqinfo(s)["length"] for s in seqs)
    print(f"\n[2/2] exporting {len(seqs)} sequences / {total} frames -> {out_dir}")
    stats = {seq: export_sequence(det, seq, out_dir, args.skip_existing)
             for seq in seqs}

    meta = {
        "weights": wpath.name,
        "weights_sha256": sha256_of(wpath),
        "detector": "YOLOX-X (DanceTrack ablation)",
        "trained_on": "DanceTrack train split (official exps/example/dancetrack/yolox_x.py)",
        "protocol_note": ("val is the official held-out split, not seen by the weights; "
                          "the whole val split is evaluated, no half-val split"),
        "split": "val (25 sequences)",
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
    print("\n" + "=" * 78)
    print(f"  export done: {len(seqs)} sequences / {tot_f} frames")
    print(f"  boxes: main={tot_m} loose={tot_l} ({tot_l - tot_m} more)")
    print(f"  frames with near-duplicates (IoU>=0.5): {dup_f}/{tot_f} = {dup_f/tot_f*100:.1f}%"
          f"   ← source of signal ①; if this is too low, the dispersion carries no information")
    print(f"  mean (1 - conf): "
          f"{np.mean([s['mean_one_minus_conf'] for s in stats.values()]):.4f}"
          f"   ← source of signal ②")
    if secs:
        print(f"  total time {sum(secs)/3600:.2f} h")
    print("=" * 78)
    print(f"\nwritten: {out_dir}")
    print("next: experiments/main_bytetrack_dancetrack.py")


if __name__ == "__main__":
    main()
