# -*- coding: utf-8 -*-
"""Add Lag to the variants of existing run folders (key "lag" in their stability.json).

Each run uses its own config.iou_thr from stability.json, falling back to 0.5
only when that key is absent. --iou-thr checks this value. A mismatch stops
processing before that run is written. Earlier runs may already be updated.
Other Lag settings come from glidemot.lag_metric. Only variants missing "lag"
are updated unless --force is given.

By default both Table V folders must exist (main_bytetrack_mot17_owned and
ablation_flat_r_mot17). Select just the flat-R folder with the first command.

Usage
-----
  python tools/add_lag_to_runs.py --runs ablation_flat_r_mot17 --dataset mot17
  python tools/add_lag_to_runs.py --runs main_bytetrack_mot17_owned,ablation_flat_r_mot17 --dataset mot17
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))
from glidemot.paths import RUNS_ROOT  # noqa: E402
from glidemot.run_inputs import require_tracks  # noqa: E402

from glidemot import lag_metric as lm                           # noqa: E402
from glidemot import mot17_io as io17                           # noqa: E402
from glidemot import mot20_io as io20                           # noqa: E402

RUNS = RUNS_ROOT
DEFAULT_RUNS = "main_bytetrack_mot17_owned,ablation_flat_r_mot17"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=DEFAULT_RUNS,
                    help="comma-separated run folders (default: %(default)s)")
    ap.add_argument("--dataset", default="mot17", choices=["mot17", "mot20"])
    ap.add_argument("--iou-thr", type=float,
                    help="check only: must match config.iou_thr (0.5 if absent) for each run")
    ap.add_argument("--force", action="store_true", help="recompute also where a lag key exists")
    args = ap.parse_args()
    io = io17 if args.dataset == "mot17" else io20
    seqs = list(io.FRCNN_TRAIN_SEQS) if args.dataset == "mot17" else list(io20.TRAIN_SEQS)
    for run in [r.strip() for r in args.runs.split(",") if r.strip()]:
        stab_path = RUNS / run / "stability.json"
        data = json.loads(stab_path.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        selected = cfg.get("seqs", seqs)
        iou_thr = cfg.get("iou_thr", 0.5)
        if args.iou_thr is not None and args.iou_thr != iou_thr:
            raise SystemExit(f"--iou-thr must match {iou_thr} in {stab_path}")
        if not selected or len(set(selected)) != len(selected) or not set(selected).issubset(seqs):
            raise SystemExit(f"Sequence list in {stab_path} does not match --dataset {args.dataset}")
        pending = {k: v for k, v in data["variants"].items() if "lag" not in v or args.force}
        if not pending:
            continue
        for name in pending:
            require_tracks(RUNS / run / name, selected)
        gts = {s: io.load_gt(s, io.half_val_range(s)) for s in selected}
        for name, v in pending.items():
            d = RUNS / run / name
            per_seq = {s: lm.sequence_lag(io.read_mot_results(d / f"{s}.txt"), gts[s], iou_thr) for s in selected}
            v["lag"] = lm.aggregate_lag(per_seq)
            v["lag"]["_note"] = ("added by tools/add_lag_to_runs.py: lag_metric defaults "
                                 "(min_len 20, min_speed 0.5, τ in [−2, 3], step 0.05)")
            print(f"  [{run}] {name:14s} Lag={v['lag']['Lag_mean']:+.4f}  segments {int(v['lag']['n_seg_used'])}")
        with open(stab_path, "w", encoding="utf-8") as fp:
            json.dump(data, fp, indent=2, ensure_ascii=False)
        print(f"  written back: {stab_path} ({len(pending)} variants)")


if __name__ == "__main__":
    main()
