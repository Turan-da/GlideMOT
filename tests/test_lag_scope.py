"""Exercise the flat-R Lag command on temporary runs without MOT data or trackers."""
import json
import os
from pathlib import Path
import runpy
import sys

import pytest

from glidemot import lag_metric, mot17_io, paths


ROOT = Path(__file__).resolve().parents[1]
MAIN = "main_bytetrack_mot17_owned"
FLAT = "ablation_flat_r_mot17"
SEQ = "MOT17-02-FRCNN"
COMMAND = ["tools/add_lag_to_runs.py", "--runs", FLAT, "--dataset", "mot17"]


def make_run(root, tag, iou_thr=None):
    folder = root / tag
    variant = "flat_2.876" if tag == FLAT else "base"
    track = folder / variant / f"{SEQ}.txt"
    track.parent.mkdir(parents=True)
    track.write_text("1,1,10,20,30,40,1,-1,-1,-1\n", encoding="utf-8")
    config = {"seqs": [SEQ]}
    if iou_thr is not None:
        config["iou_thr"] = iou_thr
    summary = folder / "stability.json"
    data = {"config": config, "variants": {variant: {}}}
    summary.write_text(json.dumps(data), encoding="utf-8")
    # Backdate both inputs so an immediate rewrite is visible on coarse clocks.
    for path in (summary, track):
        os.utime(path, (1000000000, 1000000000))
    return summary


def snapshot(folder):
    return {p: (p.stat().st_mtime_ns, p.read_bytes())
            for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def thresholds(tmp_path, monkeypatch):
    seen = []

    def score(pred, gt, iou_thr):
        seen.append(iou_thr)
        return {"Lag_mean": 0.25, "n_seg_used": 1}

    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(mot17_io, "half_val_range", lambda seq: (1, 1))
    monkeypatch.setattr(mot17_io, "load_gt", lambda seq, frames: {})
    monkeypatch.setattr(lag_metric, "sequence_lag", score)
    # The script prepends the workspace to sys.path on import.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", COMMAND.copy())
    return seen


@pytest.mark.parametrize("with_main", [True, False])
@pytest.mark.parametrize("stored, expected", [(0.65, 0.65), (None, 0.5)])
def test_flat_r_only(tmp_path, thresholds, with_main, stored, expected):
    example = ROOT / "experiments/ablation_flat_r.py"
    assert "python " + " ".join(COMMAND) in example.read_text(encoding="utf-8")
    summary = make_run(tmp_path, FLAT, stored)
    if with_main:
        make_run(tmp_path, MAIN, 0.5)
    main = tmp_path / MAIN
    before = snapshot(main)

    runpy.run_path(str(ROOT / COMMAND[0]), run_name="__main__")

    assert thresholds == [expected]
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["variants"]["flat_2.876"]["lag"]["Lag_mean"] == 0.25
    assert main.exists() == with_main
    assert snapshot(main) == before


def test_conflicting_iou_stops_before_writing(tmp_path, thresholds):
    make_run(tmp_path, FLAT, 0.65)
    before = snapshot(tmp_path)
    sys.argv.extend(["--iou-thr", "0.5"])

    with pytest.raises(SystemExit, match="--iou-thr must match 0.65"):
        runpy.run_path(str(ROOT / COMMAND[0]), run_name="__main__")

    assert thresholds == []
    assert snapshot(tmp_path) == before
