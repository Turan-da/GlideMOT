# -*- coding: utf-8 -*-
"""Where GlideMOT looks for datasets, cached detections, weights and outputs.

Every location has a default relative to the repository root, and every default
can be overridden with an environment variable:

    GLIDEMOT_DATA_ROOT    parent folder of MOT17/, MOT20/, DanceTrack/   (default: <repo>/datasets)
    GLIDEMOT_DET_ROOT     cached detection pools, one folder per tag    (default: <repo>/detections)
    GLIDEMOT_GT_ROOT      half-val ground truth (gt_halfval*/ folders)   (default: <repo>/data)
    GLIDEMOT_RUNS_ROOT    tracker outputs and summaries                 (default: <repo>/runs)
    GLIDEMOT_WEIGHTS_ROOT YOLOX-X detector weights                      (default: <repo>/weights)

Third-party code is imported normally (``pip install`` it, see the README).
For a local source checkout instead of an installed package, point these at it;
the folder is put on ``sys.path`` before the import:

    BOXMOT_SRC      folder that contains the ``boxmot`` package
    BYTETRACK_SRC   ByteTrack checkout (provides ``yolox`` and its exps/ configs)
    TRACKEVAL_SRC   folder that contains the ``trackeval`` package
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _dir(env: str, default: Path) -> Path:
    value = os.environ.get(env)
    return Path(value).expanduser() if value else default


DATA_ROOT = _dir("GLIDEMOT_DATA_ROOT", REPO_ROOT / "datasets")
DET_ROOT = _dir("GLIDEMOT_DET_ROOT", REPO_ROOT / "detections")
GT_ROOT = _dir("GLIDEMOT_GT_ROOT", REPO_ROOT / "data")
RUNS_ROOT = _dir("GLIDEMOT_RUNS_ROOT", REPO_ROOT / "runs")
WEIGHTS_ROOT = _dir("GLIDEMOT_WEIGHTS_ROOT", REPO_ROOT / "weights")


def add_source_to_path(env: str) -> None:
    """Put the folder named by ``env`` on sys.path, if the variable is set."""
    value = os.environ.get(env)
    if value and value not in sys.path:
        sys.path.insert(0, value)
