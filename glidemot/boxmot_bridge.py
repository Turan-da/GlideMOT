# -*- coding: utf-8 -*-
r"""Access to the BoxMOT trackers, with the import order handled in one place.

1) torch must be imported before boxmot. `boxmot/__init__.py` loads the whole
   ReID chain, and `reid/core/auto_backend.py` imports torch from there; in
   that order the torch C extension is registered twice and fails with

       RuntimeError: Only a single TORCH_LIBRARY can be used to register
       the namespace prims ...

   Importing torch first avoids it.

2) The ReID branch of boxmot builds the CLIP tokenizer at import time
   (`_Tokenizer()` in `reid/backbones/clip/make_model.py:8`), which needs
   `regex` (for the `\p{L}` syntax) and `ftfy`, both dependencies of BoxMOT 16.0.8.

3) boxmot is imported as an installed package (pip install boxmot==16.0.8).
   For a source checkout instead, set BOXMOT_SRC (see `glidemot.paths`).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

from .paths import add_source_to_path

# trackers available in boxmot (name -> module, class)
TRACKERS = {
    "bytetrack": ("boxmot.trackers.bytetrack.bytetrack", "ByteTrack"),
    "ocsort": ("boxmot.trackers.ocsort.ocsort", "OcSort"),
    "botsort": ("boxmot.trackers.botsort.botsort", "BotSort"),
    "strongsort": ("boxmot.trackers.strongsort.strongsort", "StrongSort"),
    "deepocsort": ("boxmot.trackers.deepocsort.deepocsort", "DeepOcSort"),
    "hybridsort": ("boxmot.trackers.hybridsort.hybridsort", "HybridSort"),
    "boosttrack": ("boxmot.trackers.boosttrack.boosttrack", "BoostTrack"),
}

# trackers that need appearance features (ReID weights); the experiments use motion only
NEEDS_REID = {"botsort", "strongsort", "deepocsort", "boosttrack"}


def ensure_boxmot_importable() -> None:
    """Prepare the import of boxmot in the right order."""
    import torch  # noqa: F401  (must come first, see item 1 of the module docstring)
    add_source_to_path("BOXMOT_SRC")


def get_tracker_class(name: str):
    """Return the tracker class with this name."""
    key = name.lower()
    if key not in TRACKERS:
        raise KeyError(f"unknown tracker '{name}'; available: {sorted(TRACKERS)}")
    ensure_boxmot_importable()
    mod_name, cls_name = TRACKERS[key]
    return getattr(importlib.import_module(mod_name), cls_name)


def reset_track_ids() -> None:
    """Reset the track ID counter; call it before every sequence.

    `BaseTrack._count` is a class variable, `next_id()` only counts up, and
    `ByteTrack.__init__` never calls `BaseTrack.clear_count()` (basetrack.py:58).
    Without a reset, IDs keep counting across sequences: the same sequence gets
    IDs from 1 when run first and from 369 when run fourth, so the result files
    depend on the order of the sequences.

    HOTA/IDF1/MOTA only use ID consistency within a sequence, so the metrics do
    not change; but byte-for-byte comparisons would fail. Resetting before every
    sequence avoids both effects.
    """
    ensure_boxmot_importable()
    from boxmot.trackers.bytetrack.basetrack import BaseTrack
    BaseTrack.clear_count()
