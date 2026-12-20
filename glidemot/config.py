# -*- coding: utf-8 -*-
"""The paper's GlideMOT settings behind one switch, optionally read from a YAML file.

The `Gated*Track` classes default to all gains 0, which is the host tracker bit
for bit, and that does not change. This module is a switch on top of them:
`GlideConfig` holds the paper's settings and passes the gains on only when
`enabled` is true.

    from glidemot.config import load_config
    from glidemot.gated_bytetrack import GatedByteTrack
    from glidemot.integration import update_frame

    cfg = load_config()  # glidemot_paper.yaml, enabled by default in this file
    tracker = GatedByteTrack(frame_rate=30, **cfg.tracker_kwargs("bytetrack"))
    for main, loose, image in frames:
        tracks = update_frame(tracker, main, loose, image)

The gains alone do not supply the per-frame signals. `update_frame` uses the
paper's fixed `owned` clusters and `ioi` overlap. For other `cfg.cluster_mode`
or `cfg.proxy` values, compute and set both signals yourself before each update.
See `examples/quickstart.py` for a complete example with synthetic detections.

With `enabled: false`, and for a plain `GlideConfig()`, `gains()` is empty and
`tracker_kwargs()` holds only the host parameters: the host tracker as it was run
in the paper.

The experiment scripts in docs/REPRODUCING.md use their own fixed settings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Union

from . import (PAPER_BYTETRACK_KWARGS, PAPER_CLUSTER_MODE, PAPER_GAINS,
               PAPER_PROXY)
from .paths import REPO_ROOT

# Wheels contain the YAML inside glidemot. Editable installs use the checkout's configs/.
_CONFIG_FILE = Path("configs") / "glidemot_paper.yaml"
PAPER_CONFIG_PATH = Path(__file__).resolve().parent / _CONFIG_FILE
if not PAPER_CONFIG_PATH.is_file() and (REPO_ROOT / "setup.py").is_file():
    PAPER_CONFIG_PATH = REPO_ROOT / _CONFIG_FILE

CLUSTER_MODES = ("owned", "raw", "guarded")      # see glidemot.dispersion; the paper uses 'owned'
_GAIN_KEYS = tuple(PAPER_GAINS)                    # disp_gain (λ), ovl_gain (μ), r_gain (k)
_TOP_KEYS = ("enabled", "gains", "cluster_mode", "proxy", "host_kwargs")


def _paper_host_kwargs() -> dict:
    return {"bytetrack": dict(PAPER_BYTETRACK_KWARGS)}


@dataclass(frozen=True)
class GlideConfig:
    """GlideMOT settings. Off by default; the values default to the paper's."""

    enabled: bool = False
    disp_gain: float = PAPER_GAINS["disp_gain"]     # λ, signal ① (candidate-cluster dispersion)
    ovl_gain: float = PAPER_GAINS["ovl_gain"]       # μ, signal ③ (overlap with neighbouring detections)
    r_gain: float = PAPER_GAINS["r_gain"]           # k, signal ② (IoU-gated confidence)
    cluster_mode: str = PAPER_CLUSTER_MODE
    proxy: str = PAPER_PROXY
    host_kwargs: Mapping[str, Mapping[str, object]] = field(default_factory=_paper_host_kwargs)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be true or false, got {self.enabled!r}")
        for key in _GAIN_KEYS:
            v = getattr(self, key)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                # every factor of the R rule is >= 1, so a gain is never negative
                raise ValueError(f"{key} must be a finite number >= 0, got {v!r}")
        if self.cluster_mode not in CLUSTER_MODES:
            raise ValueError(f"cluster_mode must be one of {CLUSTER_MODES}, got {self.cluster_mode!r}")
        if not isinstance(self.proxy, str) or not self.proxy:
            raise ValueError(f"proxy must be a non-empty string, got {self.proxy!r}")
        if not isinstance(self.host_kwargs, Mapping) or not all(
                isinstance(h, str) and isinstance(kw, Mapping) for h, kw in self.host_kwargs.items()):
            raise ValueError("host_kwargs must map a host name to a mapping of parameters")

    def gains(self) -> dict:
        """The gains as tracker keyword arguments, or {} (the host tracker) when disabled."""
        if not self.enabled:
            return {}
        return {key: float(getattr(self, key)) for key in _GAIN_KEYS}

    def tracker_kwargs(self, host: str = "bytetrack") -> dict:
        """Keyword arguments for the `Gated*Track` class of `host`: host parameters plus `gains()`.

        A host without an entry in `host_kwargs` gets only the gains, so it keeps
        its own default parameters.
        """
        kwargs = dict(self.host_kwargs.get(host, {}))
        kwargs.update(self.gains())
        return kwargs


def config_from_dict(data: Mapping) -> GlideConfig:
    """Build a GlideConfig from the structure of `configs/glidemot_paper.yaml`; missing entries keep their defaults."""
    if not isinstance(data, Mapping):
        raise ValueError(f"config must be a mapping, got {type(data).__name__}")
    unknown = set(data) - set(_TOP_KEYS)
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}; allowed: {list(_TOP_KEYS)}")
    kwargs = {k: data[k] for k in ("enabled", "cluster_mode", "proxy") if k in data}
    gains = data.get("gains") or {}
    if not isinstance(gains, Mapping):
        raise ValueError("gains must be a mapping")
    unknown = set(gains) - set(_GAIN_KEYS)
    if unknown:
        raise ValueError(f"unknown gains {sorted(unknown)}; allowed: {list(_GAIN_KEYS)}")
    kwargs.update(gains)
    if "host_kwargs" in data:
        hk = data["host_kwargs"] or {}
        if not isinstance(hk, Mapping):
            raise ValueError("host_kwargs must be a mapping")
        kwargs["host_kwargs"] = {h: dict(kw) if isinstance(kw, Mapping) else kw for h, kw in hk.items()}
    return GlideConfig(**kwargs)


def load_config(path: Union[str, Path] = PAPER_CONFIG_PATH) -> GlideConfig:
    """Read a GlideMOT YAML config (default: the paper's, `configs/glidemot_paper.yaml`). Needs PyYAML."""
    import yaml  # only needed for YAML files

    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return config_from_dict(data or {})
