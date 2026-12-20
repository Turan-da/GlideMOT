# -*- coding: utf-8 -*-
"""The paper configuration (glidemot.PAPER_*, configs/glidemot_paper.yaml, glidemot.config) agrees with the experiments.

The experiment protocol can be imported without BoxMOT or a dataset.

  python -m pytest tests/test_config.py      or      python tests/test_config.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import glidemot                          # noqa: E402
from glidemot import config as gc        # noqa: E402


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def test_paper_constants_match_experiment_protocol():
    from experiments import _shared as protocol

    assert protocol.WORK_POINT == glidemot.PAPER_GAINS == dict(disp_gain=6.4, ovl_gain=1.0, r_gain=2.2)
    assert protocol.TRACKER_KWARGS == glidemot.PAPER_BYTETRACK_KWARGS == dict(
        min_conf=0.1, track_thresh=0.45, match_thresh=0.8, track_buffer=25)
    assert protocol.CLUSTER_MODE == glidemot.PAPER_CLUSTER_MODE == "owned"
    assert protocol.WORK_POINT is not glidemot.PAPER_GAINS
    assert protocol.TRACKER_KWARGS is not glidemot.PAPER_BYTETRACK_KWARGS


def test_default_config_matches_checkout_yaml():
    assert gc.load_config() == gc.load_config(ROOT / "configs" / "glidemot_paper.yaml")


def test_yaml_matches_paper_constants():
    cfg = gc.load_config(gc.PAPER_CONFIG_PATH)
    assert cfg.enabled is True
    assert cfg.gains() == glidemot.PAPER_GAINS
    assert cfg.tracker_kwargs("bytetrack") == {**glidemot.PAPER_BYTETRACK_KWARGS, **glidemot.PAPER_GAINS}
    assert cfg.tracker_kwargs("botsort") == glidemot.PAPER_GAINS
    assert cfg.cluster_mode == glidemot.PAPER_CLUSTER_MODE
    assert cfg.proxy == glidemot.PAPER_PROXY


def test_default_is_off_and_gives_the_host():
    cfg = gc.GlideConfig()
    assert cfg.enabled is False
    assert cfg.gains() == {}
    assert cfg.tracker_kwargs("bytetrack") == glidemot.PAPER_BYTETRACK_KWARGS
    assert cfg.tracker_kwargs("botsort") == {}
    assert gc.config_from_dict({"enabled": False}).gains() == {}
    # switching it on gives exactly the paper's gains
    assert gc.GlideConfig(enabled=True).gains() == glidemot.PAPER_GAINS


def test_invalid_configs_are_rejected():
    assert _raises(lambda: gc.config_from_dict({"enabeld": True}))
    assert _raises(lambda: gc.config_from_dict({"gains": {"lambda": 6.4}}))
    assert _raises(lambda: gc.config_from_dict({"gains": {"r_gain": -1.0}}))
    assert _raises(lambda: gc.config_from_dict({"gains": {"r_gain": True}}))
    assert _raises(lambda: gc.config_from_dict({"enabled": "yes"}))
    assert _raises(lambda: gc.config_from_dict({"cluster_mode": "own"}))


def test_returned_kwargs_are_copies():
    cfg = gc.load_config(gc.PAPER_CONFIG_PATH)
    kw = cfg.tracker_kwargs("bytetrack")
    kw["track_thresh"] = 0.9
    kw["r_gain"] = 0.0
    assert cfg.tracker_kwargs("bytetrack") == {**glidemot.PAPER_BYTETRACK_KWARGS, **glidemot.PAPER_GAINS}


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
