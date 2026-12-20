# -*- coding: utf-8 -*-
"""Selection rule of experiments/control_snsa_matched.py (Section S-II-B); needs neither boxmot nor any dataset.

The RJ values below are those of the paper's run (ByteTrack, MOT17 half-val):
the rule must select α = 3 with a relative difference of 0.0167%.

  python -m pytest tests/test_snsa_selection.py      or      python tests/test_snsa_selection.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("control_snsa_matched", ROOT / "experiments" / "control_snsa_matched.py")
csm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(csm)

TARGET = 2.508716410330655          # RJ of GlideMOT (tri1 of main_bytetrack_mot17_owned)
PAPER_RJ = {1.0: 2.661209071307973, 1.5: 2.5684772255512103, 2.0: 2.5179070221828406,
            3.0: 2.508297468795863, 4.0: 2.473064430861258}


def test_grid_is_the_one_of_section_s2b():
    assert csm.ALPHAS == (1.0, 1.5, 2.0, 3.0, 4.0)
    assert set(PAPER_RJ) == set(csm.ALPHAS)


def test_paper_run_selects_alpha_3():
    s = csm.select_matched(PAPER_RJ, TARGET, 0.0005)
    assert s["alpha"] == 3.0 and s["variant"] == "snsa_a3" and s["matched"]
    assert abs(s["relative_difference"] - 0.0001669943773106437) < 1e-15


def test_tie_selects_the_smaller_alpha():
    s = csm.select_matched({2.0: 2.5, 1.0: 1.5}, 2.0, 0.5)
    assert s["alpha"] == 1.0


def test_no_match_is_reported():
    s = csm.select_matched({1.0: 3.0, 2.0: 2.9}, 2.5, 0.0005)
    assert s["alpha"] == 2.0 and not s["matched"]


def test_empty_grid_raises():
    try:
        csm.select_matched({}, 2.5, 0.0005)
    except ValueError:
        return
    raise AssertionError("an empty grid must raise ValueError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
