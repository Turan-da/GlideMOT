# -*- coding: utf-8 -*-
"""Tests of the three cluster definitions of dispersion.frame_dispersion (synthetic boxes, no dataset needed).

Case 1: two people next to each other (main boxes with IoU ≈ 0.54), each with
    one near-duplicate box. raw / guarded put the neighbour into the cluster
    (d becomes the distance to the neighbour); owned keeps only the own
    near-duplicate.
Case 2: one person with three near-duplicates and no neighbour: all three
    definitions give the same result.
Case 3: the indices returned with return_members refer to the original loose
    pool.

Run: python -m pytest tests/test_dispersion_owned.py -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glidemot.dispersion import frame_dispersion, iou_matrix  # noqa: E402


def _box(x, y, w, h, c):
    return [x, y, x + w, y + h, c]


def test_two_people_neighbour_contamination():
    A = _box(0, 0, 100, 300, 0.9)
    B = _box(30, 0, 100, 300, 0.85)        # IoU with A ≈ 0.54
    main = np.array([A, B], dtype=float)
    assert 0.5 < iou_matrix(main[:1, :4], main[1:, :4])[0, 0] < 0.6
    A2 = _box(3, 2, 100, 300, 0.4)         # near-duplicate of A
    B2 = _box(31, -2, 100, 300, 0.35)      # near-duplicate of B (IoU with A ≈ 0.52,
                                           # so raw also puts it into A's cluster)
    loose = np.array([A, B, A2, B2], dtype=float)

    d_raw, n_raw = frame_dispersion(main, loose, mode="raw")
    d_g, n_g = frame_dispersion(main, loose, mode="guarded")
    d_o, n_o, mem_o = frame_dispersion(main, loose, mode="owned", return_members=True)

    # raw: A's cluster contains B and B2 -> dispersion of the order of the distance between the people
    assert n_raw[0] == 4 and d_raw[0] > 10
    # guarded: all four boxes overlap pairwise with IoU >= 0.5, so the clique constraint does not separate them
    assert n_g[0] == 4 and d_g[0] > 10
    # owned: A keeps {A, A2} and B keeps {B, B2}, so the dispersion is the offset of the near-duplicates
    assert n_o[0] == 2 and n_o[1] == 2
    assert d_o[0] < 3 and d_o[1] < 3
    assert sorted(mem_o[0].tolist()) == [0, 2]
    assert sorted(mem_o[1].tolist()) == [1, 3]


def test_single_person_all_modes_agree():
    A = _box(100, 50, 80, 240, 0.9)
    loose = np.array([A, _box(103, 52, 80, 238, 0.5), _box(98, 49, 82, 241, 0.3),
                      _box(101, 55, 79, 236, 0.2)], dtype=float)
    main = np.array([A], dtype=float)
    outs = [frame_dispersion(main, loose, mode=m) for m in ("raw", "guarded", "owned")]
    for d, n in outs:
        assert n[0] == 4
    assert np.allclose([o[0][0] for o in outs], outs[0][0][0])


def test_member_indices_are_original_loose_indices():
    A = _box(0, 0, 100, 300, 0.9)
    loose = np.array([_box(500, 500, 50, 50, 0.02),     # low score: guarded/owned filter it out first
                      _box(2, 1, 100, 300, 0.01),       # low score, also filtered out
                      A,
                      _box(3, 2, 100, 300, 0.4)], dtype=float)
    main = np.array([A], dtype=float)
    _, n, mem = frame_dispersion(main, loose, mode="owned", return_members=True)
    assert n[0] == 2
    assert sorted(mem[0].tolist()) == [2, 3]            # index in the original loose pool, not the filtered [0, 1]
    _, n_raw, mem_raw = frame_dispersion(main, loose, mode="raw", return_members=True)
    assert n_raw[0] == 3 and sorted(mem_raw[0].tolist()) == [1, 2, 3]


def test_unknown_mode_raises():
    main = np.array([_box(0, 0, 10, 10, 0.9)], dtype=float)
    try:
        frame_dispersion(main, main, mode="bogus")
    except ValueError:
        return
    raise AssertionError("unknown mode must raise")
