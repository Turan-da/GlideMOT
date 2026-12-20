# -*- coding: utf-8 -*-
"""Unit tests of glidemot.crowding, the crowding signals used for offline validation and ablation.

Covers pairwise IoU / IoI, prediction overlap and occupancy, the deformation risks,
the selective crowding signals, the reference formulae, the thresholded risks and
the log-scale EMA, and the rejection of invalid inputs (bad tau, non-finite coordinates).
"""
import numpy as np
import pytest

from glidemot.crowding import (
    amn_reference_scale,
    area_deformation,
    deformation_risk,
    ema_log_scale,
    map_prediction_occupancy,
    map_prediction_overlap,
    maptrack_prediction_occupancy,
    maptrack_deformation_factor,
    max_prediction_overlap,
    pairwise_ioi,
    pairwise_iou,
    selective_crowding_risk,
    selective_occupancy_signal,
    shape_deformation_risk,
    sum_prediction_occupancy,
    thresholded_fraction_risk,
    thresholded_overlap_risk,
    union_occupancy,
)


def test_pairwise_metrics_and_empty_inputs():
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=float)
    np.testing.assert_allclose(pairwise_iou(boxes, boxes), [[1, 1 / 3], [1 / 3, 1]])
    np.testing.assert_allclose(pairwise_ioi(boxes, boxes), [[1, 0.5], [0.5, 1]])
    assert pairwise_iou(np.zeros((0, 4)), boxes).shape == (0, 2)
    np.testing.assert_array_equal(max_prediction_overlap(np.zeros((1, 4))), [0])


def test_amn_prediction_overlap_mapping_is_not_detection_overlap():
    predictions = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=float)
    detections = np.array([[0, 0, 10, 10], [100, 100, 110, 110]], dtype=float)
    values, indices = map_prediction_overlap(predictions, detections)
    np.testing.assert_allclose(values, [1 / 3, 0])
    np.testing.assert_array_equal(indices, [0, -1])


def test_union_occupancy_counts_overlapping_neighbors_once():
    target = [0, 0, 10, 10]
    # Two neighbors each cover a half, with a quarter overlap.
    boxes = np.array([target, [0, 0, 6, 10], [4, 0, 10, 10]], dtype=float)
    # The target fully covers each neighbor.  The function is defined as
    # "area covered by all other boxes / own area", so every row is full.
    np.testing.assert_allclose(union_occupancy(boxes), [1.0, 1.0, 1.0])


def test_mapped_selective_signal_needs_shape_change():
    predictions = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=float)
    same_shape = np.array([[0, 0, 10, 10]], dtype=float)
    deformed = np.array([[0, 0, 8, 10]], dtype=float)
    np.testing.assert_allclose(selective_occupancy_signal(predictions, same_shape), [0])
    assert selective_occupancy_signal(predictions, deformed)[0] > 0
    np.testing.assert_allclose(area_deformation(predictions, same_shape), [0])


def test_invalid_and_bad_tau_are_rejected():
    with pytest.raises(ValueError):
        pairwise_iou(np.ones((2, 3)), np.ones((1, 4)))
    with pytest.raises(ValueError):
        selective_occupancy_signal(np.ones((1, 4)), np.ones((1, 4)), deformation_tau=0)


def test_prediction_occupancy_is_multiplicity_aware_and_respects_valid_mask():
    boxes = np.array([
        [0, 0, 10, 10],
        [5, 0, 15, 10],
        [100, 100, 110, 110],
    ], dtype=float)
    np.testing.assert_allclose(sum_prediction_occupancy(boxes), [0.5, 0.5, 0.0])
    np.testing.assert_allclose(
        sum_prediction_occupancy(boxes, [True, False, True]), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        maptrack_prediction_occupancy(np.array([[0, 0, 10, 10]], dtype=float)),
        [1.0])
    np.testing.assert_allclose(
        maptrack_prediction_occupancy(boxes), [1.5, 1.5, 1.0])


def test_deformation_risk_is_bounded_and_directional():
    pred = np.array([0, 0, 10, 10], dtype=float)
    same = np.array([0, 0, 10, 10], dtype=float)
    smaller = np.array([0, 0, 8, 10], dtype=float)
    # 1/0.8 = 1.25 gives the reciprocal area ratio, so the log measure is
    # symmetric for enlargement and shrinkage.
    larger = np.array([0, 0, 12.5, 10], dtype=float)
    assert deformation_risk(pred, same) == 0.0
    assert deformation_risk(pred, smaller) > 0.0
    np.testing.assert_allclose(
        deformation_risk(pred, smaller), deformation_risk(pred, larger))
    assert deformation_risk(pred, larger, mode="shrink") == 0.0
    with pytest.raises(ValueError):
        deformation_risk(pred, same, tau=0)


def test_shape_deformation_catches_area_cancellation():
    pred = np.array([0, 0, 10, 10], dtype=float)
    # Width doubles while height halves: equal area, changed shape.
    changed = np.array([0, 0, 20, 5], dtype=float)
    np.testing.assert_allclose(area_deformation(
        pred.reshape(1, 4), changed.reshape(1, 4)), [0.0])
    assert shape_deformation_risk(pred, changed) > 0.0
    assert shape_deformation_risk(pred, changed, mode="shrink") > 0.0
    assert shape_deformation_risk(pred, pred) == 0.0
    with pytest.raises(ValueError):
        shape_deformation_risk(pred, changed, mode="bad")


def test_reference_formulae_have_stable_boundaries():
    np.testing.assert_allclose(amn_reference_scale(0.2, 0.5), 1.6)
    assert amn_reference_scale(1.0, 0.0) == 0.0
    assert amn_reference_scale(0.0, 0.999, cap=100.0) == 100.0
    assert np.isfinite(amn_reference_scale(0.0, 1.0))
    with pytest.raises(ValueError):
        amn_reference_scale(np.nan, 0.2)

    ratios = (0.0, 0.6, 0.7, 0.8, 1.2, 1.3, 1.4, 1.5)
    expected = (15.0, 9.0, 6.0, 1.0, 1.0, 6.0, 9.0, 15.0)
    np.testing.assert_allclose(
        [maptrack_deformation_factor(x) for x in ratios], expected)
    np.testing.assert_allclose(
        maptrack_deformation_factor(0.7, coefficients=(9, 6, 3)), 3.0)
    with pytest.raises(ValueError):
        maptrack_deformation_factor(-1.0)


def test_selective_crowding_requires_both_signals():
    assert selective_crowding_risk(0.1, 1.0, crowd_threshold=0.2) == 0.0
    assert selective_crowding_risk(0.8, 0.0, crowd_threshold=0.2) == 0.0
    np.testing.assert_allclose(
        selective_crowding_risk(
            0.8, 1.0, crowd_threshold=0.2, crowd_cap=1.0), 0.75)


def test_thresholded_risk_and_log_ema_are_monotone_and_finite():
    vals = [thresholded_overlap_risk(x, threshold=0.2, cap=0.8)
            for x in (0.0, 0.2, 0.4, 0.8, 1.0)]
    assert vals == sorted(vals)
    assert vals[0] == vals[1] == 0.0
    assert vals[3] == vals[4] == 1.0
    first = ema_log_scale(None, 4.0, 0.5)
    second = ema_log_scale(first, 1.0, 0.5)
    assert 0.0 < np.exp(second) < 4.0
    with pytest.raises(ValueError):
        thresholded_overlap_risk(0.2, threshold=0.8, cap=0.8)
    assert thresholded_fraction_risk(1.5, threshold=0.25, cap=1.25) == 1.0
    assert thresholded_fraction_risk(0.25, threshold=0.25, cap=1.25) == 0.0


def test_nonfinite_coordinates_are_rejected():
    with pytest.raises(ValueError):
        pairwise_iou(np.array([[0, 0, np.nan, 1.]]), np.ones((1, 4)))
