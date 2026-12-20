"""Check the per-frame wiring without importing BoxMOT."""

import numpy as np
import pytest

from glidemot.integration import update_frame


class RecordingTracker:
    def __init__(self):
        self.calls = []
        self.output = object()

    def set_dispersion(self, values):
        self.calls.append(("dispersion", values))

    def set_overlap(self, values):
        self.calls.append(("overlap", values))

    def update(self, detections, image):
        self.calls.append(("update", detections, image))
        return self.output


IMAGE = np.zeros((100, 100, 3), dtype=np.uint8)
MAIN = np.array([[10, 10, 50, 90, 0.8, 2], [18, 10, 68, 90, 0.9, 2]])
LOOSE = np.array([[10, 10, 50, 90, 0.8], [12, 10, 52, 90, 0.6]])


def test_owned_candidates_and_asymmetric_ioi_follow_main_rows():
    tracker = RecordingTracker()
    assert update_frame(tracker, MAIN, LOOSE, IMAGE) is tracker.output
    assert [call[0] for call in tracker.calls] == ["dispersion", "overlap", "update"]
    # Both candidates overlap both boxes, but the first box owns them.
    np.testing.assert_allclose(tracker.calls[0][1], [np.sqrt(0.5), 0])
    np.testing.assert_allclose(tracker.calls[1][1], [32 / 40, 32 / 50])
    np.testing.assert_array_equal(tracker.calls[2][1], MAIN)
    assert tracker.calls[2][2] is IMAGE


def test_same_count_new_candidates_then_empty_pools():
    tracker = RecordingTracker()
    update_frame(tracker, MAIN, LOOSE, IMAGE)
    other = np.array([[18, 10, 68, 90, 0.9, 2], [22, 10, 72, 90, 0.6, 2]])
    update_frame(tracker, MAIN, other, IMAGE)
    np.testing.assert_allclose(tracker.calls[-3][1], [0, np.sqrt(2)])

    separated = MAIN.copy()
    separated[1, [0, 2]] = [55, 95]
    update_frame(tracker, separated, np.empty((0, 5)), IMAGE)
    np.testing.assert_array_equal(tracker.calls[-3][1], [0, 0])
    np.testing.assert_array_equal(tracker.calls[-2][1], [0, 0])

    update_frame(tracker, np.empty((0, 6)), np.empty((0, 6)), IMAGE)
    assert [call[0] for call in tracker.calls] == ["dispersion", "overlap", "update"] * 4
    assert tracker.calls[-3][1].shape == tracker.calls[-2][1].shape == (0,)
    assert tracker.calls[-1][1].shape == (0, 6)


@pytest.mark.parametrize("main, loose, message", [
    (None, LOOSE, "main"),
    (MAIN, None, "loose"),
    (np.empty((0, 6)), None, "loose"),
    (MAIN[:, :5], LOOSE, "Nx6"),
    (MAIN, np.array([]), "Mx5"),
    (MAIN, np.empty((0, 7)), "Mx6"),
    (MAIN, np.array([[10, 10, 50, 90, 0.8, 1]]), "class"),
    (np.vstack((MAIN, [10, 10, 50, 90, 0.8, 1])), LOOSE, "class"),
])
def test_invalid_pools_never_advance_tracker(main, loose, message):
    tracker = RecordingTracker()
    update_frame(tracker, MAIN, LOOSE, IMAGE)
    tracker.calls.clear()
    with pytest.raises(ValueError, match=message):
        update_frame(tracker, main, loose, IMAGE)
    assert not tracker.calls
