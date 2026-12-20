"""Feed both detection pools to GlideMOT for a single frame."""

import numpy as np

from .baseline_proxies import frame_proxy
from .dispersion import frame_dispersion


def update_frame(tracker, main: np.ndarray, loose: np.ndarray, image: np.ndarray):
    """Run one paper-mode update and return the tracker output unchanged.

    Build GatedByteTrack once with load_config().tracker_kwargs("bytetrack").
    For each image, pass main detections as [x1, y1, x2, y2, score, class_id]
    and loose candidates in the same format or without the last column.
    Filter both pools to the same class before calling this function.
    Use np.empty((0, 6)) for no detections and np.empty((0, 5)) for no candidates.
    """
    if loose is None:
        raise ValueError("Full GlideMOT requires loose candidates every frame. Use np.empty((0, 5)) for an empty pool.")
    main = np.asarray(main, dtype=np.float64)
    loose = np.asarray(loose, dtype=np.float64)
    if main.ndim != 2 or main.shape[1] != 6:
        raise ValueError("main must be an Nx6 array. Use np.empty((0, 6)) for an empty frame.")
    if loose.ndim != 2 or loose.shape[1] not in (5, 6):
        raise ValueError("loose must be an Mx5 or Mx6 array.")

    classes = main[:, 5]
    if loose.shape[1] == 6:
        classes = np.concatenate((classes, loose[:, 5]))
    if classes.size and np.any(classes != classes[0]):
        raise ValueError("main and loose must contain detections of the same single class.")

    # Both signals follow the main rows, including when either pool is empty.
    dispersion, _ = frame_dispersion(main[:, :5], loose[:, :5], mode="owned")
    overlap = frame_proxy(main, kind="ioi")
    tracker.set_dispersion(dispersion)
    tracker.set_overlap(overlap)
    return tracker.update(main, image)
