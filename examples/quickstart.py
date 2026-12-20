"""Run three synthetic frames with the paper settings. No dataset or detector is needed."""

import numpy as np

from glidemot.config import load_config
from glidemot.integration import update_frame


def main():
    from glidemot.gated_bytetrack import GatedByteTrack

    cfg = load_config()
    tracker = GatedByteTrack(frame_rate=30, **cfg.tracker_kwargs("bytetrack"))
    image = np.zeros((120, 160, 3), dtype=np.uint8)

    for frame in range(1, 4):
        if frame == 3:
            detections = np.empty((0, 6))
            loose = np.empty((0, 5))
        else:
            # Main rows contain xyxy, score and class ID. Both pools cover class 0.
            x = 20 + 3 * (frame - 1)
            detections = np.array([[x, 10, x + 40, 100, 0.95, 0], [55, 15, 95, 105, 0.89, 0]])
            # Looser NMS also kept a nearby candidate for the first detection.
            loose = np.vstack((detections[:, :5], [x + 4, 10, x + 44, 100, 0.52]))

        tracks = update_frame(tracker, detections, loose, image)
        ids = [int(row[4]) for row in tracks] if tracks is not None else []
        print(f"Frame {frame}: track IDs {ids}")


if __name__ == "__main__":
    main()
