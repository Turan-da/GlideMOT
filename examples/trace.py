"""Print the trajectories used by the synthetic README example as CSV.

Two objects cross in adjacent lanes. The scene is defined in pixels, with
known centres and deterministic localization noise. These hand-built input
pools illustrate the API; they are not the output of a real detector.
"""
import csv
import math
import sys

import numpy as np

from glidemot.boxmot_bridge import reset_track_ids
from glidemot.config import load_config
from glidemot.gated_bytetrack import GatedByteTrack
from glidemot.integration import update_frame
from glidemot.output_smoothers import EMASmoother


def scene(t):
    """Return true centres, main detections and a wider pool of candidates."""
    centres = [(86 + 8 * t, 48), (694 - 8 * t, 95)]
    detections, candidates = [], []
    for j, (x, y) in enumerate(centres):
        phase = t + 6 * j
        noise = 6 * math.sin(2.36 * phase) + 3 * math.cos(1.41 * phase)
        score = 0.84 + 0.12 * math.cos(0.7 * phase)
        box = [x + noise - 38, y - 28, x + noise + 38, y + 28]
        detections.append([*box, score, 0])
        candidates.append([*box, score])
        for offset in (-7, 7):
            candidates.append([box[0] + offset, box[1], box[2] + offset, box[3], score - 0.2])
    return centres, np.array(detections), np.array(candidates)


def track(enabled):
    """Run one full sequence at a time; the host uses shared track IDs."""
    reset_track_ids()
    cfg = load_config()
    kwargs = cfg.tracker_kwargs('bytetrack') if enabled else dict(cfg.host_kwargs['bytetrack'])
    tracker = GatedByteTrack(frame_rate=30, **kwargs)
    image = np.zeros((144, 780, 3), dtype=np.uint8)
    tracks = []
    for t in range(77):
        _, main, loose = scene(t)
        out = update_frame(tracker, main, loose, image) if enabled else tracker.update(main, image)
        # det_ind links the output to a row of this frame's detection array.
        rows = {int(row[7]): (int(row[4]), row[:4].copy()) for row in out}
        if set(rows) != {0, 1}:
            raise RuntimeError(f'Expected two matches at frame {t + 1}')
        tracks.append(rows)
    return tracks


def main():
    """Export one row per frame and object. Coordinates are not rounded."""
    host, glide = track(False), track(True)
    ema = EMASmoother(alpha=0.767)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    columns = ['frame', 'object', 'true_x', 'true_y', 'host_id', 'glide_id']
    writer.writerow(columns + [f'{k}_{axis}' for k in ('base', 'ema', 'glide') for axis in ('x1', 'y1', 'x2', 'y2')])
    for t, (base, ours) in enumerate(zip(host, glide)):
        centres, _, _ = scene(t)
        for j, (x, y) in enumerate(centres):
            tid, box = base[j]
            gid, result = ours[j]
            smoothed = ema.smooth(t + 1, tid, box)
            writer.writerow([t + 1, 'AB'[j], x, y, tid, gid, *box, *smoothed, *result])


if __name__ == '__main__':
    main()
