"""Print the README's MOT17 residuals from the released tracks and MOT17 labels.

Install the checkout first. Pass the ByteTrack MOT17 tracks.zip and the full
MOT17-04-FRCNN gt/gt.txt, not a renumbered half-validation annotation file.
"""
import argparse
import csv
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from glidemot import stability_mot as metrics


SEQUENCE = 'MOT17-04-FRCNN'
FRAMES = range(756, 837)
TRACK, PEDESTRIAN = 26, 3


def read_boxes(stream, *, labels=False):
    boxes = {frame: {} for frame in FRAMES}
    for row in np.loadtxt(stream, delimiter=',', ndmin=2):
        frame, identity = int(row[0]), int(row[1])
        if frame not in boxes or (labels and (row[6] <= 0 or row[7] != 1)):
            continue
        if identity in boxes[frame]:
            raise ValueError(f'Duplicate ID {identity} at frame {frame}')
        x, y, w, h = row[2:6]
        boxes[frame][identity] = np.array([x, y, x + w, y + h])
    return boxes


def displacements(boxes, identity):
    xyxy = np.stack([boxes[f][identity] for f in FRAMES])
    return np.diff((xyxy[:, :2] + xyxy[:, 2:]) / 2, axis=0)


def load_example(tracks_zip, gt_file):
    if not metrics._HAS_SCIPY:
        raise ImportError('Install scipy for Hungarian matching.')
    gt = read_boxes(gt_file, labels=True)
    outputs = []
    with ZipFile(tracks_zip) as archive:
        for variant in ('base', 'tri1'):
            with archive.open(f'{variant}/{SEQUENCE}.txt') as stream:
                tracks = read_boxes(stream)
            # Match every pedestrian before selecting the illustrated pair.
            matches = metrics.match_all_frames(tracks, gt, iou_thr=0.5)
            for frame in FRAMES:
                if matches[frame].get(TRACK) != PEDESTRIAN:
                    raise ValueError(f'{variant}: unexpected match at frame {frame}')
            delta = displacements(tracks, TRACK) - displacements(gt, PEDESTRIAN)
            outputs.append((tracks, np.linalg.norm(delta, axis=1)))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracks_zip', type=Path)
    parser.add_argument('gt_file', type=Path)
    args = parser.parse_args()
    (_, base), (_, glide) = load_example(args.tracks_zip, args.gt_file)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('end_frame', 'bytetrack_px', 'bytetrack_glidemot_px'))
    writer.writerows(zip(FRAMES[1:], base, glide, strict=True))
    print(f'Mean RJ (px): {base.mean():.3f} -> {glide.mean():.3f}', file=sys.stderr)


if __name__ == '__main__':
    main()
