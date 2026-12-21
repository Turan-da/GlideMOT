"""Recompute the two README walks from the ByteTrack MOT20 ZIP and MOT20-05 labels."""
import argparse
import csv
import sys
from zipfile import ZipFile

import numpy as np

from glidemot import stability_mot as metrics


# Inclusive source frames, pedestrian annotation, base track, tri1 track.
CLIPS = {'crossing': (2739, 2939, 631, 646, 898), 'crowd': (1659, 1959, 950, 192, 192)}
FPS = 25


def read_boxes(stream, frames, labels=False):
    boxes = {f: {} for f in frames}
    for line in stream:
        if not line.strip():
            continue
        fields = line.split(b',')
        f = int(fields[0])
        if f not in boxes or (labels and (int(fields[6]) == 0 or int(fields[7]) != 1)):
            continue
        identity = int(fields[1])
        if identity in boxes[f]:
            raise ValueError(f'Duplicate ID {identity} at frame {f}')
        x, y, w, h = map(float, fields[2:6])
        boxes[f][identity] = np.array([x, y, x+w, y+h])
    return boxes


def motion(boxes, identity, frames):
    xyxy = np.stack([boxes[f][identity] for f in frames])
    return np.diff((xyxy[:, :2] + xyxy[:, 2:]) / 2, axis=0)


def trace(gt, runs, matches, spec):
    start, end, person, base, glide = spec
    frames = range(start, end+1)
    target = motion(gt, person, frames)
    values = []
    for tag, track in [('base', base), ('tri1', glide)]:
        for f in frames:
            if matches[tag][f].get(track) != person:
                raise ValueError(f'{tag}: unexpected identity at frame {f}; check the archive and original frame numbers')
        values.append(np.linalg.norm(motion(runs[tag], track, frames)-target, axis=1))
    return np.column_stack(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracks_zip')
    parser.add_argument('gt_file')
    args = parser.parse_args()
    if not metrics._HAS_SCIPY:
        raise ImportError('Install scipy for Hungarian matching.')
    frames = {f for start, end, *_ in CLIPS.values() for f in range(start, end+1)}
    with open(args.gt_file, 'rb') as fp:
        gt = read_boxes(fp, frames, labels=True)
    runs, matches = {}, {}
    with ZipFile(args.tracks_zip) as archive:
        for tag in ('base', 'tri1'):
            with archive.open(f'{tag}/MOT20-05.txt') as fp:
                runs[tag] = read_boxes(fp, frames)
            matches[tag] = metrics.match_all_frames(runs[tag], gt, iou_thr=0.5)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['clip', 'end_frame', 'base_px', 'glide_px', 'base_1s_px', 'glide_1s_px'])
    for name, spec in CLIPS.items():
        err = trace(gt, runs, matches, spec)
        windows = np.lib.stride_tricks.sliding_window_view(err, FPS, axis=0).mean(axis=-1)
        for k, pair in enumerate(err, start=1):
            tail = windows[k-FPS] if k >= FPS else ('', '')
            writer.writerow([name, spec[0]+k, *pair, *tail])
        a, b = err.mean(axis=0)
        wins = int((windows[:, 0] > windows[:, 1]).sum())
        print(f'{name}: mean RJ {a:.3f} -> {b:.3f} px, reduction {1-b/a:.2%}, '
              f'lower in {wins}/{len(windows)} windows', file=sys.stderr)


if __name__ == '__main__':
    main()
