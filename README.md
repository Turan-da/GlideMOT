# GlideMOT

**Steadier bounding boxes for ByteTrack, BoT-SORT and OC-SORT.** GlideMOT adjusts how much the Kalman filter trusts each detection. It needs one detector pass and no tracker training.

Jinpeng Zhang · Nanlin Kuang · Quan Liang · *IEEE Sensors Journal*, Early Access, 2026

[Paper](https://doi.org/10.1109/JSEN.2026.3761929) · [Results](#results) · [Method](#how-it-works) · [Quick start](#quick-start) · [Reproduction](#reproduction) · [Zenodo](https://doi.org/10.5281/zenodo.24920316) · [Citation](#citation)

![A pedestrian moves from the lower right to the upper left. The orange ByteTrack and green GlideMOT boxes follow the same person. The chart compares their one-second motion errors.](docs/mot20_crossing.webp)

**Crossing the crowd (8 s).** Both boxes follow the same pedestrian toward the upper left. Mean residual jitter fell **21.7%**, from 1.713 px with ByteTrack (orange) to 1.341 px with GlideMOT (green).

![The person in a brown coat changes direction in a crowd. The green curve stays below the orange curve throughout the 12-second clip, starting after the first full second.](docs/mot20_crowd.webp)

**Changing direction (12 s).** The pedestrian in the brown coat veers left, then right. Mean jitter fell **13.4%**, from 1.777 to 1.538 px, and was lower in every one-second window.

These two **MOT20-05** examples were selected for sustained improvement and play at 25 fps. The dots on the circular plots show frame-to-frame motion error. In both clips, the green curve stays below the orange curve for every complete one-second window.

[Recompute both clips](docs/MOT20_EXAMPLES.md#recompute-the-plots) · [MOT17 occlusion](docs/MOT17_ATTRIBUTION.md) · [Synthetic example](docs/SYNTHETIC.md) · [Footage and license](docs/MOT20_EXAMPLES.md#credits)

## Results

Across six tracker and dataset combinations, mean residual jitter (RJ) fell by **6.69% to 10.02%**. We evaluated the second half of all four MOT20 and seven MOT17 training sequences. Each comparison uses the same YOLOX-X detections and tracker settings.

| Dataset | Tracker | RJ (px) before → after | Drop | ΔHOTA |
| --- | --- | ---: | ---: | ---: |
| MOT20 | ByteTrack | 1.234 → **1.110** | 10.00% | −0.34 |
| MOT20 | BoT-SORT | 1.274 → **1.159** | 8.99% | +0.42 |
| MOT20 | OC-SORT | 1.197 → **1.077** | 10.02% | −0.06 |
| MOT17 | ByteTrack | 2.714 → **2.509** | 7.55% | −0.21 |
| MOT17 | BoT-SORT | 2.821 → **2.628** | 6.85% | −0.19 |
| MOT17 | OC-SORT | 2.631 → **2.455** | 6.69% | +0.30 |

RJ measures how much the box center's displacement differs from the annotated displacement between consecutive frames with the same identity match. Percentages use unrounded values. **Steadier boxes do not always improve tracking accuracy:** HOTA fell in four of the six comparisons. [Full scores and tracker settings](docs/REPRODUCING.md#main-results)

### Comparison at matched jitter

GlideMOT added less lag than two output smoothers tuned to match its jitter reduction. Δlag measures how many extra frames the trajectory trails the annotated motion compared with unmodified ByteTrack. It does not measure processing time.

| Method | MOT20 drop | MOT20 Δlag | MOT17 drop | MOT17 Δlag |
| --- | ---: | ---: | ---: | ---: |
| EMA | 10.01% | +0.279 | 7.54% | +0.279 |
| One Euro | 10.02% | +0.219 | 7.53% | +0.270 |
| **GlideMOT** | 10.00% | **+0.024** | 7.55% | **+0.076** |

## How it works

GlideMOT changes only the Kalman update. It sets measurement noise to `R = r × R₀` for each match, with `r ≥ 1`. The larger the factor, the more the filter relies on the motion prediction rather than the detection.

[![Figure 2. The host tracker is shown above the blue branch. Candidate dispersion, gated confidence and neighbor overlap set the measurement noise used by the Kalman update.](docs/pipeline.png)](docs/pipeline.png)

*Figure 2 from the [paper](https://ieeexplore.ieee.org/document/11844435), © 2026 IEEE. [MOT17 thumbnails](docs/MOT20_EXAMPLES.md#credits): [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The blue branch uses two sets of boxes from one detector pass. Final detections alone cannot recover the loose candidates.*

- **Candidate dispersion:** the detector's alternative boxes disagree about the target location.
- **Gated confidence:** a low score matters more when the detection overlaps the predicted box.
- **Neighbor overlap:** another detection covers part of the target.

The same [gains](configs/glidemot_paper.yaml) apply to all three trackers. Association rules stay unchanged, but different box updates can affect later matches, especially when a camera turn makes motion prediction unreliable. [Worked example](docs/REPRODUCING.md#overview)

## Quick start

From the repository root in a fresh Python 3.10 environment, run the commands below. This example needs no weights, dataset or GPU.

```bash
python -m pip install .
python examples/quickstart.py
```

Expect track IDs `[1, 2]` on each of the first two frames and `[]` on the empty third frame. The package includes the [paper configuration](configs/glidemot_paper.yaml). To run the paper experiments or edit that file in place, use the [editable installation](docs/REPRODUCING.md#installation).

## Use your own detections

Initialize one tracker per clip. The snippet below runs as written for one frame. Replace the two example arrays and the image with your own inputs, then call `update_frame` once per frame.

```python
import numpy as np
from glidemot.config import load_config
from glidemot.gated_bytetrack import GatedByteTrack
from glidemot.integration import update_frame

cfg = load_config()
tracker = GatedByteTrack(frame_rate=30, **cfg.tracker_kwargs("bytetrack"))
image = np.zeros((120, 160, 3), dtype=np.uint8)
main = np.array([[20, 10, 60, 100, 0.95, 0], [55, 15, 95, 105, 0.89, 0]])
loose = np.vstack((main[:, :5], [24, 10, 64, 100, 0.52]))
tracks = update_frame(tracker, main, loose, image)
print(tracks)
```

| Input | Layout | Empty frame |
| --- | --- | --- |
| Main detections | `N x 6` pixel boxes with scores and class IDs, `[x1, y1, x2, y2, score, class_id]` | `np.empty((0, 6))` |
| Loose candidates | `M x 5` with the same first five columns, or `M x 6` including class | `np.empty((0, 5))` |

Use one class and the same pixel coordinates in both pools. The [YOLOX example](glidemot/yolox_detector.py) uses two suppression thresholds on one forward pass. It returns **five columns** for each pool. For its pedestrian detections, append class ID `0` to the main pool with `main = np.column_stack((main5, np.zeros(len(main5))))`. The loose pool can stay at five columns.

Final boxes alone cannot recover candidate dispersion. Pass an empty pool only when no candidates survived. Missing input (`None`) raises an error.

**The YAML supplies gains.** The [frame helper](glidemot/integration.py) computes the paper's `owned` dispersion and `ioi` overlap in detection row order and refreshes both on every call. Calling only `tracker.update()` skips this step. Bare tracker constructors default to zero gains for host comparisons.

Each nonempty output row contains `[x1, y1, x2, y2, track_id, score, class_id, detection_index]`. Check `len(tracks)` before indexing columns. The paper uses [BoT-SORT with ECC and actual video frames](experiments/main_botsort.py) and [OC-SORT with Kalman posterior output](experiments/main_ocsort.py). Those settings differ from the respective class defaults.

## Reproduction

- **Rescore existing tracks:** use the [Zenodo results](docs/REPRODUCING.md#released-results) and the original benchmark labels. No detector is needed.
- **Run trackers:** the paper's [detection archives](docs/REPRODUCING.md#detections) are not yet released. [Export your own predictions](docs/REPRODUCING.md#detection-export-only-toolsexport_detections_py) before following the [paper commands](docs/REPRODUCING.md#reproducing-the-paper).
- **Check the installation:** the [quick start](#quick-start) and [unit tests](docs/REPRODUCING.md#tests) use no benchmark data. See the [experiment index](experiments/README.md) for other trackers.

[![Tests](https://github.com/Turan-da/GlideMOT/actions/workflows/tests.yml/badge.svg)](https://github.com/Turan-da/GlideMOT/actions/workflows/tests.yml)

## Citation

Jinpeng Zhang, Nanlin Kuang and Quan Liang. **GlideMOT: Selective Measurement-Noise Scaling for Steadier Kalman Outputs in Multi-Object Tracking.** *IEEE Sensors Journal*, Early Access, 2026. DOI [10.1109/JSEN.2026.3761929](https://doi.org/10.1109/JSEN.2026.3761929) · [CITATION.cff](CITATION.cff)

```bibtex
@article{zhang_glidemot,
  title   = {{GlideMOT}: Selective Measurement-Noise Scaling for Steadier Kalman Outputs in Multi-Object Tracking},
  author  = {Zhang, Jinpeng and Kuang, Nanlin and Liang, Quan},
  journal = {IEEE Sensors Journal},
  year    = {2026},
  doi     = {10.1109/JSEN.2026.3761929},
  note    = {Early Access}
}
```

## License

GlideMOT is released under the GNU Affero General Public License v3.0 (see
[LICENSE](LICENSE)). The adapters build on BoxMOT 16.0.8. See the
[third-party notices](NOTICE) for the tracker and evaluation code.
The software license does not cover the paper figure or benchmark footage.
The [MOT20 clips](docs/MOT20_EXAMPLES.md#credits) and the [MOT17 example](docs/MOT17_ATTRIBUTION.md#credits) are separately licensed under CC BY-NC-SA 3.0. See [Detections](docs/REPRODUCING.md#detections) for the provenance of the cached predictions.

## Acknowledgements

GlideMOT builds on [BoxMOT](https://github.com/mikel-brostrom/boxmot) (host
trackers), [TrackEval](https://github.com/JonathonLuiten/TrackEval) (HOTA, IDF1,
MOTA), [ByteTrack](https://github.com/FoundationVision/ByteTrack) and
[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (detector code),
[OC-SORT](https://github.com/noahcao/OC_SORT) and
[BoT-SORT](https://github.com/NirAharon/BoT-SORT). We thank the authors of
MOT17, MOT20 and DanceTrack for making the datasets public.

This work was supported by the Fujian Provincial Department of Finance under
Grant GY-Z23014.
