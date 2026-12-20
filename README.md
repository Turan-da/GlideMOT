# GlideMOT

**Steadier boxes for ByteTrack, BoT-SORT and OC-SORT.** GlideMOT adjusts the Kalman filter's measurement noise on each match. It uses the spread of nearby candidates, detection confidence and overlap with neighboring boxes. No tracker training is required.

[Paper and citation](#citation) · [Quick start](#quick-start) · [Your detections](#use-your-own-detections) · [Reproduce the paper](docs/REPRODUCING.md) · [Results on Zenodo](https://doi.org/10.5281/zenodo.24920316)

![Two parcels cross. The same detections drive ByteTrack, ByteTrack with an EMA, and ByteTrack with GlideMOT. The plot follows horizontal error for A.](docs/comparison.gif)

**Watch parcel A.** The outline shows the track. The chart shows its horizontal center minus the true center in pixels. Negative values put the estimate to the left of A. These 77 synthetic frames play at reduced speed. The three rows share a clock and the same main detections.

[Static view](docs/comparison.png) · [Generate the coordinates](examples/trace.py) · [How the filter works](docs/REPRODUCING.md#overview)

## Quick start

From the repository root in a fresh Python 3.10 environment, run the commands below. This example needs no weights, dataset or GPU.

```bash
python -m pip install .
python examples/quickstart.py
```

Expect track IDs `[1, 2]` on each of the first two frames and `[]` on the empty third frame. The package includes the [paper configuration](configs/glidemot_paper.yaml). To run the paper experiments or edit that file in place, use the [editable installation](docs/REPRODUCING.md#installation).

To reproduce the animation data, run `python examples/trace.py`. It prints CSV rows for both objects. The EMA uses a new-measurement weight of 0.767 on the host output. This weight was chosen on MOT17. The synthetic scene illustrates the interface and has its own error trace.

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

Use the same class and coordinate system in both pools. The [detector example](glidemot/yolox_detector.py) derives both from one forward pass with different suppression thresholds. Final boxes alone cannot recover candidate dispersion. Pass an empty pool only when no candidates survived. Missing input (`None`) raises an error.

**The YAML supplies gains.** The [frame helper](glidemot/integration.py) computes the paper's `owned` dispersion and `ioi` overlap in detection row order and refreshes both on every call. Calling only `tracker.update()` skips this step. Bare tracker constructors default to zero gains for host comparisons.

Each nonempty output row contains `[x1, y1, x2, y2, track_id, score, class_id, detection_index]`. Check `len(tracks)` before indexing columns. The paper uses [BoT-SORT with ECC and actual video frames](experiments/main_botsort.py) and [OC-SORT with Kalman posterior output](experiments/main_ocsort.py). Those settings differ from the respective class defaults.

## Results

On **MOT17 half-val with ByteTrack**, the three smoothing methods reduced residual jitter by about 7.5%. GlideMOT added 0.076 frames of trajectory lag. Lag measures alignment in time, independently of compute time.

| Output | Jitter reduction | Added lag (frames) | HOTA |
| --- | ---: | ---: | ---: |
| ByteTrack | Reference | 0 | 67.11 |
| + EMA | 7.54% | 0.279 | 66.84 |
| + One Euro | 7.53% | 0.270 | 66.94 |
| **+ GlideMOT** | **7.55%** | **0.076** | 66.90 |

These are benchmark results from Table III. Camera turns and unreliable detections can make the motion prediction less useful. Inspect association accuracy alongside smoothness. The [full comparison](docs/REPRODUCING.md#main-results) reports both gains and losses across hosts.

To run the [MOT17 example](docs/REPRODUCING.md#quick-start), use the MOT17 training set and the [MOT17 detection archive](docs/REPRODUCING.md#detections) (11.14 MB). Detection archives are not included in this repository; redistribution permission for the benchmark-specific files is still being checked. The quick start and [tests](docs/REPRODUCING.md#tests) work without them.

See the [experiment index](experiments/README.md) for other trackers, [paper commands](docs/REPRODUCING.md#reproducing-the-paper) to regenerate results and [archived tracks](docs/REPRODUCING.md#released-results) to rescore existing runs.

## Citation

Jinpeng Zhang, Nanlin Kuang and Quan Liang. **GlideMOT: Selective Measurement-Noise Scaling for Steadier Kalman Outputs in Multi-Object Tracking.** *IEEE Sensors Journal*, Early Access, 2026. DOI `10.1109/JSEN.2026.3761929` · [CITATION.cff](CITATION.cff)

If you find this work useful, please consider giving this repository a star.

```bibtex
@article{zhang_glidemot,
  title   = {{GlideMOT}: Selective Measurement-Noise Scaling for Steadier Kalman Outputs in Multi-Object Tracking},
  author  = {Zhang, Jinpeng and Kuang, Nanlin and Liang, Quan},
  journal = {IEEE Sensors Journal},
  doi     = {10.1109/JSEN.2026.3761929},
  note    = {Early Access}
}
```

## License

GlideMOT is released under the GNU Affero General Public License v3.0 (see
[LICENSE](LICENSE)). The adapters build on BoxMOT 16.0.8. See the
[third-party notices](NOTICE) for the tracker and evaluation code.
The code license covers software. See [Detections](docs/REPRODUCING.md#detections)
for the provenance of the cached predictions and the separate benchmark inputs.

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
