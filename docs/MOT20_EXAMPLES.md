# Two walks through MOT20-05

[GlideMOT](../README.md) · [Crossing the crowd](mot20_crossing.webp) · [Changing direction](mot20_crowd.webp) · [Recompute the plots](#recompute-the-plots) · [Credits](#credits)

Both clips show one pedestrian from the second half of the same sequence. We selected these examples after inspecting the archived results for sustained reductions in residual jitter (RJ). They are **not independent benchmark results**. The [full comparison](../README.md#results) includes every half-validation sequence.

| Clip | Original frames | Annotation | ByteTrack ID | With GlideMOT ID | Mean RJ (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crossing the crowd | 2739–2939 | 631 | 646 | 898 | 1.713 → 1.341 |
| Changing direction | 1659–1959 | 950 | 192 | 192 | 1.777 → 1.538 |

The two runs assign track numbers independently. On every frame, the [evaluator](../glidemot/stability_mot.py) matches **all** predicted boxes to valid pedestrian annotations using Hungarian assignment with an IoU threshold of 0.5. The indicated tracks match the same annotated pedestrian throughout each clip, even when their track numbers differ.

## Reading the plots

The orange and green boxes show the original predictions. Each pair uses the same fixed crop and the same source frames. The animations retain all 201 and 301 frames at 25 fps, without slow motion or holds. The first frame initializes the displacement; the elapsed times from the first to last frame are 8 and 12 seconds.

For each adjacent pair, subtract the annotated center displacement from the predicted center displacement. The circular plots show the last ten such vectors and mark the current one with a solid dot. The rings have radii of 2, 5 and 10 original image pixels. The curves show the mean vector **length** over the preceding second (25 pairs). They start at the first full second.

| Clip | Frame pairs with lower error | One-second windows with lower RJ | Smallest window reduction | Reduction without the best pair |
| --- | ---: | ---: | ---: | ---: |
| Crossing the crowd | 151/200 | 176/176 | 8.08% | 20.48% |
| Changing direction | 235/300 | 276/276 | 5.95% | 13.01% |

The windows advance by one frame and overlap. Lower RJ in every window does not mean lower error in every frame pair. The last column is a sensitivity check only: the animations and headline numbers include every pair.

## Recompute the plots

After [installation](REPRODUCING.md#installation), extract the [released archive](REPRODUCING.md#released-results) and use the original `MOT20-05` training annotations, not a renumbered half-validation file. From the repository root:

```bash
python examples/mot20_trace.py results/runs/main_bytetrack_mot20_owned/tracks.zip datasets/MOT20/train/MOT20-05/gt/gt.txt
```

[The script](../examples/mot20_trace.py) prints per-pair errors and rolling means as CSV, with the clip summaries on standard error. The first 24 pairs have no full-second mean. No detector, images or GPU are needed to check these values.

## Credits

Source: [MOTChallenge, MOT20](https://motchallenge.net/data/MOT20/), sequence MOT20-05. The GlideMOT authors cropped the footage, added tracker boxes and synchronized motion-error plots, and resized the comparisons for the README. These adapted clips are licensed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), separately from the [software license](../LICENSE). Retain credit, indicate modifications, and share adaptations under the same terms for noncommercial use.

The [method diagram](pipeline.png) is Fig. 2 from the authors' manuscript of [GlideMOT](https://doi.org/10.1109/JSEN.2026.3761929). Its input and output thumbnails use frame 327 of [MOT17-09](https://motchallenge.net/data/MOT17/). The software license does not extend to this figure.
