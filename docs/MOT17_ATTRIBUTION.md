# MOT17: passing behind a lamp post

[GlideMOT](../README.md) · [Before and after the jump](mot17_jitter.png) · [Recompute the plots](#recompute-the-plots)

![At frame 814 the orange center drops farther below the dashed line than the green center. The two panels pause together to show the jump.](mot17_jitter.gif)

**Watch the center dots at frame 814.** As the pedestrian passes behind the lamp post, the annotated center stays at the same height. ByteTrack's center drops **35.3 px**; with GlideMOT it drops **7.9 px**. This example pauses at the jump, unlike the two real-time [MOT20 clips](MOT20_EXAMPLES.md).

## Credits

The [animation](mot17_jitter.gif) and [filmstrip](mot17_jitter.png) use frames
756 through 836 of `MOT17-04-FRCNN` from the [MOTChallenge MOT17 training
set](https://motchallenge.net/data/MOT17/). The dataset lists this footage
as introduced in [MOT16](https://motchallenge.net/data/MOT16/). The `FRCNN` suffix identifies
the sequence directory. Both runs used the same cached YOLOX-X detections.

**Credit:** MOTChallenge, Technical University of Munich, Computer Vision Group.
The GlideMOT authors cropped the footage, overlaid tracker outputs and added
synchronized residual plots. Both adapted figures are licensed under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/),
separately from the [software license](../LICENSE). Retain attribution and
the license link, indicate changes, and share adaptations under the same
terms. The license does not grant commercial use. Consult the source page
for any additional conditions. No endorsement is implied.

## Reading the plots

The left panel is ByteTrack (`base`); the right panel is the same tracker
with GlideMOT (`tri1`). Both use the same fixed crop throughout the walk.
Only track 26 is drawn. The dot marks its center. At frames 813 and 814,
the dashed line marks the center height at 813 for each tracker separately.
The 448 × 380 crops preserve the original pixel scale before browser resizing.
The filmstrip shows frames 756, 813 and 814 for each method.

The GIF shows all 81 frames, synchronized across panels. Playback is slowed
for inspection (source: 30 fps): 40 ms per frame, 140 ms during frames 810–818,
with longer holds at 813 (500 ms) and 814 (1150 ms). The plots use the original
frame order, not playback time.

At each frame, [the evaluator](../glidemot/stability_mot.py) matches all
predictions to valid pedestrian annotations by Hungarian assignment with an
IoU threshold of 0.5. Track 26 matches annotation 3 in both runs for all 81
frames. The display crop has no effect on matching or scoring.

For each consecutive pair, subtract the annotated center displacement from
the predicted center displacement and take the Euclidean norm in original
image pixels. The horizontal axis gives the **ending frame** (757 to 836);
frame 756 initializes the first pair. Each plot shows all 80 raw values on
the same 0 to 40 px scale. RJ is their arithmetic mean.

From 813 to 814 the annotated displacement is (1.50, 0.00) px. The predicted
displacements are (3.42, 35.30) and (2.40, 7.855) px, respectively. The plot
therefore shows **two-dimensional motion errors** of 35.35 and 7.91 px, not
just the vertical movements described in the caption.

We screened moving tracks with continuous identity matches and selected this
window **after inspection** for a conspicuous reduction during partial occlusion.
The error decreased on 64 pairs and increased on 16. The largest difference is
at 813–814. Excluding that pair alone, the remaining 79 pairs average 2.543 vs.
2.244 px. All 80 pairs are retained in the figure. This illustrative case is
not a benchmark estimate; see [all seven sequences](../README.md#results).

## Recompute the plots

After [installing GlideMOT](REPRODUCING.md#installation), extract
`GlideMOT_results.zip` as described in [Released results](REPRODUCING.md#released-results).
Use the **original** MOT17 training annotations with their full frame numbers,
not the renumbered half-val file. From the repository root run:

```bash
python examples/mot17_trace.py results/runs/main_bytetrack_mot17_owned/tracks.zip datasets/MOT17/train/MOT17-04-FRCNN/gt/gt.txt
```

The [script](../examples/mot17_trace.py) writes 80 CSV rows to standard output
and prints `Mean RJ (px): 2.953 -> 2.315` to standard error. It stops if the
identity match fails. No images, detector weights or detection archives are
needed to recompute these numbers.
