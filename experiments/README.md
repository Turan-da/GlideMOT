# GlideMOT experiments

To try the tracker without datasets, start with the [three-frame example](../README.md#quick-start).
For the example below, extract [the MOT17 predictions](../docs/REPRODUCING.md#detections) into `detections/` and [prepare the MOT17 ground truth](../docs/REPRODUCING.md#half-val-ground-truth). Run the commands from the repository root.

```bash
python -m experiments --help
python -m experiments check --dataset mot17
python -m experiments mot17 --seqs MOT17-02-FRCNN --only base,tri1 --tag subset
```

`check` verifies one benchmark without running a tracker. Set `GLIDEMOT_DET_ROOT` to use an external directory. Omit `--dataset` only when all three archives are extracted.

Choose `mot17`, `mot20` or `dancetrack` for ByteTrack. For the other hosts, use `botsort` or `ocsort` followed by `--dataset mot17` or `--dataset mot20`. Append `--help` to inspect a driver without starting a run. Each benchmark command calls the original script and writes to the same location.

| Goal | Start here | What to check |
| --- | --- | --- |
| First benchmark run | [MOT17 quick start](../docs/REPRODUCING.md#quick-start) | The example above compares `base` and `tri1` on one sequence. The default run also includes three leave-one-out variants. |
| Other hosts and datasets | [Table II and DanceTrack](../docs/REPRODUCING.md#reproducing-the-paper) | MOT17 and MOT20 use half-val. DanceTrack uses full validation. BoT-SORT with ECC needs video frames. |
| Smoothers and controls | [Prerequisites](../docs/REPRODUCING.md#order-of-runs) | Generate the input tracks before running the One Euro, residual, learned or servo comparisons. |
| Table V | [Component and noise controls](../docs/REPRODUCING.md#reproducing-the-paper) | Run [owned controls](ablation_owned_controls.py) once for both parts. [Flat R](ablation_flat_r.py) supplies the separate 2.876 multiplier. |
| Metrics and analysis | [Scoring](../docs/REPRODUCING.md#evaluation) and [archived results](../docs/REPRODUCING.md#released-results) | Match the dataset, variant and output folder before comparing scores. |

The [shared settings](_shared/__init__.py) come from `glidemot`. The [ByteTrack loop](_shared/bytetrack.py) uses the split selected by each driver. [BoT-SORT and OC-SORT](_shared/signals.py) cache detection signals separately for each run.
