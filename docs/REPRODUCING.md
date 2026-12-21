# Reproducing GlideMOT

[Project and examples](../README.md) · [Install](#installation) · [Data](#data-preparation) · [MOT17](#quick-start) · [Paper tables](#reproducing-the-paper) · [Run order](#order-of-runs) · [Archive](#released-results)

Run commands from the repository root. Use a new run tag or a fresh `GLIDEMOT_RUNS_ROOT`
for each independent check. You can [score the published tracks](#released-results)
without running the trackers. For a first test without a dataset, use the
[three-frame example](../examples/quickstart.py).

## What can I download?

The table describes the original Zenodo record. For the extra tracks and
paired reports, see [Extended results](#extended-results).

| Material | Where to find it | What to run |
| --- | --- | --- |
| Rerun a tracker | [Reference scores](../expected/) are included. The [detection archives](#detections) are **not yet released**. | [Export predictions](#detection-export-only-toolsexport_detections_py) on the matching [benchmark data](#datasets). |
| Table II on MOT17 and MOT20 | Six track archives on [Zenodo](https://doi.org/10.5281/zenodo.24920316) | Run TrackEval on the extracted tracks or regenerate tracks with the [paper commands](#reproducing-the-paper). |
| ByteTrack on MOT17 | Five variants, seven sequences each | Compare RJ and Lag in `stability.json`. TrackEval summaries for `base` and `tri1` are in `expected/`. The archive also covers `no_disp`, `no_nsa` and `no_crowd`. |
| DanceTrack, Section VI | The Zenodo archive includes RJ and TrackEval scores for `base`, `tri1` and `pakf`. It omits their tracks. | Run [main_bytetrack_dancetrack.py](../experiments/main_bytetrack_dancetrack.py) on all 25 validation sequences. |
| MOT20 PAKF, Table III | Zenodo includes RJ and Lag. The [supplement](#extended-results) adds PAKF tracks and TrackEval files. | Run [main_bytetrack_mot20.py](../experiments/main_bytetrack_mot20.py) and score `pakf`. |
| OC-SORT output choice, Section V | The archive includes RJ and Lag for `base`. It supplies tracks and TrackEval scores for the KF outputs only. | Compare `base` and `base_kfout` with [the commands below](#oc-sort-output-choice). |
| Table S1, jitter-matched SNSA | Zenodo includes alpha 1 and 1/e. The [supplement](#extended-results) includes the matched run at alpha 3. | Run [control_snsa_matched.py](../experiments/control_snsa_matched.py) and follow its scoring instructions. |

## Overview

The Kalman filter inside a multi-object tracker already smooths its output, but
accuracy scores such as HOTA do not describe this smoothing. The paper measures
it with two rulers, residual jitter (RJ) and response lag (Lag), and proposes
GlideMOT: a plug-in that changes only the measurement-noise covariance R of the
host tracker's Kalman filter, multiplying it by a factor r ≥ 1. Three signals
set the factor:

| Signal | Effect on a matched detection |
| --- | --- |
| Candidate dispersion | More spread among the loose boxes assigned to this detection increases the measurement noise. |
| Detection confidence | Low confidence increases the noise in proportion to the overlap with the predicted box. With zero overlap this factor is 1. |
| Neighbour overlap | Overlap with another detection increases the noise in crowded scenes. |

For example, when the other two factors equal 1, a confidence of 0.5 and
a prediction IoU of 0.5 give `r = 1 + 2.2 * (1 - 0.5) * 0.5 = 1.55`.
The filter uses `1.55 * R0` for this update, giving the detection less
weight. See [the per-frame inputs](../glidemot/integration.py) and
[the ByteTrack update](../glidemot/gated_bytetrack.py).

One set of gains (λ = 6.4, μ = 1.0, k = 2.2), fixed once on ByteTrack with
MOT17, is plugged unchanged into ByteTrack, BoT-SORT and OC-SORT. Across MOT17
and MOT20 half-val it lowers jitter by 6.7–10.0 %, with HOTA changes of −0.34
to +0.42. On ByteTrack the added lag is 0.024–0.076 frames, against
0.219–0.279 frames for exponential and One Euro smoothers tuned to the same
jitter. GlideMOT adds an estimated 3 ms per frame.

The gains depend on credible motion predictions: turning cameras and unreliable
night-time detections expose a trade-off with association accuracy (Section VI
of the paper).

In the code, λ, μ and k are `disp_gain`, `ovl_gain` and `r_gain`.

## Main results

Table II of the paper, MOT17 and MOT20 half-val. RJ is in pixels (lower is
steadier); Δjitter is the relative change of RJ against the host on the same
ground truth; Lag is in frames.

| Dataset | Host / + plug-in | RJ (px) ↓ | Δjitter (%) | Lag (frames) | HOTA | IDF1 | MOTA | IDSW |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MOT17 | ByteTrack | 2.714 | — | 0.1328 | 67.11 | 78.09 | 76.69 | 317 |
| | + GlideMOT | 2.509 | −7.55 | 0.2083 | 66.90 | 77.74 | 76.52 | 327 |
| | BoT-SORT ¹ | 2.821 | — | 0.0245 | 68.50 | 80.87 | 77.94 | 173 |
| | + GlideMOT | 2.628 | −6.85 | 0.0530 | 68.31 | 80.68 | 78.27 | 177 |
| | OC-SORT ² | 2.631 | — | 0.1364 | 65.43 | 75.51 | 75.39 | 328 |
| | + GlideMOT | 2.455 | −6.69 | 0.2135 | 65.73 | 76.36 | 74.88 | 358 |
| MOT20 | ByteTrack | 1.234 | — | 0.0210 | 72.93 | 87.67 | 89.68 | 915 |
| | + GlideMOT | 1.110 | −10.00 | 0.0452 | 72.59 | 87.61 | 89.34 | 855 |
| | BoT-SORT ¹ | 1.274 | — | 0.0085 | 73.37 | 87.55 | 90.13 | 786 |
| | + GlideMOT | 1.159 | −8.99 | 0.0270 | 73.79 | 88.04 | 90.21 | 719 |
| | OC-SORT ² | 1.197 | — | 0.0273 | 72.89 | 86.91 | 89.37 | 977 |
| | + GlideMOT | 1.077 | −10.02 | 0.0547 | 72.83 | 86.84 | 89.27 | 982 |

¹ ReID off; BoxMOT's default ECC camera-motion compensation on (reads the raw
images). ² Output switched to the Kalman posterior. Paired intervals,
per-sequence ranges and the common-pair columns are in Table II of the paper.

## Installation

Requires Python 3.10 or 3.11 (`trackeval==1.0.0` does not install on 3.12).
Tested with Python 3.10.18 on Windows.

```bash
conda create -n glidemot python=3.10
conda activate glidemot
python -m pip install -e ".[test]"
```

Use the editable installation above for the paper experiments. It includes
pytest and keeps the dataset, detection and output paths relative to your
checkout. For the tracker alone, `python -m pip install .` includes the
paper YAML. Call `load_config()` to use it or pass a path to your own YAML.

### Detection export only (`tools/export_detections_*.py`)

These scripts use the YOLOX code bundled with ByteTrack (yolox 0.1.0),
not the `yolox` package on PyPI. Running the experiments on the cached
detections does not need it.

```bash
git clone https://github.com/FoundationVision/ByteTrack
git -C ByteTrack checkout d1bf0191adff59bc8fcfeaa0b33d3d1642552a99
export BYTETRACK_SRC="$PWD/ByteTrack"
```

In PowerShell use `$env:BYTETRACK_SRC = (Resolve-Path .\ByteTrack).Path`.
For a new export, put `yolox_x_MOT17_ablation.pt`, `yolox_x_MOT20_ablation.pt`
or `yolox_x_dancetrack_ablation.pt` under `GLIDEMOT_WEIGHTS_ROOT` (default
`weights/`), or pass `--weights /path/to/checkpoint.pt` to the corresponding
export script. Compare the file hash with the matching `detections/*/meta.json`.

### Paths

Default paths are relative to the repository root. Override them with these
environment variables:

| Variable | Contents | Default |
|---|---|---|
| `GLIDEMOT_DATA_ROOT` | parent folder of `MOT17/`, `MOT20/`, `DanceTrack/` | `datasets/` |
| `GLIDEMOT_DET_ROOT` | parent of the extracted benchmark folders | `detections/` |
| `GLIDEMOT_GT_ROOT` | half-val ground truth (`gt_halfval*/`) | `data/` |
| `GLIDEMOT_RUNS_ROOT` | tracker outputs and summaries | `runs/` |
| `GLIDEMOT_WEIGHTS_ROOT` | YOLOX-X detector weights; `osnet_x0_25_msmt17.pt` for the StrongSORT check | `weights/` |

`BOXMOT_SRC` and `TRACKEVAL_SRC` are optional: set them only to use a local
source checkout of BoxMOT or TrackEval instead of the pip packages.

## Data preparation

### Detections

The original detection archives are **not yet released**. You can already
[rescore the archived tracks](#released-results) or [export fresh detections](#detection-export-only-toolsexport_detections_py).
The three-frame example and tests need neither. The inventory below describes
the paper inputs: one folder of YOLOX-X predictions per ZIP, with both main
boxes and loose candidates. Sizes are compressed, in decimal MB.

| Detection archive | Sequences and frames |
| --- | --- |
| `glidemot-mot17.zip`<br>11.14 MB | 7 full training sequences. Evaluate the second half only. |
| `glidemot-mot20.zip`<br>35.03 MB | 4 training sequences, second half only |
| `glidemot-dancetrack.zip`<br>10.68 MB | 25 full validation sequences |

These are model predictions. Each file contains frame numbers and two sets of
boxes with confidence scores. The `FRCNN` suffix identifies the MOT17 sequence.
Both sets of boxes come from YOLOX-X. Obtain images and annotations from the
[benchmark providers](#datasets) and follow their terms. The software license
does not grant permission to redistribute benchmark data.

If you have the original MOT17 archive, place `glidemot-mot17.zip` in `attachments/` and run these
commands from the repository root. Extract once into a fresh location to
avoid overwriting existing predictions.

```bash
python -m zipfile -e attachments/glidemot-mot17.zip detections
python -m experiments check --dataset mot17
```

The first file should be `detections/mot17/MOT17-02-FRCNN.npz`. For MOT20 or
DanceTrack, replace `mot17` in both commands with `mot20` or `dancetrack`.
To keep predictions elsewhere, extract to an external directory and set
`GLIDEMOT_DET_ROOT` to its absolute path. The selected folder (`mot17/`,
`mot20/` or `dancetrack/`) goes directly under that directory.

`check` compares each extracted `.npz` against the [paper checksums](../detections/SHA256SUMS)
and reports missing or changed files. Keep the complete checksum list in the
checkout even for a single benchmark. Run `python -m experiments check` to
verify all 36 files once you have all three benchmarks.

The repository keeps `detections/<benchmark>/meta.json` for each benchmark.
These files record checkpoint hashes and export settings. For a
[new detector export](#detection-export-only-toolsexport_detections_py),
use a fresh `GLIDEMOT_DET_ROOT` to preserve the paper inputs. The checksum
test applies only to exact copies of the original predictions.

The three YOLOX-X checkpoints are indexed by filename in BoxMOT 16.0.8
(`boxmot/detectors/yolox.py`). Match the SHA-256 in each `meta.json` before
regenerating predictions. The training splits used in this study are:

| Benchmark | Checkpoint | Training data |
| --- | --- | --- |
| MOT17 | ByteTrack MOT17 ablation | CrowdHuman and the first half of MOT17 train |
| MOT20 | [SparseTrack](https://github.com/hustvl/SparseTrack#model-zoo) MOT20 ablation | CrowdHuman and the first half of MOT20 train |
| DanceTrack | `yolox_x_dancetrack_ablation.pt` | DanceTrack train |

The exporter uses the detector code in ByteTrack (`d1bf019`). ByteTrack is released under the
[MIT License](https://github.com/FoundationVision/ByteTrack/blob/main/LICENSE)
and YOLOX under the
[Apache License 2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE).
Those links describe the detector code. Check the respective providers' terms
for the benchmarks and weights. The caches contain model predictions. Obtain
the images and annotations from the providers. Only a new export needs weights.
The [MOT17](https://motchallenge.net/data/MOT17/) and
[MOT20](https://motchallenge.net/data/MOT20/) dataset pages specify
CC BY-NC-SA 3.0 and note additional source conditions. For MOT17, see the
source entries for sequences 02 (Vimeo) and 05 (ETH, Ess et al., 2007)
in the training table on the MOT17 page. The `FRCNN`
suffix identifies the sequence directory. Both prediction pools come from
YOLOX-X. DanceTrack's
[agreement](https://github.com/DanceTrack/DanceTrack#agreement) limits dataset
use to non-commercial research. Cite the corresponding benchmark, ByteTrack,
YOLOX and, for MOT20, SparseTrack when using these predictions.

The repository license applies to software. Check the terms accompanying
each separate download before redistributing predictions or results.

### Datasets

Obtain only the benchmark you plan to run from [MOTChallenge](https://motchallenge.net/)
or [DanceTrack](https://github.com/DanceTrack/DanceTrack). Use the matching layout below.

```
datasets/
├── MOT17/train/MOT17-02-FRCNN/ ...
├── MOT20/train/MOT20-01/ ...
└── DanceTrack/val/dancetrack0004/ ...
```

### Half-val ground truth

The MOT17 and MOT20 detectors were trained on the first half of each train
sequence, so these two datasets are evaluated on the second half only.
Run just the matching command to build ground truth from the official files.

```bash
python tools/make_halfval_gt.py                    # -> data/gt_halfval/
python tools/make_halfval_gt.py --dataset mot20    # -> data/gt_halfval_mot20/
```

The output is byte-identical to the ground truth used for the paper.
DanceTrack val is evaluated in full and reads the official `gt/gt.txt`
directly.

## Quick start

To check real examples **without detector predictions**, rescore the [MOT20 walks](MOT20_EXAMPLES.md#recompute-the-plots) or the [MOT17 occlusion](MOT17_ATTRIBUTION.md#recompute-the-plots)
using the released tracks and original labels. To rerun ByteTrack for Table II
on MOT17 half-val, first prepare [detections](#detections), the MOT17 dataset
and the half-val ground truth.

```bash
python tools/make_halfval_gt.py                                                    # once
python experiments/main_bytetrack_mot17.py                                         # tracking and RJ
python tools/add_lag_to_runs.py --runs main_bytetrack_mot17_owned --dataset mot17  # Lag
python tools/eval_hota.py --tag main_bytetrack_mot17_owned --half-val              # HOTA / IDF1 / MOTA
```

The default run gives the host (`base`), GlideMOT with the paper's gains
(`tri1`) and the three leave-one-signal-out variants of Table V. The outputs go
to `runs/main_bytetrack_mot17_owned/`; compare them with the reference copies in
`expected/main_bytetrack_mot17_owned/`, which is part of the repository (there,
the TrackEval summaries sit directly under `<variant>/`, without `_trackeval/`):

```python
import json
from glidemot.paths import RUNS_ROOT
path = RUNS_ROOT / 'main_bytetrack_mot17_owned' / 'stability.json'
d = json.loads(path.read_text(encoding='utf-8'))
for v in ('base', 'tri1'):
    x = d['variants'][v]
    print(v, round(x['overall']['RJ_mean'], 3), round(x['rj_drop_pct'], 2),
          round(x['lag']['Lag_mean'], 4))
# base 2.714 0.0 0.1328
# tri1 2.509 7.55 0.2083
```

`rj_drop_pct` is the jitter reduction against the host in per cent (positive =
steadier). HOTA, IDF1, MOTA and IDSW are columns of
`_trackeval/<variant>/pedestrian_summary.txt` (one header line, one line of
values). For `tri1`: HOTA 66.904, IDF1 77.741, MOTA 76.515, IDSW 327; Table II
rounds to two decimals.

For a short check, use a fresh tag and include the host in the same run:

```bash
python experiments/main_bytetrack_mot17.py --seqs MOT17-02-FRCNN --tag subset --only base,tri1
python tools/add_lag_to_runs.py --runs subset --dataset mot17
python tools/eval_hota.py --tag subset --dataset mot17 --half-val
```

Here the host RJ is 1.8516 and GlideMOT RJ is 1.5512 (16.22% reduction).
These numbers describe one sequence. For other splits or IoU thresholds,
use a new tag or an empty `GLIDEMOT_RUNS_ROOT`. Resuming a run checks the
sequence set and threshold before writing tracks. Include `base` for a new
MOT17 subset with `control_pakf.py` as well. For this control, `ours_rj`
in older archived metadata refers to an earlier setting (2.5130). New full
runs record the paper setting (2.5087). Neither value enters the PAKF tracker.

The Zenodo archive (`results/runs/main_bytetrack_mot17_owned/`, see Released
results) also holds the tracks (in `tracks.zip`) and the `_trackeval/`
results of the three Table V (a) variants: `no_disp` HOTA 66.420, IDF1 77.277,
IDSW 343; `no_nsa` HOTA 66.721, IDF1 77.458, IDSW 346; `no_crowd` HOTA 66.776,
IDF1 77.385, IDSW 346.

The reference copy `expected/main_bytetrack_mot17_owned/stability.json` (identical
to the archived one in `results/runs/`) also holds
twelve gain-sweep variants (`nd*`, `nn*`, `nc*`, note "gain sweep"), run with
`--extra`. They were used to match the jitter of `no_disp`, `no_nsa` and
`no_crowd` to that of `tri1`, so that Table V compares accuracy at the same jitter.
`no_disp`, `no_nsa` and `no_crowd` are the same runs as `nd2`, `nn3` and `nc5`
(same gains, byte-identical tracks), so `tracks.zip` holds only the three named
variants.

## Reproducing the paper

Run commands from the repository root. Use `python experiments/<script>` for
experiment files and `python analysis/<script>` for the two Table VII analyses.
The [experiment index](../experiments/README.md) groups the scripts by task.
`python -m experiments --help` lists the five main drivers. For example,
`python -m experiments mot17` runs `main_bytetrack_mot17.py` with its usual defaults.
MOT17 and MOT20 are evaluated on half-val, DanceTrack on its full val split.
Each script's docstring lists its variants and options. The folders are those
in `results/runs/`; a new run writes the same name under `runs/`.

| Paper | Script and options | Result folder(s) |
|---|---|---|
| Table II, ByteTrack | `main_bytetrack_mot17.py`, `main_bytetrack_mot20.py` | `main_bytetrack_mot17_owned/`, `main_bytetrack_mot20_owned/` |
| Table II, BoT-SORT (including Lag) | `main_botsort.py --dataset mot17` / `mot20` | `main_botsort_mot17/`, `main_botsort_mot20/` |
| Table II, OC-SORT (including Lag) | `main_ocsort.py --dataset mot17` / `mot20` | `main_ocsort_mot17_owned/`, `main_ocsort_mot20_owned/` |
| Table II, uncertainty | `eval_uncertainty.py` | `eval_uncertainty/` |
| Lag, ByteTrack and selected controls | `eval_lag.py --dataset mot17` / `mot20` | `eval_lag_mot17_owned.json`, `eval_lag_mot20_owned.json` |
| Table III, transplanted rules and smoothers | `control_rules_smoothers.py --dataset mot17` / `mot20` | `control_rules_smoothers_mot17/`, `_mot20/` |
| Table III (a), One Euro row | `control_oneeuro_beta.py --dataset mot17` / `mot20` | `control_oneeuro_beta_mot17/`, `_mot20/`; `control_oneeuro_beta_mot17_owned.json`, `control_oneeuro_beta_mot20_owned.json` |
| Table III (b), residual-based R | `control_residual_r.py --dataset mot17` / `mot20` | `control_residual_r_mot17/`, `_mot20/` |
| Table III, PAKF | `control_pakf.py` (MOT17); `main_bytetrack_mot20.py`, variant `pakf` (MOT20) | `control_pakf/`; `main_bytetrack_mot20_owned/` |
| Table IV, downstream servo proxy | `servo_proxy.py` | `servo_proxy/` |
| Table IV, paired intervals | released as results only | `eval_paired_intervals/` |
| Table V (a), components removed | `main_bytetrack_mot17.py` | `main_bytetrack_mot17_owned/` |
| Table V (a), `gate_only_k0.469` and `conf_only_k2` | [ablation_owned_controls.py](../experiments/ablation_owned_controls.py) | `ablation_owned_controls_mot17/` |
| Table V (b), flat R at 2.876 | `ablation_flat_r.py` | `ablation_flat_r_mot17/` |
| Table V (b), `flat_3` | [ablation_owned_controls.py](../experiments/ablation_owned_controls.py) | `ablation_owned_controls_mot17/` |
| Table VI, cluster mode × λ | `cluster_mode_2x2.py --dataset mot17` / `mot20` | `cluster_mode_2x2_mot17/`, `_mot20/` |
| Table VI, purity and coverage | `cluster_purity.py --dataset mot17` / `mot20` | `cluster_purity_mot17/`, `_mot20/` |
| Table VII, crowding | `analysis/analysis_crowding.py` (RJ reduction by level), `analysis/analysis_crowding_idsw.py` (IDSW, onto another target's track, ΔMisses); ΔDetA / ΔAssA / ΔLocA from `tools/eval_hota.py` | `results/analysis/crowding.json`, `crowding_idsw.json`; `_trackeval/` of the six main runs |
| Fig. 3, signal probes | `signal_probes.py --dataset mot17 --mode owned` | `signal_probes_mot17_owned/` |
| Fig. 6, gain sensitivity | `gain_sensitivity.py --axis disp` (also `ovl`, `r`, `all`) | `gain_sensitivity_mot17_owned/` |
| Runtime (Section V) | released as results only | `runtime_cost_owned/` |

For Table V, start with `base` and `tri1` from the MOT17 [quick start](#quick-start)
or their [archived tracks](#released-results). A single run of
`ablation_owned_controls.py` checks these two references and produces the
controls for both parts of Table V. See [order of runs](#order-of-runs).

### Other experiments (text and Supplementary Material)

| Script | Contents |
|---|---|
| `update_log.py --dataset mot17`, then `control_learned_r.py --stage train`, then `--stage run` | learned r (MLP probe), Table S1 |
| `control_snsa_matched.py` | SNSA at a jitter-matched α, Table S1 |
| `control_botsort_identity_cmc.py --dataset mot17` / `mot20` | BoT-SORT with identity camera-motion compensation |
| `ablation_owned_controls.py` | transplanted R rules, decomposition of signal ②, uniform enlargement |
| `main_bytetrack_dancetrack.py` | ByteTrack on DanceTrack val with the MOT17 gains, and PAKF |
| `signal_compare.py`, `signal_dispersion.py` | signal ① against box-overlap proxies; signal ① alone, λ sweep |
| `update_log.py --dataset mot17` / `mot20` | log of every KF update, paired with GT |

`analysis/` holds the two crowding scripts of Table VII. The other analyses
added during the revision are released as results only, in `results/analysis/`.

### Order of runs

Most scripts start from the cached detections. The scripts below also read
the outputs of other runs from `runs/`, so run those first. The six Table II
runs can instead be taken from the Zenodo archive: extract their `tracks.zip`
into `runs/<tag>/` as shown in Released results. The archives hold no PAKF
tracks, so `eval_lag.py --dataset mot20` still needs `main_bytetrack_mot20.py`,
which writes the `pakf` variant by default.

| Script | Run first |
|---|---|
| `tools/eval_hota.py` | the run to be scored, and `tools/make_halfval_gt.py` for MOT17 / MOT20 |
| `eval_lag.py --dataset mot17` / `mot20` | `main_bytetrack_mot17.py` / `main_bytetrack_mot20.py`, `control_rules_smoothers.py` on the same dataset, and on MOT17 `control_pakf.py`; a missing folder is reported and skipped |
| `control_oneeuro_beta.py --dataset mot17` / `mot20` | `control_rules_smoothers.py` on the same dataset (it smooths `base`); `eval_lag.py` is optional and only adds the reference values. Run the default grid first, then `--extra 3.8:0.1` (MOT17) or `--extra 2.86:0.3` (MOT20): the two Table III points are not in the grid, and `--extra` merges them into the grid results already written |
| `servo_proxy.py` | on both MOT17 and MOT20: `main_bytetrack_mot17.py` / `main_bytetrack_mot20.py` (`base`, `tri1`), `control_rules_smoothers.py` (`ema_a0767` / `ema_a0777`, `nsa`) and the two `--extra` points of `control_oneeuro_beta.py` |
| `eval_uncertainty.py` | the six Table II runs and their `tools/eval_hota.py` scores, plus the four smoother tracks below. Missing or empty tracks stop the analysis. A missing `pedestrian_detailed.csv` is reported and that pair skipped for HOTA. |
| `analysis/analysis_crowding.py` | the six Table II runs |
| `analysis/analysis_crowding_idsw.py` | the six Table II runs, their `tools/eval_hota.py` scores and the half-val ground truth |
| `ablation_owned_controls.py` | `main_bytetrack_mot17.py` (`base`, `tri1`), or its extracted `tracks.zip`, for the byte-for-byte self-check |
| `control_residual_r.py` | the `base` tracks of `main_bytetrack_<dataset>_owned` for the selected dataset, generated or extracted |
| `update_log.py --dataset mot17` / `mot20` | optional: `main_bytetrack_mot17.py` / `main_bytetrack_mot20.py`; without it the byte-for-byte check is left out (`byte_identical_to_ref` is null) |
| `control_learned_r.py` | `update_log.py --dataset mot17`, then `--stage train`, then `--stage run`. Each run needs the matching `main_bytetrack_<dataset>_owned/base` tracks. Run MOT17 first to fix α* before MOT20. |

The four smoother inputs for `eval_uncertainty.py` are `ema_a0767` (MOT17),
`ema_a0777` (MOT20) and the two extra One Euro points. Run from the repository root:

```bash
python experiments/control_rules_smoothers.py --dataset mot17 --only base,ema_a0767
python experiments/control_rules_smoothers.py --dataset mot20 --only base,ema_a0777
python experiments/control_oneeuro_beta.py --dataset mot17 --extra 3.8:0.1
python experiments/control_oneeuro_beta.py --dataset mot20 --extra 2.86:0.3
```

For the complete Table III sweep run each One Euro grid first (omit `--extra`),
then add its extra point. The servo experiment also needs `nsa` on both datasets.
One Euro evaluates each point in a temporary directory. Points within
`--keep-within` are kept. An existing track set is reused only if identical.
With a non-default IoU threshold the target is re-scored from the corresponding
ByteTrack `tri1` tracks, so these must be present too.

## Evaluation

RJ and Lag are computed by the code in `glidemot/` and written to
`runs/<tag>/stability.json`. `tools/add_lag_to_runs.py` adds Lag to run
folders that do not have it yet. The script checks for missing or empty
tracks before updating each summary. `eval_lag.py` skips incomplete variants
and stops if none can be scored or if writing would discard previous variants.

HOTA, IDF1 and MOTA come from TrackEval 1.0.0 (PyPI), which gives the same
scores as the TrackEval version used for the paper (checked on MOT17 half-val):

```bash
python tools/eval_hota.py --tag main_bytetrack_mot17_owned --half-val
python tools/eval_hota.py --tag main_bytetrack_mot20_owned --dataset mot20 --half-val
python tools/eval_hota.py --tag main_bytetrack_dancetrack_owned --dataset dancetrack
```

`tools/eval_hota.py` reads `runs/<tag>/<variant>/<seq>.txt` and writes its own
seqmap from the sequences that were run.

### OC-SORT output choice

Section V compares matched detections (`base`) with the KF posterior (`base_kfout`)
at zero gains. Table II uses `base_kfout` and `tri1_kfout`. To check the output
choice alone, prepare the two half-val splits and use fresh run tags.

```bash
python experiments/main_ocsort.py --dataset mot17 --tag output_choice_mot17 --only vanilla,base,base_kfout
python tools/eval_hota.py --dataset mot17 --half-val --tag output_choice_mot17 --variants base,base_kfout
python experiments/main_ocsort.py --dataset mot20 --tag output_choice_mot20 --only vanilla,base,base_kfout
python tools/eval_hota.py --dataset mot20 --half-val --tag output_choice_mot20 --variants base,base_kfout
```

`vanilla` checks that `base` matches the unmodified host byte for byte. Compare
the `COMBINED` rows in the two `pedestrian_detailed.csv` files for each dataset.
Multiply `HOTA___AUC` by 100 before rounding to two decimals. On MOT17 the
scores are 65.44 and 65.43. On MOT20 they are 72.85 and 72.89.

## Released results

Download `GlideMOT_results.zip` from [Zenodo](https://doi.org/10.5281/zenodo.24920316)
and extract it into `results/` at the repository root. The `.npz` files under
`runs/control_learned_r/models/` store the learned-noise control parameters
for Table S1. Rerunning a tracker requires separate [detector predictions](#detections).

For archived runs, look under `results/runs/<tag>/`. Coverage varies by variant
as shown in [What can I download?](#what-can-i-download).

- `stability.json`: run settings (`config`), `overall.RJ_mean` (RJ, px),
  `r_scale_mean` (r̄), per-sequence values and, where available, `rj_drop_pct`
  (jitter reduction against the host, %) and `lag.Lag_mean` (Lag, frames);
- `_trackeval/<variant>/pedestrian_summary.txt`: the TrackEval scores.

For ByteTrack on MOT20 the archived `stability.json` omits both reduction and
Lag. See `results/runs/eval_lag_mot20_owned.json` under `variants.base` and
`variants.ours_tri1`. For PAKF use `variants.pakf.net_lag_vs_base` in that file
and `variants.pakf.overall.RJ_mean` in `stability.json`. The historical path
omits `_owned`. The generated tracks belong in `main_bytetrack_mot20_owned/pakf/`.
For PAKF HOTA and IDSW, use the [supplement](#extended-results) or run
`main_bytetrack_mot20.py` and the MOT20 TrackEval command in [Evaluation](#evaluation).

The tracker outputs of Table II are in six archives:

| Host | MOT17 | MOT20 | Variants (host, GlideMOT) |
|---|---|---|---|
| ByteTrack | `main_bytetrack_mot17_owned/tracks.zip` | `main_bytetrack_mot20_owned/tracks.zip` | `base`, `tri1`; MOT17 also `no_disp`, `no_nsa`, `no_crowd` |
| BoT-SORT | `main_botsort_mot17/tracks.zip` | `main_botsort_mot20/tracks.zip` | `base_cmc`, `tri1_cmc` |
| OC-SORT | `main_ocsort_mot17_owned/tracks.zip` | `main_ocsort_mot20_owned/tracks.zip` | `base_kfout`, `tri1_kfout` |

Each holds the host and the GlideMOT output for every sequence; the ByteTrack
MOT17 archive also holds the three Table V (a) variants. The six archives hold
87 files in total. `results/runs/tracks_zip_md5.txt` lists the MD5 of each archive and
`results/runs/tracks_md5.txt` that of each file inside. The ByteTrack MOT20
archive holds no tracks of the PAKF control; `main_bytetrack_mot20.py` writes
them to `main_bytetrack_mot20_owned/pakf/`. The DanceTrack archive contains
per-sequence stability metrics, TrackEval summaries and detailed CSVs. To
recreate the matched Table S1 row, `control_snsa_matched.py` evaluates five
alpha values and selects the one closest to the GlideMOT RJ. Check for
`snsa_a3` in `selection.variant` before comparing HOTA and IDSW.

To score the released outputs without re-running the trackers, extract an
archive into the run folder of the same name and evaluate it:

```bash
python -c "from glidemot.paths import RUNS_ROOT; from zipfile import ZipFile; tag='main_bytetrack_mot17_owned'; dest=RUNS_ROOT/tag; dest.mkdir(parents=True, exist_ok=False); ZipFile('results/runs/'+tag+'/tracks.zip').extractall(dest)"
python tools/eval_hota.py --tag main_bytetrack_mot17_owned --half-val
```

Each archive stores `<variant>/<seq>.txt`, the layout that `tools/eval_hota.py`
reads from `runs/<tag>/`.

### Analysis outputs

- `results/analysis/` holds the outputs of the analyses added during the
  revision. `crowding.json` and `crowding_idsw.json` (Table VII) come from
  `analysis/analysis_crowding.py` and `analysis/analysis_crowding_idsw.py`; run
  again, they write new files to `runs/analysis/` and stop rather than
  overwrite an existing output. The other files are released as results only.
- `strongsort_nsa_mot17.json`, `strongsort_eval_mot17.json` and
  `strongsort/mot17/_trackeval/` in `results/analysis/` hold the check of the
  NSA rule switched on (`nsa_on`) and off (`nsa_off`) inside StrongSORT
  (Sections IV and V). Only the evaluation is released, not the StrongSORT
  scripts or tracker outputs.
- `results/paired_intervals/e1_intervals.json` holds the paired intervals of 15
  rows: Table II (6), Table V (7) and Table VI (2), from a cluster bootstrap over
  GT identities with 1000 draws and seed 20261117. It is released as a result
  only.
- `results/rj_dependence/<host>_<dataset>/RESULT.json` is the audit of
  2026-09-29 of the common-pair RJ reduction (Table II (a)) for the six main
  pairs, also released as a result only.

### Extended results

The optional supplement is a separate release candidate. It adds tracks for
the gain sweeps in Fig. 6, BoT-SORT with camera motion compensation disabled,
DanceTrack, MOT20 PAKF and the Table S1 controls. You can still use Zenodo
alone for the six Table II host comparisons.

When you have both ZIPs, check their SHA-256 hashes against the accompanying
`SHA256SUMS`. Keep the ZIPs intact in the same directory. From that directory,
run the following command with Python 3.10 and a new output directory.

```bash
python -I -B -X utf8 GlideMOT_tables_sweeps_20261214_candidate.zip GlideMOT_results.zip paper_runs
```

The command uses the Python standard library. It checks 604 track paths and
170 score files. Each run has predictions in `<tag>/<variant>/` and reports in
`<tag>/_trackeval/<variant>/`. To inspect Fig. 6, look in
`paper_runs/gain_sensitivity_mot17_owned/`. For the camera motion control, use
`paper_runs/control_botsort_identity_cmc_mot17_owned/`.

Set `GLIDEMOT_RUNS_ROOT` to the absolute path of `paper_runs/` before using
the repository scripts. Keep a separate working copy for rescoring. Read
stability, lag and aggregate analyses from the original Zenodo ZIP. Use the
benchmark providers' annotations for any new evaluation.

### Supplementary tables

Paths below are relative to the extracted Zenodo archive. Some comparisons
provide summary statistics only. See [the archive overview](#what-can-i-download)
for the jitter-matched SNSA run in Table S1.

For Table S1, use the `COMBINED` row of `pedestrian_detailed.csv`.
Multiply `HOTA___AUC` by 100 and round only the final value. The summary
text has already been rounded. For the GlideMOT lag interval, use
`lag.mot17.ours.ci95_paired` in `runs/eval_paired_intervals/paired.json`.

| Table | Where to look |
| --- | --- |
| S1 | Average the three seeds for each learned control in `runs/control_learned_r_mot17/`. The matched scale is in `runs/control_learned_r/learned_scaled_alpha.json`. |
| S2 | Use the `Table V` rows in `analysis/ablation_diffs.json` for changes relative to the full rule. |
| S3 | Use `new_intervals.gt_cluster.ci95` in each `rj_dependence/<host>_<dataset>/RESULT.json` for the confidence interval grouped by ground-truth identity. The older `common_drop_ci95` field uses a different sampling unit. |
| S4 | See `runs/servo_proxy/servo.json` for the 5 Hz results and `runs/eval_paired_intervals/paired.json` for the paired intervals. |
| S5 | See `analysis/metric_comparison.json` for stability and smoothness. The half-frame delay and the EMA with weight 0.5 were computed from host tracks during evaluation. |

## Repository layout

```
GlideMOT/
├── glidemot/       the plug-in, the three host trackers, baselines, RJ / Lag metrics, dataset readers
├── configs/        glidemot_paper.yaml
├── experiments/    experiment index, drivers and shared protocols
├── analysis/       crowding analysis of Table VII
├── tools/          detection export, half-val ground truth, TrackEval scoring, Lag
├── detections/     metadata, checksums and default location for cached predictions
├── expected/       reference scores: 12 expected outputs and 1 self-check reference
├── tests/          unit tests (GitHub Actions, Ubuntu and Windows)
├── examples/       quick start and synthetic track export
└── docs/           reproduction guide and figures
```

Local directories include `attachments/` for detection ZIPs, `results/` for
the Zenodo archive, `datasets/`, `weights/`, `runs/` and `data/gt_halfval*/`.

## Tests

```bash
python -m pytest -q tests
```

The lightweight tests need NumPy, PyYAML and pytest. They run without the benchmark data.
See [the project README](../README.md#citation) for citation and licensing information.
