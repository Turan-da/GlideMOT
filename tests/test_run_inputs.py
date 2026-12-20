"""Checks for partial runs. No datasets, torch or TrackEval required."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from glidemot.run_inputs import (check_detections, matching_base_rj, prior_variants, require_tracks,
                                 reusable_tracks, validate_score_inputs)

ROOT = Path(__file__).resolve().parents[1]
SEQ = "MOT17-02-FRCNN"


@pytest.fixture
def prediction_cache(tmp_path):
    manifest = tmp_path / "SHA256SUMS"
    root = tmp_path / "external cache"
    entries = []
    for tag in ("mot17", "mot20", "dancetrack"):
        (root / tag).mkdir(parents=True)
        meta = json.loads((ROOT / "detections" / tag / "meta.json").read_bytes())
        for seq in meta["per_seq"]:
            name = f"{tag}/{seq}.npz"
            data = name.encode()
            (root / name).write_bytes(data)
            entries.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
    manifest.write_text("".join(entries), encoding="utf-8")
    return manifest, root


def test_check_detections_by_dataset(prediction_cache):
    manifest, root = prediction_cache
    assert check_detections(manifest, root) == 36
    (root / "mot17" / f"{SEQ}.npz").write_bytes(b"truncated")
    assert check_detections(manifest, root, "mot20") == 4
    with pytest.raises(ValueError, match="SHA-256 mismatch: .*MOT17-02-FRCNN"):
        check_detections(manifest, root)


def test_check_detections_single_download(prediction_cache, tmp_path):
    manifest, cache = prediction_cache
    root = tmp_path / "single benchmark"
    shutil.copytree(cache / "mot17", root / "mot17")

    assert check_detections(manifest, root, "mot17") == 7
    for missing in ("mot20", "dancetrack"):
        with pytest.raises(ValueError, match=f"Missing: .*{missing}"):
            check_detections(manifest, root, missing)
    with pytest.raises(ValueError) as exc:
        check_detections(manifest, root)
    assert str(exc.value).count("Missing:") == 29


def test_paper_manifest_matches_metadata(prediction_cache):
    manifest, root = prediction_cache
    def names(path):
        return sorted(line.split()[1] for line in path.read_text(encoding="utf-8").splitlines())

    assert names(manifest) == names(ROOT / "detections" / "SHA256SUMS")


@pytest.mark.parametrize("issue", ["duplicate", "incomplete", "invalid"])
def test_invalid_detection_manifest(prediction_cache, issue):
    manifest, root = prediction_cache
    lines = manifest.read_text(encoding="utf-8").splitlines(True)
    if issue == "duplicate":
        lines[0] = lines[1]
    elif issue == "invalid":
        lines[0] = lines[0].replace("mot17/", "mot17/../")
    else:
        lines.pop()
    manifest.write_text("".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid|Incomplete"):
        check_detections(manifest, root)


def test_check_command_external_root(tmp_path):
    env = dict(os.environ, GLIDEMOT_DET_ROOT=str(tmp_path))
    result = subprocess.run([sys.executable, "-B", "-m", "experiments", "check", "--dataset", "mot17"],
                            cwd=ROOT, env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 1 and result.stderr.count("Missing:") == 7
    assert str(tmp_path / "mot17" / f"{SEQ}.npz") in result.stderr
    assert "GLIDEMOT_DET_ROOT" in result.stderr and not list(tmp_path.iterdir())


@pytest.mark.parametrize("run,script", [
    ("mot17", "main_bytetrack_mot17.py"), ("mot20", "main_bytetrack_mot20.py"),
    ("dancetrack", "main_bytetrack_dancetrack.py"), ("botsort", "main_botsort.py"), ("ocsort", "main_ocsort.py"),
])
def test_experiment_dispatch(run, script, monkeypatch):
    from experiments.__main__ import main

    commands = []
    monkeypatch.setattr(subprocess, "call", lambda cmd: commands.append(cmd) or 7)
    options = ["--tag", "test run", "--seqs", "S,T", "--help"]
    assert main([run, *options]) == 7
    assert commands == [[sys.executable, "-B", str(ROOT / "experiments" / script), *options]]


@pytest.mark.parametrize("run", ["mot17", "mot20", "dancetrack", "botsort", "ocsort"])
def test_experiment_help_without_tracker_dependencies(run):
    result = subprocess.run([sys.executable, "-B", "-m", "experiments", run, "--help"],
                            cwd=ROOT, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "--seqs" in result.stdout and "--tag" in result.stdout
    if run in ("ocsort", "botsort"):
        assert "disp_gain" in result.stdout
    if run == "mot17":
        assert "omit @proxy" in " ".join(result.stdout.split())


def track(root, variant, seq=SEQ, data=b"1,2,3,4,5,6\n"):
    path = root / variant / (seq + ".txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_real_subset_uses_its_own_host():
    path = ROOT / "expected/main_bytetrack_mot17_owned/stability.json"
    ref = json.loads(path.read_text(encoding="utf-8"))
    full = ref["config"]["seqs"]
    rj = {v: ref["variants"][v]["per_seq"][SEQ]["RJ_mean"] for v in ("base", "tri1")}
    paper = ref["config"]["base_rj"]
    base = {"base": {"overall": {"RJ_mean": rj["base"]}}}
    denom = matching_base_rj(base, [SEQ], 0.5, full, paper)
    assert round(100 * (1 - rj["tri1"] / denom), 2) == 16.22
    assert matching_base_rj({}, full, 0.5, full, paper) == paper
    for seqs, iou in (([SEQ], 0.5), (full, 0.7)):
        with pytest.raises(ValueError, match="base"):
            matching_base_rj({}, seqs, iou, full, paper)


@pytest.mark.parametrize("script_name,variant", [("main_bytetrack_mot17", "tri1"), ("control_pakf", "pakf")])
def test_mot17_writes_both_variants(tmp_path, monkeypatch, capsys, script_name, variant):
    from glidemot import mot17_io, paths, stability_mot

    def run_sequence(seq, path, kwargs, proxy=None):
        track(tmp_path / "subset", path.parent.name)
        return ([1.0] if path.parent.name == "base" else [1.0, 2.0]), [1.0], 0

    monkeypatch.setitem(sys.modules, "glidemot.pakf_baseline", SimpleNamespace(PAKFByteTrack=None, PAKFSTrack=None))
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(mot17_io, "half_val_range", lambda seq: (1, 2))
    monkeypatch.setattr(mot17_io, "load_gt", lambda *a, **kw: {})
    monkeypatch.setattr(mot17_io, "read_mot_results", lambda p: p.parent.name)
    monkeypatch.setattr(stability_mot, "evaluate_sequence", lambda name, gt, thr: {
        "RJ_mean": 2.0 if name == "base" else 1.5, "Coverage": 0.9})
    monkeypatch.setattr(stability_mot, "aggregate", lambda rows: rows[SEQ])
    script = ROOT / "experiments" / f"{script_name}.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [str(script), "--tag", "subset", "--seqs", SEQ,
                                      "--only", f"base,{variant}"])
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setitem(main.__globals__, "run_sequence", run_sequence)
    main()
    data = json.loads((tmp_path / "subset/stability.json").read_text(encoding="utf-8"))
    assert data["config"]["base_rj"] == 2.0
    assert data["variants"]["base"]["rj_drop_pct"] == 0.0
    assert data["variants"][variant]["rj_drop_pct"] == 25.0
    assert data["variants"][variant]["r_scale_mean"] == 1.5
    log = capsys.readouterr().out
    if variant == "tri1":
        assert "mean R scale=1.000" in log and "mean R scale=1.500" in log
    else:
        assert data["config"]["ours_rj"] is None
    sys.argv[-1] = variant
    main()
    assert json.loads((tmp_path / "subset/stability.json").read_bytes()) == data


def test_lag_rejects_partial_tracks_before_updating_summary(tmp_path, monkeypatch):
    from glidemot import paths

    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["add_lag_to_runs.py", "--runs", "subset"])
    track(tmp_path / "subset", "base")
    path = tmp_path / "subset/stability.json"
    raw = json.dumps({"config": {"seqs": [SEQ]}, "variants": {"base": {}, "tri1": {}}})
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="tri1"):
        runpy.run_path(str(ROOT / "tools/add_lag_to_runs.py"), run_name="__main__")
    assert path.read_text(encoding="utf-8") == raw


def test_oneeuro_preserves_existing_results(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    keep_tracks = runpy.run_path(str(ROOT / "experiments/control_oneeuro_beta.py"))["keep_tracks"]
    dest = tmp_path / "saved"
    track(tmp_path, "new")
    keep_tracks(tmp_path / "new", dest)
    original = (dest / f"{SEQ}.txt").read_bytes()
    new = track(tmp_path, "another")
    keep_tracks(new.parent, dest)
    new.write_bytes(b"other output")
    with pytest.raises(FileExistsError, match="Different tracks"):
        keep_tracks(new.parent, dest)
    assert (dest / f"{SEQ}.txt").read_bytes() == original


def test_lag_without_inputs_preserves_existing_scores(tmp_path, monkeypatch):
    from glidemot import mot17_io, paths

    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(mot17_io, "half_val_range", lambda seq: (1, 2))
    monkeypatch.setattr(mot17_io, "load_gt", lambda *a, **kw: {})
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["eval_lag.py", "--only", "base"])
    path = tmp_path / "eval_lag_mot17_owned.json"
    original = b'{"variants": {"base": {}, "ours_tri1": {}}}'
    path.write_bytes(original)
    with pytest.raises(SystemExit, match="No complete variants"):
        runpy.run_path(str(ROOT / "experiments/eval_lag.py"), run_name="__main__")
    assert path.read_bytes() == original


def test_resume_rejects_other_runs_and_damaged_metadata(tmp_path):
    path = tmp_path / "stability.json"
    cfg = dict(seqs=[SEQ], iou_thr=0.5, host="ocsort")
    row = dict(overall=dict(RJ_mean=1.0), per_seq={SEQ: {}})
    path.write_text(json.dumps(dict(config=cfg, variants={"base": row})), encoding="utf-8")
    assert prior_variants(tmp_path, [SEQ], 0.5, host="ocsort") == {"base": row}
    for seqs, iou, host in (([SEQ], 0.6, "ocsort"), (["other"], 0.5, "ocsort"),
                            ([SEQ], 0.5, "botsort"), ([SEQ, SEQ], 0.5, "ocsort")):
        with pytest.raises(ValueError):
            prior_variants(tmp_path, seqs, iou, host=host)
    with pytest.raises(ValueError, match="disagree"):
        validate_score_inputs(tmp_path, ["base"], ["other"])
    for invalid in ("{", "{}", json.dumps(dict(config=cfg, variants={"base": {}}))):
        path.write_text(invalid, encoding="utf-8")
        with pytest.raises(ValueError, match="metadata"):
            prior_variants(tmp_path, [SEQ], 0.5)
        assert path.read_text(encoding="utf-8") == invalid


def test_extracted_tracks_and_cross_variant_checks(tmp_path):
    track(tmp_path, "base")
    track(tmp_path, "tri1", data=b"")
    with pytest.raises(FileNotFoundError, match="tri1"):
        validate_score_inputs(tmp_path, ["base", "tri1"], [SEQ])
    track(tmp_path, "tri1")
    track(tmp_path, "_trackeval", "summary")
    assert prior_variants(tmp_path, [SEQ], 0.5) == {}
    validate_score_inputs(tmp_path, ["base", "tri1"], [SEQ])
    track(tmp_path, "base", "unrelated")
    with pytest.raises(ValueError, match="Unexpected"):
        prior_variants(tmp_path, [SEQ], 0.5)


def test_cached_status_is_rechecked(tmp_path):
    previous = {"base": {"byte_identical_to_ref": False}}
    with pytest.raises(FileNotFoundError, match=SEQ):
        require_tracks(tmp_path / "ref", [SEQ])
    track(tmp_path, "ref")
    assert not reusable_tracks(tmp_path, "base", previous, [SEQ], tmp_path / "ref")
    track(tmp_path, "base")
    assert reusable_tracks(tmp_path, "base", previous, [SEQ], tmp_path / "ref")
    previous["base"]["byte_identical_to_ref"] = True
    track(tmp_path, "ref", data=b"different")
    assert not reusable_tracks(tmp_path, "base", previous, [SEQ], tmp_path / "ref")


@pytest.mark.parametrize("dataset,flags,reason", [
    ("mot17", [], "requires --half-val"), ("mot20", [], "requires --half-val"),
    ("dancetrack", ["--half-val"], "cannot be used together"),
    ("mot17", ["--half-val"], "not found"),
])
def test_score_protocol_and_custom_root(tmp_path, dataset, flags, reason):
    proc = subprocess.run([sys.executable, "-B", str(ROOT / "tools/eval_hota.py"),
                           "--tag", "check", "--dataset", dataset, *flags],
                          env=dict(os.environ, GLIDEMOT_RUNS_ROOT=str(tmp_path)),
                          capture_output=True, text=True)
    assert proc.returncode and reason in proc.stderr
    if reason == "not found":
        assert str(tmp_path / "check") in proc.stderr
