"""Exercise the ByteTrack drivers with in-memory detections and tracks."""
from contextlib import nullcontext
from io import StringIO
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from glidemot import boxmot_bridge, dancetrack_io, mot17_io, mot20_io, stability_mot


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
SPLITS = [(mot20_io, "mot20", 6), (dancetrack_io, "dancetrack", 1)]


@pytest.fixture
def entries(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with patch.dict(sys.modules, {"boxmot": None, "torch": None}):
        scripts = {}
        for io, tag, _ in SPLITS:
            monkeypatch.setattr(io, "read_seqinfo", lambda seq: {
                "length": 8, "height": 9, "width": 13, "fps": 24})
            script = EXPERIMENTS / f"main_bytetrack_{tag}.py"
            scripts[tag] = runpy.run_path(str(script))["main"].__globals__
        yield scripts


@pytest.mark.parametrize("io,tag,lo", SPLITS)
def test_frames_signals_and_variants(entries, monkeypatch, io, tag, lo):
    script = entries[tag]
    shared = sys.modules["experiments._shared.bytetrack"]
    assert [v[0] for v in script["VARIANTS"]] == ["base", "tri1", "pakf"]
    base, tri1, pakf = [v[2:] for v in script["VARIANTS"]]
    assert base == ({}, None, False)
    assert tri1 == (shared.WORK_POINT, "ioi", False)
    assert pakf == ({"enable_u": True, "enable_p": True}, None, True)
    for cache in ("_DISP_CACHE", "_OVL_CACHE"):
        assert entries["mot20"][cache] is not entries["dancetrack"][cache]

    calls, loads, writes = [], [], []
    main = np.array([[1., 2., 3., 4., .9, 0.]])
    loose = np.vstack([main, main])

    def detections(seq, **kw):
        assert (seq, kw["tag"], kw["frame_range"]) == ("S", tag, (lo, 8))
        loads.append(kw["variant"])
        return {lo: main, 8: main} if kw["variant"] == "main" else {lo: loose}

    def dispersion(a, b, mode):
        assert mode == shared.CLUSTER_MODE
        np.testing.assert_array_equal(a[lo], main[:, :5])
        np.testing.assert_array_equal(b[lo], loose[:, :5])
        return {lo: (np.array([.4]), np.array([2]))}

    class Tracker:
        def __init__(self, **kw):
            calls.append(kw)

        def set_dispersion(self, values):
            calls.append(("d", values.tolist()))

        def set_overlap(self, values):
            calls.append(("o", values.tolist()))

        def update(self, dets, image):
            assert image.shape == (9, 13, 3) and image.dtype == np.uint8
            assert dets.shape[1] == 6 and dets.dtype == np.float64
            calls.append(len(dets))
            if len(dets):
                return [[11, 12, 13, 14, 7, .8, 0, 99]]
            return None if len(calls) % 2 else []

    gated_log = SimpleNamespace(r_scale_log=[1., 2.])
    pakf_log = SimpleNamespace(r_scale_log=[3.])
    monkeypatch.setitem(sys.modules, "glidemot.gated_bytetrack",
                        SimpleNamespace(GatedByteTrack=Tracker, GatedSTrack=gated_log))
    monkeypatch.setitem(sys.modules, "glidemot.pakf_baseline",
                        SimpleNamespace(PAKFByteTrack=Tracker, PAKFSTrack=pakf_log))
    monkeypatch.setattr(boxmot_bridge, "reset_track_ids", lambda: calls.append("reset"))
    monkeypatch.setattr(io, "load_yolox_detections", detections)
    monkeypatch.setattr(io, "write_mot_results", lambda path, rows: writes.append((path, rows)))
    monkeypatch.setattr(shared.dsp, "sequence_dispersion", dispersion)
    monkeypatch.setattr(shared.bp, "frame_proxy", lambda v, kind: np.array([.6]))

    path = Path("S.txt")
    for variant in (base, pakf, tri1, tri1):
        calls.clear()
        log = script["run_sequence"]("S", path, *variant)
        source = pakf_log if variant == pakf else gated_log
        assert log == source.r_scale_log and log is not source.r_scale_log
        assert calls[:2] == ["reset", {"frame_rate": 24, **shared.TRACKER_KWARGS, **variant[0]}]
        if variant == tri1:
            assert calls[2:] == ([("d", [.4]), ("o", [.6]), 1]
                                 + [("d", []), ("o", []), 0] * (7 - lo)
                                 + [("d", [0.]), ("o", [.6]), 1])
        else:
            assert calls[2:] == [1] + [0] * (7 - lo) + [1]
            assert not script["_DISP_CACHE"] and not script["_OVL_CACHE"]
        assert writes[-1] == (path, [[f, 7, 11, 12, 13, 14, .8] for f in (lo, 8)])
    assert loads.count("loose") == 1
    assert script["dispersion_of"]("S") is script["_DISP_CACHE"]["S"]
    assert script["overlap_of"]("S", "ioi") is script["_OVL_CACHE"]["S", "ioi"]
    assert loads.count("main") == 6  # four runs, one dispersion and one overlap computation


def test_mot17_sweep_and_variance_inputs(entries, monkeypatch, tmp_path):
    shared = sys.modules["experiments._shared.bytetrack"]
    sweep = runpy.run_path(str(EXPERIMENTS / "signal_dispersion.py"))
    controls = runpy.run_path(str(EXPERIMENTS / "ablation_owned_controls.py"))
    events = []

    class Tracker:
        def __init__(self, **kwargs):
            self.gain = kwargs.get("disp_gain", 0)

        def set_dispersion(self, values):
            events.append(("disp", values.tolist()))

        def set_measurement_var(self, values):
            events.append(("variance", values.shape, bool(np.isnan(values).all())))

        def update(self, dets, image):
            events.append(("update", len(dets)))
            return []

    track = SimpleNamespace(r_scale_log=[1.], disp_log=[], ovl_log=[])
    monkeypatch.setitem(sys.modules, "glidemot.gated_bytetrack",
                        SimpleNamespace(GatedByteTrack=Tracker, GatedSTrack=track))
    monkeypatch.setattr(boxmot_bridge, "reset_track_ids", lambda: None)
    monkeypatch.setattr(mot17_io, "read_seqinfo", lambda seq: dict(height=20, width=20, fps=30))
    monkeypatch.setattr(mot17_io, "write_mot_results", lambda *args: None)
    monkeypatch.setattr(shared.mot17, "frame_range", lambda seq: (7, 8))
    monkeypatch.setattr(shared.mot17, "_detections", lambda *args: {7: np.ones((1, 6)), 8: np.ones((1, 6))})
    monkeypatch.setattr(shared.mot17, "dispersion_of", lambda seq: {7: (np.array([2.]), 1)})
    monkeypatch.setitem(controls["run_sequence"].__globals__, "cluster_var_of", lambda seq: {7: np.ones((1, 4))})
    out = tmp_path / "S.txt"
    assert sweep["run_sequence"]("S", out, {}) == ([1.], [])
    assert events == [("disp", [2.]), ("update", 1), ("disp", [0.]), ("update", 1)]
    events.clear()
    assert controls["run_sequence"]("S", out, {"r_mode": "utrack"}, None, True) == [1.]
    assert events == [("variance", (1, 4), False), ("update", 1), ("variance", (1, 4), True), ("update", 1)]


@pytest.mark.parametrize("io,tag,lo", SPLITS)
def test_partial_run_summary(entries, monkeypatch, capsys, io, tag, lo):
    script = entries[tag]
    output = StringIO()
    dataset = "MOT20 half-val" if tag == "mot20" else "DanceTrack val"
    folder = Path(f"main_bytetrack_{tag}_owned")
    base = {"overall": {"RJ_mean": 2.0}}

    def prior(run_dir, seqs, threshold, **settings):
        assert (run_dir, seqs, threshold) == (folder, ["S"], .7)
        assert settings == {"detections": tag, "dataset": dataset}
        return {"base": base}

    def evaluate(tracks, gt, threshold):
        assert tracks == folder / "tri1" / "S.txt"
        assert gt == ("S", (lo, 8)) and threshold == .7
        return {"RJ_mean": 1.5, "Coverage": .9}

    def capture(path, mode, encoding):
        assert path == folder / "stability.json" and mode == "w" and encoding == "utf-8"
        return nullcontext(output)

    monkeypatch.setattr(sys, "argv", [tag, "--seqs", "S", "--only", "tri1", "--iou-thr", "0.7"])
    monkeypatch.setitem(script, "RUNS_ROOT", Path())
    monkeypatch.setitem(script, "prior_variants", prior)
    monkeypatch.setitem(script, "run_sequence", lambda *args: [1., 2.])
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys.modules["experiments._shared.bytetrack"], "open", capture, raising=False)
    monkeypatch.setattr(io, "read_mot_results", lambda path: path)
    monkeypatch.setattr(io, "load_gt", lambda seq, frame_range: (seq, frame_range))
    monkeypatch.setattr(stability_mot, "evaluate_sequence", evaluate)
    monkeypatch.setattr(stability_mot, "aggregate", lambda rows: rows["S"])
    script["main"]()
    data = json.loads(output.getvalue())
    cfg = data["config"]
    assert data["schema_version"] == 1 and cfg["dataset"] == dataset
    assert (cfg["seqs"], cfg["detections"], cfg["iou_thr"]) == (["S"], tag, .7)
    if tag == "mot20":
        assert cfg["frame_ranges"] == {"S": [6, 8]}
        assert cfg["protocol"] == "half-val [N//2+2, N], the same rule as MOT17"
    else:
        assert "frame_ranges" not in cfg
        assert cfg["protocol"] == "official val split (no half-split needed)"
    assert list(data["variants"]) == ["base", "tri1"] and data["variants"]["base"] == base
    tri1 = data["variants"]["tri1"]
    assert tri1["n_kf_updates"] == 2 and tri1["r_scale_mean"] == 1.5
    assert "+25.00%" in capsys.readouterr().out
