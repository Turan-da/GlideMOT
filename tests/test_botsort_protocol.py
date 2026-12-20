"""Exercise BoT-SORT and OC-SORT dataset switches without BoxMOT, OpenCV or datasets."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from glidemot import mot17_io, mot20_io, paths


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def load_script(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def fake_inputs(monkeypatch, io, dataset, root, reads):
    # Deliberately use the same sequence name and detection count in both datasets.
    main = np.array([[10, 10, 50, 90, 0.8, 0], [18, 10, 68, 90, 0.9, 0]])
    loose = np.array([[10, 10, 50, 90, 0.8, 0], [12, 10, 52, 90, 0.6, 0]])
    if dataset == "mot20":
        main[1, [0, 2]] = [55, 95]
        loose = loose[:0]

    def detections(seq, tag, variant, frame_range):
        assert (seq, tag, frame_range) == ("shared", dataset, (1, 1))
        reads.append((tag, variant))
        return {1: {"main": main, "loose": loose}[variant]}

    monkeypatch.setattr(io, "half_val_range", lambda seq: (1, 1))
    monkeypatch.setattr(io, "read_seqinfo", lambda seq: dict(fps=30, height=100, width=100))
    monkeypatch.setattr(io, "load_gt", lambda seq, frame_range: {})
    monkeypatch.setattr(io, "seq_dir", lambda seq: root / dataset / seq)
    monkeypatch.setattr(io, "load_yolox_detections", detections)


def test_update_log_separates_equal_sequence_names(tmp_path, monkeypatch):
    reads = []
    monkeypatch.setattr(sys, "path", sys.path.copy())
    entry = load_script(monkeypatch, "update_log")
    for io, ds, expected in [(mot17_io, "mot17", 0.8), (mot20_io, "mot20", 0.0), (mot17_io, "mot17", 0.8)]:
        fake_inputs(monkeypatch, io, ds, tmp_path, reads)
        d, _ = entry.dispersion_of(io, ds, "shared")[1]
        assert bool(d[0] > 0) == bool(expected)
        assert entry.overlap_of(io, ds, "shared")[1][0] == pytest.approx(expected)
    assert reads.count(("mot17", "loose")) == reads.count(("mot20", "loose")) == 1


@pytest.mark.parametrize("ecc", [True, False], ids=["main", "identity"])
def test_dataset_switch_in_one_process(tmp_path, monkeypatch, ecc):
    signals, reads = [], []

    class Tracker:
        def __init__(self, frame_rate, **kwargs):
            self.dispersion = self.overlap = None

        def set_dispersion(self, values):
            self.dispersion = values

        def set_overlap(self, values):
            self.overlap = values

        def update(self, dets, image):
            if self.dispersion is not None or self.overlap is not None:
                signals.append((self.dispersion, self.overlap))
            return [[*dets[0, :4], 1, dets[0, 4], 0, 0]]

    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(imread=lambda path: np.zeros((100, 100, 3))))
    monkeypatch.setitem(sys.modules, "glidemot.gated_botsort", SimpleNamespace(
        GatedBotSort=Tracker, _IdentityCMC=object, reset_botsort_ids=lambda: None))
    monkeypatch.setitem(sys.modules, "glidemot.gated_bytetrack", SimpleNamespace(
        GatedSTrack=SimpleNamespace(r_scale_log=[])))
    fake_inputs(monkeypatch, mot17_io, "mot17", tmp_path, reads)
    fake_inputs(monkeypatch, mot20_io, "mot20", tmp_path, reads)
    control = load_script(monkeypatch, "control_botsort_identity_cmc")
    main = load_script(monkeypatch, "main_botsort")
    monkeypatch.setattr(main, "make_cmc", object)
    monkeypatch.setattr(main, "make_vanilla", Tracker)
    monkeypatch.setattr(control, "_make_vanilla", Tracker)
    script = main if ecc else control
    suffix = "_cmc" if ecc else ""

    for dataset, args in [("mot17", []), ("mot20", ["--dataset", "mot20"]),
                          ("mot17", ["--tag", "again"])]:
        signals.clear()
        reads.clear()
        monkeypatch.setattr(sys, "argv", [script.__file__, "--seqs", "shared", "--lambdas", "3", *args])
        script.main()
        for module in (main, control):
            assert not hasattr(module, "io") and not hasattr(module, "DET_TAG")
        assert {tag for tag, _ in reads} == {dataset}
        assert reads.count((dataset, "loose")) == 1
        expected = [[np.sqrt(0.5), 0], [0.8, 0.64]] if dataset == "mot17" else np.zeros((2, 2))
        np.testing.assert_allclose(signals, [expected, expected])

        tag = f"main_botsort_{dataset}" if ecc else f"control_botsort_identity_cmc_{dataset}_owned"
        folder = tmp_path / ("again" if "--tag" in args else tag)
        data = json.loads((folder / "stability.json").read_text(encoding="utf-8"))
        cfg, variants = data["config"], data["variants"]
        assert cfg["dataset"] == cfg["detections"] == dataset
        assert cfg["cmc"] == ("boxmot ecc (real images)" if ecc else "identity(no image)")
        assert cfg["protocol"] == "half-val" and cfg["iou_thr"] == 0.5
        assert variants["base" + suffix]["byte_identical_to_vanilla" + suffix]
        assert variants["tri1" + suffix]["kwargs"] == dict(disp_gain=6.4, ovl_gain=1.0, r_gain=2.2)
        assert variants[f"tri1{suffix}_l3"]["kwargs"]["disp_gain"] == 3


def test_ocsort_sweep_keeps_references_and_signals_local(tmp_path, monkeypatch, capsys):
    reads, overlaps = [], []

    class Tracker:
        def __init__(self, **kwargs):
            assert kwargs["output_mode"] == "kf"

        def set_dispersion(self, values):
            pass

        def set_overlap(self, values):
            overlaps.append(values.tolist())

        def update(self, dets, image):
            return [[*dets[0, :4], 1, dets[0, 4], 0, 0]]

    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "glidemot.gated_ocsort", SimpleNamespace(GatedOcSort=Tracker))
    monkeypatch.setitem(sys.modules, "glidemot.gated_bytetrack", SimpleNamespace(
        GatedSTrack=SimpleNamespace(r_scale_log=[1.])))
    fake_inputs(monkeypatch, mot17_io, "mot17", tmp_path, reads)
    fake_inputs(monkeypatch, mot20_io, "mot20", tmp_path, reads)
    entry = load_script(monkeypatch, "main_ocsort")
    for ds in ("mot17", "mot20"):
        monkeypatch.setattr(sys, "argv", [entry.__file__, "--dataset", ds, "--seqs", "shared",
                                          "--lambdas", "3", "--only", "base_kfout,tri1_kfout"])
        entry.main()
        assert "diag(1, 1, 10, 10)" in capsys.readouterr().out
        assert "tri1_kfout_l3" not in entry.REF_OF
        data = json.loads((tmp_path / f"main_ocsort_{ds}_owned/stability.json").read_bytes())
        assert data["config"]["detections"] == ds
        assert data["variants"]["tri1_kfout_l3"]["ref"] == "base_kfout"
    np.testing.assert_allclose(overlaps, [[0.8, 0.64]] * 2 + [[0., 0.]] * 2)
