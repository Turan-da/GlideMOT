"""MOT half-val inputs for OC-SORT and both BoT-SORT camera models."""
from glidemot import baseline_proxies as bp
from glidemot import dispersion as dsp
from glidemot import mot17_io, mot20_io
from . import CLUSTER_MODE


DATASETS = {
    "mot17": dict(io=mot17_io, seqs=mot17_io.FRCNN_TRAIN_SEQS, det_tag="mot17"),
    "mot20": dict(io=mot20_io, seqs=mot20_io.TRAIN_SEQS, det_tag="mot20"),
}


def sequence_signals(cfg, seq, main, kwargs, proxy, cache):
    """Share signals across variants of one run, aligned with its main detections."""
    io, tag = cfg["io"], cfg["det_tag"]
    dispersion = overlap = None
    if kwargs.get("disp_gain", 0):
        key = (tag, seq, "dispersion")
        if key not in cache:
            loose = io.load_yolox_detections(seq, tag=tag, variant="loose",
                                             frame_range=io.half_val_range(seq))
            cache[key] = dsp.sequence_dispersion(
                {f: v[:, :5] for f, v in main.items()},
                {f: v[:, :5] for f, v in loose.items()}, mode=CLUSTER_MODE)
        dispersion = cache[key]
    if proxy:
        key = (tag, seq, "overlap", proxy)
        if key not in cache:
            cache[key] = {f: bp.frame_proxy(v, proxy) for f, v in main.items()}
        overlap = cache[key]
    return dispersion, overlap
