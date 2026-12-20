"""Validate the tracks and run metadata used by the paper's evaluation scripts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


CACHE_COUNTS = {"mot17": 7, "mot20": 4, "dancetrack": 25}


def check_detections(manifest: Path, root: Path, dataset: str | None = None) -> int:
    """Compare the selected paper predictions with the repository's fixed checksums."""
    entries = {}
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"([0-9a-f]{64})  ([a-z0-9]+)/([A-Za-z0-9_-]+\.npz)", line)
        if not match or match[2] not in CACHE_COUNTS or (match[2], match[3]) in entries:
            raise ValueError(f"Invalid or duplicate entry at {manifest}:{number}")
        entries[match[2], match[3]] = match[1]

    counts = {name: sum(tag == name for tag, _ in entries) for name in CACHE_COUNTS}
    if counts != CACHE_COUNTS:
        raise ValueError(f"Incomplete or unexpected cache list in {manifest}: {counts}")
    if dataset is not None and dataset not in CACHE_COUNTS:
        raise ValueError(f"Unknown dataset: {dataset}")

    errors = []
    checked = 0
    for (tag, name), expected in entries.items():
        if dataset is not None and dataset != tag:
            continue
        path = root / tag / name
        digest = hashlib.sha256()
        try:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except FileNotFoundError:
            errors.append(f"Missing: {path}")
        else:
            if digest.hexdigest() != expected:
                errors.append(f"SHA-256 mismatch: {path}")
        checked += 1
    if errors:
        errors.append("Check GLIDEMOT_DET_ROOT and docs/REPRODUCING.md#detections.")
        raise ValueError("\n".join(errors))
    return checked


def require_tracks(folder: Path, seqs) -> None:
    """Fail before expensive work if an input is missing or empty."""
    for seq in seqs:
        path = folder / f"{seq}.txt"
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty track file: {path}. See docs/REPRODUCING.md#order-of-runs.")


def prior_variants(run_dir: Path, seqs, iou_thr: float, **settings) -> dict:
    """Only resume runs on the same sequences and with the same matching threshold."""
    requested = set(seqs)
    if not requested or len(requested) != len(seqs):
        raise ValueError("Specify a nonempty list of distinct sequences.")
    advice = f"Use a fresh --tag or GLIDEMOT_RUNS_ROOT for {run_dir.name}."
    path = run_dir / "stability.json"
    previous = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cfg, previous = data["config"], data["variants"]
            if not isinstance(previous, dict) or not isinstance(cfg["seqs"], list):
                raise TypeError
            match = (len(cfg["seqs"]) == len(seqs) and set(cfg["seqs"]) == requested
                     and cfg["iou_thr"] == iou_thr
                     and all(cfg.get(key) == val for key, val in settings.items()))
            for row in previous.values():
                if (not isinstance(row, dict) or set(row["per_seq"]) != requested
                        or not isinstance(row["overall"]["RJ_mean"], (int, float))):
                    raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid run metadata in {path}. {advice}") from exc
        if not match:
            raise ValueError(f"Sequence, IoU or experiment mismatch in {path}. {advice}")
    for track in run_dir.glob("*/*.txt"):
        if not track.parent.name.startswith("_") and track.stem not in requested:
            raise ValueError(f"Unexpected track file {track}. {advice}")
    return previous


def reusable_tracks(run_dir: Path, name: str, variants: dict, seqs, reference=None) -> bool:
    """Recheck cached outputs, including old self-check failures, against today's inputs."""
    if name not in variants:
        return False
    for seq in seqs:
        path = run_dir / name / f"{seq}.txt"
        if not path.is_file() or not path.stat().st_size:
            return False
        if reference is not None and path.read_bytes() != (reference / path.name).read_bytes():
            return False
    return True


def validate_score_inputs(run_dir: Path, variants, seqs) -> None:
    """Check all variants against the run manifest, including extracted tracks without a manifest."""
    path = run_dir / "stability.json"
    if path.is_file():
        cfg = json.loads(path.read_text(encoding="utf-8"))["config"]
        if "seqs" in cfg and set(cfg["seqs"]) != set(seqs):
            raise ValueError(f"Track files disagree with the sequences in {path}. Check --tag and --variants.")
    for variant in variants:
        require_tracks(run_dir / variant, seqs)


def matching_base_rj(variants, seqs, iou_thr, full_seqs, paper_rj):
    """The fixed paper baseline only applies to the original split and IoU setting."""
    if "base" in variants:
        value = variants["base"]["overall"]["RJ_mean"]
    elif set(seqs) == set(full_seqs) and iou_thr == 0.5:
        value = paper_rj
    else:
        raise ValueError("Include base in --only for this sequence selection or IoU threshold.")
    if not 0 < value < float("inf"):
        raise ValueError("RJ reduction needs a positive, finite baseline RJ.")
    return value
