"""Run one GlideMOT benchmark from the repository root."""
import argparse
from pathlib import Path
import subprocess
import sys


DRIVERS = {
    "mot17": ("main_bytetrack_mot17.py", "ByteTrack on MOT17 half-val, including ablations"),
    "mot20": ("main_bytetrack_mot20.py", "ByteTrack and PAKF on MOT20 half-val"),
    "dancetrack": ("main_bytetrack_dancetrack.py", "ByteTrack and PAKF on the full validation split"),
    "botsort": ("main_botsort.py", "BoT-SORT with ECC on MOT17 or MOT20"),
    "ocsort": ("main_ocsort.py", "OC-SORT on MOT17 or MOT20, both output modes"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m experiments", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="  check        Verify cached paper detections without running a tracker\n"
        + "\n".join(f"  {name:12} {note}" for name, (_, note) in DRIVERS.items()),
    )
    parser.add_argument("run", choices=["check", *DRIVERS])
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Pass --help after a run name for its options.")
    args = parser.parse_args(argv)
    if args.run == "check":
        from glidemot.paths import DET_ROOT, REPO_ROOT
        from glidemot.run_inputs import CACHE_COUNTS, check_detections

        check = argparse.ArgumentParser(
            prog=f"{parser.prog} check", description=check_detections.__doc__,
            epilog="Set GLIDEMOT_DET_ROOT to the parent of the extracted dataset folders. "
                   "For MOT17 alone, use --dataset mot17.",
        )
        check.add_argument("--dataset", choices=CACHE_COUNTS, help="Only verify one benchmark (default: all).")
        dataset = check.parse_args(args.options).dataset
        try:
            count = check_detections(REPO_ROOT / "detections" / "SHA256SUMS", DET_ROOT, dataset)
        except (OSError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"Verified {count} paper detection files in {DET_ROOT}.")
        return 0
    driver = Path(__file__).resolve().parent / DRIVERS[args.run][0]
    return subprocess.call([sys.executable, "-B", str(driver), *args.options])


if __name__ == "__main__":
    sys.exit(main())
