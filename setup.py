"""Install the glidemot package:

    pip install .               # the tracker, paper configuration and pinned dependencies
    pip install -e ".[test]"    # editable checkout for experiments and tests

Only the glidemot/ package is installed. The scripts in analysis/, experiments/
and tools/ are run from the repository root (see README).
"""
from pathlib import Path

from setuptools import find_packages, setup

HERE = Path(__file__).resolve().parent


def read_requirements(path="requirements.txt"):
    """Read requirements.txt, dropping comments (whole-line and inline) and pip options."""
    reqs = []
    for line in (HERE / path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            reqs.append(line)
    return reqs


requirements = read_requirements()
install_requires = [r for r in requirements if not r.startswith("pytest")]
tests_require = [r for r in requirements if r.startswith("pytest")]

setup(
    name="glidemot",
    version="1.0.0",
    description=("GlideMOT: selective measurement-noise scaling for steadier "
                 "Kalman outputs in multi-object tracking"),
    long_description=(HERE / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="Jinpeng Zhang, Nanlin Kuang, Quan Liang",
    url="https://github.com/Turan-da/GlideMOT",
    license="AGPL-3.0-only",
    license_files=["LICENSE", "NOTICE", "THIRD_PARTY_LICENSES/YOLOX-APACHE-2.0.txt"],
    # Install the checkout's YAML inside the package without maintaining a second copy.
    packages=find_packages(include=["glidemot", "glidemot.*"]) + ["glidemot.configs"],
    package_dir={"glidemot.configs": "configs"},
    package_data={"glidemot.configs": ["glidemot_paper.yaml"]},
    python_requires=">=3.10,<3.12",
    install_requires=install_requires,
    extras_require={"test": tests_require},
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
)
