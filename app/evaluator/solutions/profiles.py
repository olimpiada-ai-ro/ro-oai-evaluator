"""The runtime profiles a package's solutions may ask for.

A profile is a promise to problem authors: a versioned name for an interpreter and a fixed
set of packages. When the packages in the image change in a way that can change results,
add a new version instead of changing what an old one means.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from importlib import metadata

#: The packages whose versions are reported with every run.
REPORTED_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "torch",
    "transformers",
    "pillow",
    "opencv-python-headless",
)


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    kind: str


RUNTIME_PROFILES = {
    profile.name: profile
    for profile in (
        RuntimeProfile(name="python-ml-v1", kind="python"),
        RuntimeProfile(name="python-ml-bash-v1", kind="bash"),
    )
}


def describe_runtime(profile: RuntimeProfile) -> dict[str, object]:
    """The versions a solution really ran with, for the validation report."""

    packages = {}
    for name in REPORTED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return {
        "profile": profile.name,
        "python": platform.python_version(),
        "packages": packages,
    }
