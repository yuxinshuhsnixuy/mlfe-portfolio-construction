"""Check the locked reproduction environment and show where packages load from."""

import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import site
import sys


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PYTHON = (3, 12, 8)
IMPORTS = ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "joblib", "matplotlib", "threadpoolctl")


def main():
    versions = {}
    for line in (ROOT / "requirements-reproduction.lock").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        package, expected = line.split("==", 1)
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise SystemExit(f"{package} version mismatch: expected {expected}, found {actual}")
        versions[package] = actual
    if sys.implementation.name != "cpython" or sys.version_info[:3] != REFERENCE_PYTHON:
        raise SystemExit(f"Expected CPython 3.12.8, found {platform.python_implementation()} {platform.python_version()}")
    if sys.prefix == sys.base_prefix or site.ENABLE_USER_SITE:
        raise SystemExit("Use a fresh virtual environment with its user site disabled.")
    prefix = Path(sys.prefix).resolve()
    locations = {}
    for name in IMPORTS:
        location = Path(importlib.import_module(name).__file__).resolve()
        if not location.is_relative_to(prefix):
            raise SystemExit(f"{name} loaded outside the virtual environment: {location}")
        locations[name] = str(location)
    print(json.dumps({
        "python": platform.python_version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "venv": str(prefix),
        "locked_packages": versions,
        "imports": locations,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
