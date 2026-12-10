import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    __version__ = version("oet")
except PackageNotFoundError:
    __version__ = "unknown"
finally:
    del version

# Project root directory
ROOT_DIR = Path(__file__).resolve().parent

# Assets (model/parameter files, etc.).
# Defaults to the installation directory, can be changed via the environment variable
# OET_ASSETS_DIR, e.g. if the installation directory is not writable.
ASSETS_DIR = Path(os.environ.get("OET_ASSETS_DIR") or ROOT_DIR / "assets").expanduser()
