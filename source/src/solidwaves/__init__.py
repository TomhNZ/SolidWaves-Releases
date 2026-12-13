"""SolidWaves."""
from functools import lru_cache
from pathlib import Path

__version__ = "0.1.0b1"
DISPLAY_VERSION = "0.1 beta"
BUILD_FILE = Path(__file__).with_name("_build.txt")   # written by CI into the portable build, never committed


@lru_cache(maxsize=None)
def build_id(path: str | None = None) -> str:
    """The build the program is: "test-a1b2c3d" for a VM test build, "build-a1b2c3d" for a public one, from the
    file the portable Windows job writes into the bundle (.github/workflows/ci.yml). "dev" run from source, without it.
    The user, 7.12: the VM ran an older build unknowingly, both zips named the same, About read "0.1 beta" for both."""
    try:
        text = Path(path or BUILD_FILE).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return "dev"
    return text.split()[0] if text else "dev"


def version_text(path: str | None = None) -> str:
    """'0.1 beta · test-a1b2c3d': the version and the build, as Help > About and the window title give them."""
    return f"{DISPLAY_VERSION} · {build_id(path)}"
