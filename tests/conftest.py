import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

# When running from a source checkout that has not been installed, make the
# package importable.  When an installed wheel/editable package is already on
# the path, keep that version so cibuildwheel and post-install tests exercise
# the installed extension modules rather than the source tree.
try:
    import warp_finufft  # noqa: F401
except ModuleNotFoundError:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
