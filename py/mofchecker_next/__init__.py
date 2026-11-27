"""mofchecker-next: fast, fault-tolerant MOF diagnostics with a drop-in MOFChecker API."""

from importlib.metadata import PackageNotFoundError, version

from mofchecker_next.core import DESCRIPTORS, MOFChecker
from mofchecker_next.profiles import DEFAULT_MODE, MODES

try:
    __version__ = version("mofchecker-next")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = ["DEFAULT_MODE", "DESCRIPTORS", "MODES", "MOFChecker", "__version__"]
