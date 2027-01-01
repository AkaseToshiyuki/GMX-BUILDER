"""GMXBUILDER - Build GROMACS molecular dynamics simulation systems."""

import sys

from gmxbuilder.__version__ import VERSION, __version__  # noqa: F401

if sys.version_info < (3, 13):  # noqa: UP036 - Direct source use bypasses Requires-Python.
    raise RuntimeError("GMXBUILDER requires Python 3.13 or newer")
