"""Locate the shared libraries shipped by the cuEquivariance and CUDA wheels."""

import os
import sys
import sysconfig
from pathlib import Path


def configure_libraries():
    """Set the dynamic loader path before initializing the GPU backend."""
    root = Path(sysconfig.get_paths()["purelib"])
    paths = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    libraries = (root / "cuequivariance_ops/lib", root / "nvidia/cu13/lib")
    missing = [str(p) for p in libraries if p.is_dir() and str(p) not in paths]
    if missing:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            [*missing, *filter(None, paths)]
        )
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
