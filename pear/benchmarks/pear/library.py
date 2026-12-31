"""Puts the repository root, where the vsj library is, on the import path."""
import sys
from pathlib import Path

_REPO = str(Path(__file__).resolve().parents[3])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from vsj.layers.vsj.params.projector import set_schur_method  # noqa: E402

set_schur_method("inverse")  # as in the runs of the paper
