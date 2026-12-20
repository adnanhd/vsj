"""Shared typing aliases for the vsj package.

Kept deliberately small. ``NDArray`` is the project-wide spelling for an
untyped-dtype numpy array; it expands to ``numpy.ndarray[Any, numpy.dtype[Any]]``
so that ``mypy --strict`` is satisfied without committing every signature to a
concrete dtype.
"""

from __future__ import annotations

from typing import Any

import numpy.typing as npt

#: A numpy array of unspecified dtype. Use in annotations where the dtype is not
#: tracked; prefer ``npt.NDArray[np.float64]`` directly when it genuinely matters.
NDArray = npt.NDArray[Any]

__all__ = ["NDArray"]
