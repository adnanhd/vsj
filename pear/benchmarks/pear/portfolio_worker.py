"""Failure guards shared by the portfolio worker."""

from __future__ import annotations
import math
from pathlib import Path
from benchmarks.pear import reproduce


class PortfolioFailure(BaseException):
    """Deliberately bypass native except Exception/RuntimeError fallbacks."""


def fatal_call(label, function, check=lambda value: None):
    def guarded(*args, **kwargs):
        try:
            result = function(*args, **kwargs)
            check(result)
            return result
        except Exception as error:
            raise PortfolioFailure(f"{label}: {type(error).__name__}: {error}") from error
    return guarded


def exception_trace(codes, on_return=lambda frame, result: None):
    """Trace only fallback-containing/observed frames, with line events OFF.

    In particular, raising here on the exception event prevents even constructor
    errors from reaching OracleSolver.forward's except Exception fallback.
    """
    def trace(frame, event, arg):
        watched = frame.f_code in codes or (
            frame.f_code.co_name == "solve_mvo_gurobi"
            and Path(frame.f_code.co_filename).is_relative_to(reproduce.UPSTREAM)
        )
        if not watched:
            return None
        frame.f_trace_lines = False
        if event == "exception":
            kind, error, _ = arg
            if issubclass(kind, Exception):
                raise PortfolioFailure(f"Native {frame.f_code.co_name} exception before fallback: {kind.__name__}: {error}") from error
        if event == "return" and arg is not None:
            on_return(frame, arg)
        return trace
    return trace


def finite_check(torch, np):
    def check(value):
        if isinstance(value, torch.Tensor):
            if not torch.isfinite(value).all().item():
                raise PortfolioFailure("Nonfinite tensor/result/gradient")
        elif isinstance(value, np.ndarray):
            if not np.isfinite(value).all():
                raise PortfolioFailure("Nonfinite array/result")
        elif isinstance(value, dict):
            for child in value.values():
                check(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                check(child)
        elif isinstance(value, (float, int, np.number)) and not math.isfinite(value):
            raise PortfolioFailure("Nonfinite scalar/result")
    return check
