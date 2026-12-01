"""Functional smoothing and dimension reduction."""

from functional_mlfar.functional.fpca import WeightedFPCA
from functional_mlfar.functional.smoothing import smooth_curves

__all__ = ["WeightedFPCA", "smooth_curves"]
