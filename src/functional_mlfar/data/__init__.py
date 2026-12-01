"""Data ingestion, validation and functional curve construction."""

from functional_mlfar.data.curves import build_curves
from functional_mlfar.data.ingest import read_panel
from functional_mlfar.data.validate import validate_panel

__all__ = ["build_curves", "read_panel", "validate_panel"]
