"""Finds silent bugs in model training, by running the same training twice in two ways that should give the same result."""
from .checks import check
from .optimizer import check_optimizer
from .report import Report, Result

__all__ = ["check", "check_optimizer", "Report", "Result"]
__version__ = "0.1.0"
