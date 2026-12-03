"""
Base class for any type of energy/gradient/Hessian correction.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from oet.core.calculation_data import CalculationData
    from oet.core.calculation_result import CalculationResult


class BaseCorrection(ABC):
    """Base class for additive energy corrections."""

    @classmethod
    @abstractmethod
    def extend_parser(cls, parser: ArgumentParser) -> None:
        """Add correction-specific CLI arguments."""

    @classmethod
    @abstractmethod
    def is_enabled(cls, args_parsed: Namespace) -> bool:
        """Return whether this correction was requested."""

    def validate(
        self,
        calc_data: CalculationData,
        args_parsed: Namespace,
    ) -> None:
        """Check compatibility with the requested calculation."""

    @abstractmethod
    def compute_correction(
        self,
        calc_data: CalculationData,
        args_parsed: Namespace,
    ) -> CalculationResult:
        """Compute additive energy and derivative contributions."""
