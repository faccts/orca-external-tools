"""
Auxiliary functions for the correction functionality.
"""

from oet.core.calculation_data import CalculationData
from oet.core.calculation_result import CalculationResult


def combine_results(
    minuend_results: CalculationResult,
    subtrahend_results: CalculationResult,
    calc_data: CalculationData,
) -> CalculationResult:
    """
    Return minuend - subtrahend.

    Parameters
    ----------
    minuend_results: CalculationResult
        The calculation results of the first calculation.
    subtrahend_results: CalculationResult
        The calculation results of the second calculation.
    calc_data: CalculationData
        The calculation data.

    Returns
    -------
    CalculationData
        The calculation data with subtracted values.
    """

    # Sanity checks.
    minuend_results.validate(calc_data)
    subtrahend_results.validate(calc_data)

    # Energy
    energy = minuend_results.energy - subtrahend_results.energy
    # Gradient
    gradient = (
        [a - b for a, b in zip(minuend_results.gradient, subtrahend_results.gradient, strict=True)]
        if calc_data.dograd
        else []
    )
    # Hessian
    hessian = (
        [a - b for a, b in zip(minuend_results.hessian, subtrahend_results.hessian, strict=True)]
        if calc_data.dohess
        else []
    )

    return CalculationResult(energy=energy, gradient=gradient, hessian=hessian)
