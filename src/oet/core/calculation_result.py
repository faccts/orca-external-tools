from dataclasses import dataclass, field
from math import isfinite

from oet.core.calculation_data import CalculationData


@dataclass
class CalculationResult:
    """
    Results of a calculation.

    Attributes
    ----------
    energy: float
        Electronic energy in Hartree
    gradient: list[float]
        Gradient in Hartree/Bohr, leave empty if dograd=False
    hessian: list[float]
        Flattened row-major Hessian in Hartree/Bohr^2, leave empty if dohess=False
    """

    energy: float
    gradient: list[float] = field(default_factory=list)
    hessian: list[float] = field(default_factory=list)

    def validate(self, calc_data: CalculationData) -> None:
        """
        Check whether all necessary results were created and the dimensions and numerical validity.

        Parameters
        ----------
        calc_data: CalculationData
            The calculation data.

        Raises
        ------
        ValueError
            If the results are falsy.
        """
        ndim = 3 * calc_data.natoms

        if calc_data.dograd and len(self.gradient) != ndim:
            raise RuntimeError(
                f"The calculated gradient entries {len(self.gradient)} does not match the "
                f"expected length {ndim}."
            )
        if calc_data.dohess and len(self.hessian) != ndim * ndim:
            raise RuntimeError(
                f"The calculated Hessian entries {len(self.hessian)} does not match the "
                f"expected length {ndim * ndim}."
            )

        if not isfinite(self.energy):
            raise ValueError("Non-finite energy.")

        if not all(map(isfinite, self.gradient)):
            raise ValueError("Non-finite gradient.")

        if not all(map(isfinite, self.hessian)):
            raise ValueError("Non-finite Hessian.")
