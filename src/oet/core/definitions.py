"""
Classes for setting up global definitions.
"""

from enum import StrEnum

# Length conversion factors ([Value in Bohr] * factor = [Value in unit])
LENGTH_CONVERSION = {"Ang": 0.529177210903}
# Energy conversion factors ([Value in Hartree] * factor = [Value in unit])
ENERGY_CONVERSION = {
    "eV": 27.21138625,
    "kcal/mol": 627.509,
    "J": 4.3597447222071e-18,
}


class Feature(StrEnum):
    """
    Features a calculator can support. BaseCalc.run() checks them against the ORCA request
    before calc() is called.

    Outputs the calculator produces:
    ENERGY:
        Total energy.
    GRADIENT:
        Nuclear gradient.
    HESSIAN:
        Nuclear Hessian.

    Inputs the calculator accepts:
    POINT_CHARGES:
        Point charges from ORCA (not supported by default).
        CalculationData.pointcharges holds the path to the point charge file;
        read it with oet.core.misc.read_point_charges.
        If supported, the calculator must include the point charges in the energy and gradient
        and, if a gradient is requested, return the gradient on the point charges as
        CalculationResult.pcgrad, so that both .engrad and .pcgrad files can be written correctly.
        If a point charge file is given to a calculator that doesn't support it,
        BaseCalc.run() aborts before calc() is ever called.
        Note: ORCA currently doesn't support point charges together with a Hessian,
        so the two are mutually exclusive in practice. This is not enforced here.
    """

    ENERGY = "energy"
    GRADIENT = "gradient"
    HESSIAN = "hessian"
    POINT_CHARGES = "point_charges"
