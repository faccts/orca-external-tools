"""Integration tests for the xTB solvation correction."""

import importlib
import os
import shutil
import unittest
from collections.abc import Callable
from pathlib import Path
from unittest import TestCase

from oet.core.base_calc import CALCULATOR_CLASSES
from oet.core.calculation_result import CalculationResult
from oet.core.definitions import Property
from oet.core.test_utilities import (
    OH,
    get_filenames,
    read_hess_file,
    read_result_file,
    run_wrapper,
    write_input_file,
    write_xyz_file,
)

# Reference xTB solvation correction for WATER:
# GFN2-xTB, COSMO, water, charge=-1, multiplicity=1.

XTB_SOLVATION_ENERGY_OH_MINUS = -0.14427426227

XTB_SOLVATION_GRADIENT_OH_MINUS = [
    -8.040075246890e-04,
    -3.6997158828993e-03,
    -5.889156743159e-04,
    8.040075246890e-04,
    3.6997158828993e-03,
    5.889156743159e-04,
]

XTB_SOLVATION_HESSIAN_OH_MINUS = [
    0.0062886734,
    0.0002237671,
    -0.0009332644,
    -0.0062886734,
    -0.0002237671,
    0.0009332644,
    0.0002237671,
    0.0060573413,
    0.0019715562,
    -0.0002237671,
    -0.0060573413,
    -0.0019715561,
    -0.0009332644,
    0.0019715562,
    0.0029068233,
    0.0009332644,
    -0.0019715562,
    -0.0029068233,
    -0.0062886734,
    -0.0002237671,
    0.0009332644,
    0.0062886733,
    0.0002237671,
    -0.0009332644,
    -0.0002237671,
    -0.0060573413,
    -0.0019715562,
    0.0002237671,
    0.0060573413,
    0.0019715561,
    0.0009332644,
    -0.0019715561,
    -0.0029068233,
    -0.0009332644,
    0.0019715561,
    0.0029068233,
]


def run_calculator(
    inputfile: str,
    output_file: str,
    args: list[str] | None = None,
) -> None:
    """
    Run the calculator selected by the test runner.

    Parameters
    ----------
    inputfile: str
        The input file of the calculation.
    output_file: str
        The output file of the calculation.
    args: list[str] | None, default: None
        Optional arguments to be passed to the calculator.

    """

    # Determine target to run
    target = os.environ["OET_TEST_TARGET"]
    # Get the executable
    executable = shutil.which(f"oet_{target}")

    if executable is None:
        raise RuntimeError(f"The 'oet_{target}' script was not found in PATH.")

    arguments = list(args or [])

    # Run the wrapper
    run_wrapper(
        inputfile=inputfile,
        script_path=Path(executable),
        outfile=output_file,
        args=arguments,
        timeout=120,
    )


def check_xtb_solvation(
    test: TestCase,
    run_calc: Callable[..., None],
    basename: str,
    properties: frozenset[Property],
) -> None:
    """
    Test the xTB solvation contribution to energy and derivatives.

    Perform calculations with and without solvation and compare their difference to the reference xTB solvation
    contribution.

    Parameters
    ----------
    test: TestCase
        Test instance used for assertions.
    run_calc: Callable
        Function executing the calculator.
        Must accept inputfile, output_file and args.
    basename: str
        Base name used for the test files.
    properties: frozenset[Property]
        Properties to calculate and test.
        The energy is always tested.
    """

    results: dict[str, CalculationResult] = {}

    for phase in ("gas", "solvent"):
        xyz_file, input_file, engrad_out, output_file = get_filenames(f"{basename}_{phase}")

        # Write the input
        write_xyz_file(xyz_file, OH)
        write_input_file(
            filename=input_file,
            xyz_filename=xyz_file,
            charge=-1,
            multiplicity=1,
            ncores=2,
            do_gradient=int(Property.GRADIENT in properties),
            do_hessian=int(Property.HESSIAN in properties),
        )

        # Add additional arguments when performing the calculation with a solvent model.
        args = (
            [
                "--xtb-solvent",
                "water",
                "--xtb-solvation-method",
                "gfn2",
                "--xtb-solvation-model",
                "cosmo",
            ]
            if phase == "solvent"
            else []
        )

        # Run the calculation.
        run_calc(
            input_file,
            output_file,
            args=args,
        )

        # Read and check the results
        num_atoms, energy, gradient = read_result_file(engrad_out)
        test.assertEqual(num_atoms, 2)
        ndim = 3 * num_atoms

        # Validate gradient dimensions.
        if Property.GRADIENT in properties:
            test.assertEqual(len(gradient), ndim)
        else:
            test.assertEqual(gradient, [])

        # Read and validate Hessian if requested.
        hessian = []

        if Property.HESSIAN in properties:
            hess_out = Path(engrad_out).with_suffix(".hess")
            hessian = read_hess_file(str(hess_out))
            test.assertEqual(len(hessian), ndim**2)

        results[phase] = CalculationResult(
            energy=energy,
            gradient=gradient,
            hessian=hessian,
        )

    gas = results["gas"]
    solvent = results["solvent"]

    # Check energy correction.
    test.assertAlmostEqual(
        solvent.energy - gas.energy,
        XTB_SOLVATION_ENERGY_OH_MINUS,
        delta=2e-7,
        msg="Incorrect xTB solvation energy correction.",
    )

    # Check gradient correction.
    if Property.GRADIENT in properties:
        for i, (solv, gas_phase, expected) in enumerate(
            zip(
                solvent.gradient,
                gas.gradient,
                XTB_SOLVATION_GRADIENT_OH_MINUS,
                strict=True,
            )
        ):
            test.assertAlmostEqual(
                solv - gas_phase,
                expected,
                delta=2e-7,
                msg=f"Incorrect solvation gradient at index {i}.",
            )

    # Check Hessian correction.
    if Property.HESSIAN in properties:
        for i, (solv, gas_phase, expected) in enumerate(
            zip(
                solvent.hessian,
                gas.hessian,
                XTB_SOLVATION_HESSIAN_OH_MINUS,
                strict=True,
            )
        ):
            test.assertAlmostEqual(
                solv - gas_phase,
                expected,
                delta=2e-5,
                msg=f"Incorrect solvation Hessian at index {i}.",
            )


def check_xtb_solvation_gradient(
    test: TestCase,
    run_calc: Callable[..., None],
    basename: str,
) -> None:
    """
    Test the xTB solvation energy and gradient correction.

    Parameters
    ----------
    test: TestCase
        Test instance used for assertions.
    run_calc: Callable
        Function executing the calculator.
        Must accept inputfile, output_file and args.
    basename: str
        Base name used for the test files.
    """

    check_xtb_solvation(
        test,
        run_calc,
        basename,
        properties=frozenset({Property.ENERGY, Property.GRADIENT}),
    )


def check_xtb_solvation_hessian(
    test: TestCase,
    run_calc: Callable[..., None],
    basename: str,
) -> None:
    """
    Test the xTB solvation energy and Hessian correction.

    Parameters
    ----------
    test: TestCase
        Test instance used for assertions.
    run_calc: Callable
        Function executing the calculator.
        Must accept inputfile, output_file and args.
    basename: str
        Base name used for the test files.
    """

    check_xtb_solvation(
        test,
        run_calc,
        basename,
        properties=frozenset({Property.ENERGY, Property.HESSIAN}),
    )


class XtbSolvationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        """Determine which calculator is being tested and do the imports."""

        cls.target = os.environ["OET_TEST_TARGET"]

        module_name, class_name = CALCULATOR_CLASSES[cls.target]

        module = importlib.import_module(module_name)
        cls.calculator_cls = getattr(module, class_name)

    def test_solvation_gradient_oh_minus(self):
        """Test the energy/gradient correction for OH-."""
        check_xtb_solvation_gradient(
            test=self,
            run_calc=run_calculator,
            basename=f"H2O_{self.target}_solv_grad",
        )

    def test_solvation_hessian_oh_minus(self):
        """Test the energy/Hessian correction for OH-."""
        if Property.HESSIAN not in self.calculator_cls.DEFAULT_PROPERTIES:
            self.skipTest("Calculator does not support Hessians.")

        check_xtb_solvation_hessian(
            test=self,
            run_calc=run_calculator,
            basename=f"H2O_{self.target}_solv_hess",
        )


if __name__ == "__main__":
    unittest.main()
