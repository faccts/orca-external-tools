"""
Optional xTB implicit-solvation correction for ORCA external-tool calculators.

Computes GFNn-xTB solvent-minus-gas energies, gradients, and Hessians corrections.
"""

from __future__ import annotations

from argparse import ArgumentParser, Namespace

from oet.core.calculation_data import CalculationData
from oet.core.calculation_result import CalculationResult
from oet.correction.base_correction import BaseCorrection
from oet.correction.misc import combine_results


class XtbSolvationCorrection(BaseCorrection):
    """
    Correction calculator for XTB solvation calculations.
    """

    @classmethod
    def extend_parser(cls, parser: ArgumentParser) -> None:
        """xtb solvation specific parameters, `--xtb-solvent` enables the correction."""
        group = parser.add_argument_group("xTB solvation correction")
        group.add_argument(
            "--xtb-solvent",
            default=None,
            dest="xtb_solvent",
            help="Solvent name (e.g. water, thf). Enables xTB solvation correction. "
                 "The solvent name must match the solvents accepted by the xtb program.",
        )
        group.add_argument(
            "--xtb-solvation-model",
            choices=("alpb", "gbsa", "cosmo"),
            dest="xtb_solvation_model",
            default="cosmo",
            help="Implicit-solvent model (default: cosmo).",
        )
        group.add_argument(
            "--xtb-solvation-method",
            type=str,
            choices=("gfn2", "gfn1", "gfnff"),
            dest="xtb_solvation_method",
            default="gfn2",
            help="Method to compute the solvation contributions.",
        )
        group.add_argument(
            "--xtb-solvation-exe",
            default=None,
            dest="xtb_solvation_executable",
            help="Path or executable name (default: search for xtb).",
        )

    @classmethod
    def is_enabled(cls, args_parsed: Namespace) -> bool:
        """
        Whether the solvation correction is currently enabled or not.
        It is enabled if the solvent for the correction was set.

        Parameters
        ----------
        args_parsed: Namespace
            The parsed arguments

        Returns
        -------
        bool
            Whether the solvation correction is currently enabled or not.
        """
        solvent = getattr(args_parsed, "xtb_solvent", None)
        return bool(solvent and solvent.lower() != "gas")

    def validate(
        self,
        calc_data: CalculationData,
        args_parsed: Namespace,
    ) -> None:
        """
        Cross-checks that the current calculation supports the xtb-based solvation correction.

        Parameters
        ----------
        calc_data: CalculationData
            The current calculation data.
        args_parsed: Namespace
            The parsed arguments.
        """

        # xtb solvation correction is not compatible with point charges
        if calc_data.pointcharges is not None:
            raise NotImplementedError(
                "xTB solvation correction with ORCA point-charge embedding is not "
                "implemented. Refusing to mix embedded and unembedded energies."
            )

    def compute_correction(
        self, calc_data: CalculationData, args_parsed: Namespace
    ) -> CalculationResult:
        """
        Return solvent-minus-gas energy (Eh), gradient (Eh/Bohr), and Hessian (Hartree/Bohr^2) if requested.

        Both xTB calculations use the same molecule and GFN level.

        Parameters
        ----------
        calc_data: CalculationData
            The calculation data.
        args_parsed: Namespace
            The parsed arguments with solvation settings.

        Returns
        -------
        CalculationResult
            A results return type with the corrections.
        """

        # Import and initialize a new xtb calculator.
        # Do the import lazily to avoid circular dependencies.
        from oet.calculator.xtb import XtbCalc

        xtb_calc = XtbCalc()

        # Add the solvation options to the `args_not_parsed`. They will be passed to the xtb program without further verification.
        solv_specific_args: list[str] = []
        # Method to use
        if args_parsed.xtb_solvation_method:
            solv_specific_args.append(f"--{args_parsed.xtb_solvation_method}")

        # Calculation in gas phase
        # Create the calculation data with modified path and base names.
        calc_data_gas = calc_data.create_copy_for_subcalculations(suffix="xtb_gas")
        # Try to set the default program names first (is usually done when initializing `CalculationData`).
        calc_data_gas.set_program_path(xtb_calc.PROGRAM_NAMES)
        # Perform the calculation.
        print("Running xtb gas-phase calculation for solvation correction.")
        try:
            gas_results = xtb_calc.calc(
                calc_data=calc_data_gas,
                args_parsed=Namespace(prog=args_parsed.xtb_solvation_executable),
                args_not_parsed=solv_specific_args,
            )
        except RuntimeError as e:
            raise RuntimeError(f"xtb gas calculation for solvation correction failed: {e}")

        # Calculation in solvent.
        # Create the calculation data with modified path and base names.
        calc_data_solv = calc_data.create_copy_for_subcalculations(suffix="xtb_solvent")
        # Try to set the default program names first (is usually done when initializing `CalculationData`).
        calc_data_solv.set_program_path(xtb_calc.PROGRAM_NAMES)
        # Add the solvent model
        solv_specific_args.extend([f"--{args_parsed.xtb_solvation_model}", args_parsed.xtb_solvent])
        # Perform the calculation.
        print("Running xtb solvation calculation for solvation correction.")
        try:
            solvent_results = xtb_calc.calc(
                calc_data=calc_data_solv,
                args_parsed=Namespace(prog=args_parsed.xtb_solvation_executable),
                args_not_parsed=solv_specific_args,
            )
        except RuntimeError as e:
            raise RuntimeError("xtb gas calculation for solvation correction failed.") from e
        # Compute delta G_solv
        correction_results = combine_results(solvent_results, gas_results, calc_data)
        print(f"xTB solvation energy correction: {correction_results.energy:+.12f} Eh")
        return correction_results
