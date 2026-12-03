"""
Classes with basic functionalities provided by the oet.
They set the framework for easy implementation of new methods.

Provides
--------
class: CalcResult
    Results of a calculation as returned by BaseCalc.calc.
class: CalculationData
    Holds data and settings related to a specific calculation: file names, coordinates, etc.
class: BaseCalc(ABC)
    Abstract base class for all calculators, which must be derived from it.
    Takes care of communication with ORCA and can be used in both standalone and server/client mode.
"""

import os
import sys
from abc import ABC, abstractmethod
from argparse import ArgumentError, ArgumentParser, Namespace
from collections.abc import Hashable, Sequence
from pathlib import Path

from oet import __version__ as version
from oet.core.calculation_data import CalculationData
from oet.core.calculation_result import CalculationResult
from oet.core.definitions import Correction, Property
from oet.core.misc import (
    check_path,
    print_filecontent,
    write_hess_output,
    write_output,
)
from oet.correction.base_correction import BaseCorrection
from oet.correction.correction_registry import CORRECTION_CLASSES

# Full list of all available calculator types.
# Add a new calculator here
# Used, e.g., by oet executable and server.py
CALCULATOR_CLASSES = {
    "aenet": ("oet.calculator.aenet", "AenetCalc"),
    "aimnet2": ("oet.calculator.aimnet2", "Aimnet2Calc"),
    "gxtb": ("oet.calculator.gxtb", "GxtbCalc"),
    "mace": ("oet.calculator.mace", "MaceCalc"),
    "mlatom": ("oet.calculator.mlatom", "MlatomCalc"),
    "mopac": ("oet.calculator.mopac", "MopacCalc"),
    "tblite": ("oet.calculator.tblite", "TbliteCalc"),
    "uma": ("oet.calculator.uma", "UmaCalc"),
    "xtb": ("oet.calculator.xtb", "XtbCalc"),
}


class BaseCalc(ABC):
    """
    Abstract base class with basic functionality.
    Wrapper classes should inherit.

    Things that must be overwritten:
    calc:
        Main routine for calculation. Receives relevant settings
        and should return an energy in Hartree, a gradient in
        Hartree/Bohr, and a Hessian in Hartree/Bohr^2. Gradient can be
        empty if dograd = False, Hessian can be empty if dohess = False.

    Things that might be overwritten:
    minimal_python_version:
        Minimal python version required, default: 3.10
    PROGRAM_NAMES:
        Names of executable that is searched for in PATH
    extend_parser:
        Here, the parser can be extended with individual arguments
        They are provided to the calc routine unpacked
    DEFAULT_PROPERTIES:
        The properties every calculator has per default.
        Can be overwritten by the calculators.
    """

    # Minimal Python version required;
    # Overwrite in wrapper if you require newer versions
    minimal_python_version: tuple[int, int] = (3, 10)

    # A list of supported corrections.
    # Should be extended by every correction that is allowed. Corrections can also be combined.
    SUPPORTED_CORRECTIONS: frozenset[Correction] = frozenset()

    # Whether a calculator allows the usage of unknown CLI arguments.
    # Some calculators, pass the unknown cli arguments to the external program without verification.
    allow_unknown_cli_arguments: bool = False

    # A set of properties that will per default be assumed to be supported by every calculator.
    # Will be used to initialize `self.available_properties`.
    DEFAULT_PROPERTIES = frozenset(
        {
            Property.ENERGY,
            Property.GRADIENT,
        }
    )

    def __init__(self) -> None:
        """
        Initialize object variables.
        """
        # The properties that are supported by a specific calculator.
        # Per default, energies and gradients are assumed to be supported.
        # Can be adjusted by adding/removing specific properties of the calculator instance.
        self.available_properties: set[Property] = set(self.DEFAULT_PROPERTIES)

    @property
    def PROGRAM_NAMES(self) -> list[str] | None:
        """List of executables to search for in Path."""
        return None

    @abstractmethod
    def calc(
        self,
        calc_data: CalculationData,
        args_parsed: Namespace,
        args_not_parsed: list[str],
    ) -> CalculationResult:
        """
        Main routing for calculating energy, gradient and Hessian.
        Gets information from input file and should return energy
        and optional gradient and Hessian.

        Parameters
        ----------
        calc_data: CalculationData
            Object with all information about the calculation
        args_parsed: Namespace
            All arguments parsed with options defined by the subclasses
        args_not_parsed: list[str]
            Additional arguments not parsed so far

        Returns
        -------
        CalcResult: energy in Hartree, and, if requested, gradient in Hartree/Bohr
            and flattened row-major Hessian in Hartree/Bohr^2
        """

    @classmethod
    def extend_parser_by_corrections(cls, parser: ArgumentParser) -> None:
        """
        Add CLI arguments for all supported corrections.

        Parameters
        ----------
        parser: ArgumentParser
            The parser to extend.
        """

        for name, correction_cls in CORRECTION_CLASSES.items():
            if name in cls.SUPPORTED_CORRECTIONS:
                correction_cls.extend_parser(parser)

    def run(
        self,
        inputfile: str,
        args_parsed: Namespace,
        args_not_parsed: Sequence[str] = (),
        directory: Path | str | None = None,
    ) -> None:
        """
        Main routine that computes energy and gradient based on inputfile

        Parameters
        ----------
        inputfile: str
            Name of the inputfile generated by ORCA
        args_parsed: Namespace
            Arguments already parsed
        args_not_parsed: Sequence[str], default: ()
            Arguments not parsed. Might be provided directly to executing program
        directory: Path | str | None
            Where to run the calculation

        Raises
        ------
        RuntimeError: If parsing or energy/gradient/Hessian calculation failed,
            or if a Hessian was requested but this calculator doesn't support it
        """
        # Check if python version matches requirements if redefined by subclass
        self._check_python_version()
        # Get all corrections that should be performed.
        # Done before the unknown-argument check, so that requesting an unsupported correction
        # gives a specific error instead of t                                                                                                                                                                                                                                                                                    he generic unknown-argument error.
        corrections = self.get_active_corrections(args_parsed, args_not_parsed)
        # Check if unknown CLI options should be rejected.
        if not self.allow_unknown_cli_arguments and args_not_parsed:
            raise ValueError(f"The following CLI arguments are unknown: {args_not_parsed}")
        # Check if calculation directory is located somewhere else (important for server)
        start_dir = Path.cwd()
        if directory:
            directory = check_path(directory)
            os.chdir(directory)

        try:
            # Set filenames and paths according to inputfile name. Also make tmpdir
            calc_data = CalculationData(inputfile=inputfile, program_names=self.PROGRAM_NAMES)
            # Abort early if a Hessian was requested but this calculator doesn't support it.
            # No calculation was attempted, so there is nothing to debug: remove the tmp dir
            # that CalculationData already created (unlike a genuine runtime failure below,
            # which leaves it on disk for debugging).
            if calc_data.dohess and not Property.HESSIAN in self.available_properties:
                calc_data.remove_tmp()
                raise RuntimeError(
                    f"{type(self).__name__} does not support Hessian calculations, "
                    "but one was requested in the ORCA input file."
                )
            # Abort early if a gradient calculation was requested and this calculator doesn't support it.
            if calc_data.dograd and not Property.GRADIENT in self.available_properties:
                calc_data.remove_tmp()
                raise RuntimeError(
                    f"{type(self).__name__} does not support gradient calculations, "
                    "but one was requested in the ORCA input file."
                )
            # Run the routine performing actual calculation
            try:
                # Go to tmp dir where the calculation should be performed
                os.chdir(calc_data.tmp_dir)
                # Perform calculation
                result = self.calc(
                    calc_data=calc_data,
                    args_parsed=args_parsed,
                    args_not_parsed=list(args_not_parsed),
                )
                # Validate the results
                result.validate(calc_data)
                # Go back to directory where input file was located
                os.chdir(calc_data.orca_input_dir)
            except Exception as e:
                raise RuntimeError("Failed to compute energy and/or gradient") from e

            # Add all requested corrections.
            for name, correction in corrections:
                try:
                    # Go to tmp dir where the calculation should be performed
                    os.chdir(calc_data.tmp_dir)
                    correction_results = correction.compute_correction(
                        calc_data=calc_data, args_parsed=args_parsed
                    )
                    # Validate the results
                    correction_results.validate(calc_data)
                    if correction_results.energy is not None:
                        result.energy = result.energy + correction_results.energy
                    if correction_results.gradient and calc_data.dograd:
                        result.gradient = [
                            gas + solv
                            for gas, solv in zip(result.gradient, correction_results.gradient)
                        ]
                    if correction_results.hessian and calc_data.dohess:
                        result.hessian = [
                            gas + solv
                            for gas, solv in zip(result.hessian, correction_results.hessian)
                        ]
                    # Go back to directory where input file was located
                    os.chdir(calc_data.orca_input_dir)
                except Exception as e:
                    raise RuntimeError("Failed to compute xtb solvation contribution") from e

            # Sanity checks of the results
            result.validate(calc_data)

            # Write output for ORCA. A failure here (e.g. an unexpectedly-sized Hessian) is
            # left uncaught, so it surfaces as-is; the starting directory is still restored
            # below via the outer finally.
            write_output(
                filename=calc_data.orca_engrad,
                nat=calc_data.natoms,
                etot=result.energy,
                grad=result.gradient,
            )
            if calc_data.dohess:
                write_hess_output(
                    filename=calc_data.orca_hess, nat=calc_data.natoms, hessian=result.hessian
                )
            # Write program output to STDOUT
            if calc_data.output_file.exists():
                print_filecontent(calc_data.output_file)
            # Remove tmp dir
            calc_data.remove_tmp()
        finally:
            # Go back to start directory, whatever happened above
            if directory:
                os.chdir(start_dir)

    def parse_args(self, input_args: list[str] | None = None) -> tuple[str, Namespace, list[str]]:
        """
        Main parser
        Can be extended by the subclasses with extend_parser routine

        Parameters
        ----------
        input_args: list[str] | None, default: None
            Optional list of arguments to parse. If not given, command line arguments from `sys.argv` are used

        Returns
        -------
        str
            Name of inputfile
        Namespace
            The parsed arguments
        list[str]
            Remaining arguments parsed by the subclasses
        """
        # Setup new parser
        parser = ArgumentParser(
            prog="oet",
            description="ORCA external tools wrapper.",
        )
        parser.add_argument("inputfile")
        parser.add_argument("--version", action="version", version=version)
        # Extend parser with in subclass defined arguments
        self.extend_parser(parser)

        # Append the CLI arguments by all corrections applicable.
        self.extend_parser_by_corrections(parser)

        # Argument parsing
        try:
            args, args_not_parsed = parser.parse_known_args(input_args)
        except Exception as e:
            raise RuntimeError(f"Failed to parse arguments: {e}")
        # Get inputfile
        inputfile = args.inputfile
        # Remove the inputfile from aragparser as it is already parsed
        delattr(args, "inputfile")

        return inputfile, args, args_not_parsed

    @classmethod
    def extend_parser(cls, parser: ArgumentParser) -> None:
        """
        Subclasses override this to add custom arguments.

        Parameters
        ----------
        parser: ArgumentParser
            Parser that should be extended
        """

    @classmethod
    def process_input_keywords(cls, args_parsed: Namespace, calc_data: CalculationData) -> Hashable:
        """
        Method that should be overwritten by each calculator to resolve settings options.
        It should return the complete calculator settings as they will be used for the calculation.
        These are used by the server to distinguish calculators and to decide if calculators can be reused for a specific
        calculation.

        Subclasses may return either a tuple or an instance of a frozen dataclass
        (with the default value-based equality). All contained values must be
        hashable. The server uses this result directly as part of its cache key.

        This method must be idempotent and should not mutate calc_data or the
        parsed arguments: the server and the calculator may call it separately.
        Only include settings that affect the initialized calculator;
        per-calculation data belongs in CalculationData.

        Parameters
        ----------
        args_parsed: Namespace
            The parsed namespace.
        calc_data: CalculationData
            The calculation data.

        Returns
        -------
        Hashable: Tuple of settings or a frozen dataclass instance.
        """
        return ()

    def release(self) -> None:
        """
        Release device-side resources held by this calculator.

        No-op by default. Calculators that hold device-resident state
        (GPU models, compiled artifacts, etc.) override to move models
        to CPU, drop references, and call torch.cuda.empty_cache().
        Server-mode worker cache eviction calls this before evicting
        a cached calculator. Must be idempotent.
        """

    def _check_python_version(self) -> None:
        """
        Checks whether the Python version matches the minimum requirement

        Raises
        ------
        RuntimeError: If minimum requirement is not satisfied
        """
        if sys.version_info < self.minimal_python_version:
            raise RuntimeError(
                f"Python version must be higher than {self.minimal_python_version[0]}.{self.minimal_python_version[1]}"
            )

    def get_active_corrections(
        self,
        args_parsed: Namespace,
        args_not_parsed: Sequence[str] = (),
    ) -> list[tuple[Correction, BaseCorrection]]:
        """
        Collect all active corrections.
        Raise a ValueError if a correction is requested that the calculator doesn't support.

        Parameters
        ----------
        args_parsed: Namespace
            The arguments parsed.
        args_not_parsed: Sequence[str], default: ()
            The arguments not parsed. Used to detect requests for unsupported corrections,
            whose arguments are not part of the calculator's parser.

        Returns
        -------
        list[tuple[Correction, BaseCorrection]]
            A list with the name & correction class that should be applied in the current calculation.

        Raises
        ------
        ValueError
            In case a correction is requested that the calculator doesn't support.
        """

        corrections: list[tuple[Correction, BaseCorrection]] = []

        # Iterate over all corrections that are generally available in OET.
        for name, correction_cls in CORRECTION_CLASSES.items():
            # If the correction is supported, add it if enabled and continue.
            if name in self.SUPPORTED_CORRECTIONS:
                if correction_cls.is_enabled(args_parsed):
                    corrections.append((name, correction_cls()))
                continue

            # Check for unsupported corrections.
            # Any argument belonging to a correction that is not allowed by the calculator
            # should now be in `args_not_parsed`.
            # Simply check with those arguments via a temporary probe parser if the correction is falsely enabled.
            probe_parser = ArgumentParser(add_help=False, exit_on_error=False)
            correction_cls.extend_parser(probe_parser)
            # Parse the left-over arguments and check if these would activate the correction.
            try:
                probe_args, _ = probe_parser.parse_known_args(list(args_not_parsed))
                enabled = correction_cls.is_enabled(probe_args)
            # Parsing errors (e.g. invalid choice, missing value) can only stem from
            # this correction's arguments, so it was requested.
            except ArgumentError:
                enabled = True
            if enabled:
                raise ValueError(f"{type(self).__name__} does not support the {name} correction.")

        return corrections
