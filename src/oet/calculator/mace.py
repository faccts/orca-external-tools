#!/usr/bin/env python3
"""
MACE wrapper for ORCA's ExtTool interface.
"""

import sys
import warnings
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from oet import ASSETS_DIR
from oet.core.base_calc import BaseCalc, CalculationData, CalculationResult
from oet.core.definitions import ENERGY_CONVERSION, LENGTH_CONVERSION, Property
from oet.core.misc import xyzfile_to_at_coord

try:
    with warnings.catch_warnings():
        # Catch the warning that the `weights_only` bool is not set during `torch.load`. This will not affect the calculation.
        warnings.filterwarnings(
            "ignore",
            message="Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected",
        )
        import mace.calculators.foundations_models as mace_foundations
        from ase.calculators.calculator import PropertyNotImplementedError
        from mace.calculators.foundations_models import mace_mp, mace_omol
        from mace.calculators.mace import MACECalculator
except ImportError as e:
    print(
        f"[MISSING] Required module mace not found: {e}.\n"
        "Please install the packages in the virtual environment.\n"
        "Therefore, activate the venv, got to the orca-external-tools "
        "main directory and use pip install -r ./requirements/mace.txt"
    )
    sys.exit(1)

try:
    import torch
except ImportError as e:
    print("[MISSING] torch not found:", e)
    sys.exit(1)

try:
    from ase import Atoms
except ImportError as e:
    print("[MISSING] ase not found:", e)
    sys.exit(1)

# Directory for downloaded MACE model files, instead of the MACE default ~/.cache/mace
DEFAULT_CACHE_DIR = ASSETS_DIR / "mace"


@dataclass(frozen=True, slots=True)
class MaceSettings:
    """Hashable settings used to initialize a MACE model."""

    # Suite for the calculator.
    suite: str
    # Model/model path to be used.
    model: str | None
    # Whether to use a dispersion model or not.
    dispersion: bool
    # Dispersion damping.
    damping: str
    # XC functional for the dispersion model.
    dispersion_xc: str
    # Cutoff radius for the dispersion model.
    dispersion_cutoff: float
    # Device (cuda or cpu).
    device: str
    # Precision type.
    default_dtype: str
    # The head of the MACE model.
    head: str | None
    # Directory to store downloaded model files in.
    cache_dir: str
    # Compile the model.
    compile_model: bool = False


def _normalize_suite(suite: str) -> str:
    """
    Map the suite names "mace-mp"/"mace-omol" to "mp"/"omol".

    Parameters
    ----------
    suite : str
        The suite name to be normalized.

    Returns
    -------
    str
        The normalized suite.
    """
    if suite.startswith("mace"):
        suite = suite.split("-", 1)[1]
    return suite


def _use_cache_dir(cache_dir: str) -> None:
    """
    Make MACE download model files to `cache_dir`.

    MACE has no parameter for the download directory: `mace_mp` and `mace_omol` call
    `get_cache_dir()` from `mace.tools.utils`, which returns $XDG_CACHE_HOME/mace or ~/.cache/mace.
    Replace the function in `foundations_models`, which imported it by name.
    Changing XDG_CACHE_HOME instead would also move the caches of other libraries.

    Parameters
    ----------
    cache_dir : str
        Directory to store downloaded model files in
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    # The following patch does not work for MACE-POLAR models which are currently not supported by OET.
    mace_foundations.get_cache_dir = lambda: Path(cache_dir)


class MaceCalc(BaseCalc):
    """ORCA ExtTool backend for MACE."""

    # MACE calculator used for computations
    _calc: MACECalculator | None = None
    # For MACE, in addition to the default properties, also Hessians are available.
    DEFAULT_PROPERTIES = BaseCalc.DEFAULT_PROPERTIES | {Property.HESSIAN}

    def set_calculator(
        self,
        settings: MaceSettings,
        force: bool = False,
    ) -> None:
        """
        Prepare a MACE calculator object that is compatible with the ASE calculator object to compute energy and gradient, if not done already.

        Parameters
        ----------
        settings : MaceSettings
            The current calculation settings
        force : bool, default=False
            Force re-initialization of the calculator, even if already initialized.

        Raises
        ------
        RuntimeError
            If the suite is not supported.
        """
        if self._calc and not force:
            return
        # Change the cache dir to the requested directory
        _use_cache_dir(settings.cache_dir)
        match settings.suite:
            case "mp":
                kwargs: dict[str, object] = {
                    "model": settings.model,
                    "device": settings.device,
                    "default_dtype": settings.default_dtype or "float32",
                    "dispersion": settings.dispersion,
                    "damping": settings.damping,
                    "dispersion_xc": settings.dispersion_xc,
                    "dispersion_cutoff": (settings.dispersion_cutoff * LENGTH_CONVERSION["Ang"]),
                    "compile_mode": "default" if settings.compile_model else None,
                }
                if settings.head:
                    kwargs["head"] = settings.head
                calc = mace_mp(**kwargs)

            case "omol":
                # No dispersion applicable for OMOL.
                calc = mace_omol(
                    model=settings.model,
                    device=settings.device,
                    default_dtype=settings.default_dtype or "float64",
                    compile_mode="default" if settings.compile_model else None,
                )

            case _:
                raise RuntimeError(f"The suite {settings.suite} is not supported.")
        self._calc = calc

    def get_calculator(self) -> MACECalculator | None:
        """
        Returns the current MACE calculator

        Returns
        -------
        MACECalculator | None
            The current calculator, or None if it is not set up.
        """
        return self._calc

    @classmethod
    def extend_parser(cls, parser: ArgumentParser) -> None:
        """
        Add Mace parsing options.

        Parameters
        ----------
        parser : ArgumentParser
            Parser that should be extended
        """
        parser.add_argument(
            "-s",
            "--suite",
            dest="suite",
            choices=["mp", "omol", "mace-mp", "mace-omol"],
            default="omol",
            help="Select MACE suite: mp/mace-mp or omol/mace-omol. Default: omol",
        )
        # Settings the default model to None uses the MACE default.
        parser.add_argument(
            "-m",
            "--model",
            type=str,
            default=None,
            help="Model spec or local path. MP: small/medium/large/medium-mpa-0/... OMOL: extra_large or path.",
        )
        parser.add_argument(
            "--default-dtype",
            choices=["float32", "float64"],
            default="float64",
            help="Default float precision (recommended: use float32 only for MD).",
        )
        parser.add_argument(
            "-d",
            "--device",
            type=str,
            default="cpu",
            metavar="DEVICE",
            dest="device",
            choices=(device_choices := ["cpu", "cuda"]),
            help="Device to perform the calculation on. "
            "Options: " + ", ".join(device_choices) + ". "
            "Default: cpu. ",
        )
        # MP-specific extras
        parser.add_argument(
            "--dispersion",
            action="store_true",
            help=(
                "Enable D3 dispersion. Only applicable for the MP suite. "
                "This requires the installation of torch_dftd to the virtual "
                "environment and that liblzma was installed when setting up "
                "the environment."
            ),
        )
        parser.add_argument(
            "--damping",
            type=str,
            default="bj",
            choices=(damp_choices := ["zero", "bj", "zerom", "bjm"]),
            help="D3 damping. "
            "Options: " + ", ".join(damp_choices) + "."
            "Only applicable for the MP suite. Default BJ for MP suite. ",
        )
        parser.add_argument(
            "--dispersion-xc",
            type=str,
            default="pbe",
            help="XC functional for D3. Only applicable for the MP suite. Default PBE for MP suite.",
        )
        parser.add_argument(
            "--dispersion-cutoff",
            type=float,
            default=40.0,
            help="Cutoff radius for D3 in Bohr. "
            "Only applicable for the MP suite. "
            "Default: 40 Bohr for MP suite.",
        )
        parser.add_argument(
            "--head",
            type=str,
            default=None,
            help="Advanced option: Select MACE head. Only applicable for the MP suite.",
        )
        parser.add_argument(
            "--compile",
            action="store_true",
            dest="compile",
            help=(
                "Enable torch.compile for the MACE model. "
                "Recommended for repeated calculations in server mode. Will be ignored when running Hessian calculations. "
            ),
        )
        parser.add_argument(
            "-c",
            "--cachedir",
            type=str,
            default=str(DEFAULT_CACHE_DIR),
            metavar="DIR",
            dest="cache_dir",
            help="The cache directory to store downloaded model files. "
            f'Default: "{DEFAULT_CACHE_DIR}".',
        )
        parser.add_argument(
            "--download-only",
            action="store_true",
            default=False,
            dest="download_only",
            help="Only download the model files without performing an actual calculation. "
            "Respects the suite, model and cache dir defined via command line. ",
        )

    @classmethod
    def process_input_keywords(
        cls, args_parsed: Namespace, calc_data: CalculationData
    ) -> MaceSettings:
        """
        Extract and sanitize the calculation settings from the input Namespace.

        Parameters
        ----------
        args_parsed : Namespace
            The parsed namespace.
        calc_data : CalculationData
            The calculation data.

        Returns
        -------
        MaceSettings
            The settings for the current calculation.
        """

        suite = _normalize_suite(args_parsed.suite)

        if args_parsed.dispersion and suite != "mp":
            print(
                "WARNING: Dispersion flag recognized, but MP suite not used. "
                "Ignoring all options related to dispersion."
            )

        # Conservatively disable compilation for Hessian calculations.
        # Compatibility with higher-order derivatives has not been verified.
        compile_model = args_parsed.compile
        if calc_data.dohess and compile_model:
            warnings.warn(
                "--compile is ignored for Hessian calculations.",
                UserWarning,
                stacklevel=2,
            )
            compile_model = False

        return MaceSettings(
            suite=suite,
            model=args_parsed.model,
            dispersion=args_parsed.dispersion,
            damping=args_parsed.damping,
            dispersion_xc=args_parsed.dispersion_xc,
            dispersion_cutoff=args_parsed.dispersion_cutoff,
            device=args_parsed.device,
            default_dtype=args_parsed.default_dtype,
            head=args_parsed.head,
            cache_dir=args_parsed.cache_dir,
            compile_model=compile_model,
        )

    def handle_special_args(self, input_args: list[str] | None = None) -> bool:
        """
        Handle special arguments that don't require an input file.

        Parameters
        ----------
        input_args : list[str] | None, default=None
            The input arguments.

        Returns
        -------
        bool
            Whether special arguments were handled and the script can exit or not.
        """
        # Create an argument parser and parse.
        parser = ArgumentParser(add_help=False)
        self.extend_parser(parser=parser)
        args_parsed, _ = parser.parse_known_args(input_args)

        if not args_parsed.download_only:
            return False

        # Without an input file, build the settings directly from the arguments.
        # The model is only loaded once to trigger the download, so CPU and no compilation suffice.
        settings = MaceSettings(
            suite=_normalize_suite(args_parsed.suite),
            model=args_parsed.model,
            dispersion=args_parsed.dispersion,
            damping=args_parsed.damping,
            dispersion_xc=args_parsed.dispersion_xc,
            dispersion_cutoff=args_parsed.dispersion_cutoff,
            device="cpu",
            default_dtype=args_parsed.default_dtype,
            head=args_parsed.head,
            cache_dir=args_parsed.cache_dir,
            compile_model=False,
        )
        print(f"Downloading model files if necessary to {settings.cache_dir}.")
        # Setting up the calculator downloads the model with MACE's own name/URL resolution,
        # as there is no separate download function for all suites.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected",
            )
            self.set_calculator(settings)
        print("Done")
        return True

    def _get_hessian(self, atoms: Atoms) -> list[float]:
        """
        Compute a Hessian with MACE.

        Parameters
        ----------
        atoms : Atoms
            The ASE Atoms type object for computing the Hessian.

        Returns
        -------
        list[float]
            Flattened Hessian vector (Eh/Bohr^2).

        Raises
        ------
        RuntimeError
            If the calculator is not initialized.
        ValueError
            If the Hessian has an unexpected shape or non-finite values, or the unit conversion factors are invalid.
        """

        # Safety check
        if self._calc is None:
            raise RuntimeError("MACE calculator has not been initialized.")

        # Get the raw Hessian
        raw = self._calc.get_hessian(atoms=atoms)
        # Flatten the MACE Hessian layout (3N, N, 3) or (3N, 3N).
        natoms = len(atoms)
        n = 3 * natoms
        arr = np.asarray(raw, dtype=np.float64)
        # Sanity check
        if arr.shape not in {(n, natoms, 3), (n, n)}:
            raise ValueError(
                f"Unexpected MACE Hessian shape {arr.shape}; expected {(n, natoms, 3)} or {(n, n)}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("MACE Hessian contains NaN or infinity.")
        matrix = arr.reshape(n, n, order="C")

        # `get_hessian` returns raw model derivatives, unlike the
        # energy/forces in calc.results, which are already converted to ASE units.
        # Foundation MP/OMOL models use energy_units_to_eV = length_units_to_A = 1.
        # Take the constant as implemented in MACE.
        e_to_ev = float(self._calc.energy_units_to_eV)
        l_to_ang = float(self._calc.length_units_to_A)
        if not np.isfinite([e_to_ev, l_to_ang]).all() or min(e_to_ev, l_to_ang) <= 0:
            raise ValueError("Invalid MACE model unit conversion factors.")
        factor = e_to_ev / l_to_ang**2 * LENGTH_CONVERSION["Ang"] ** 2 / ENERGY_CONVERSION["eV"]
        converted = matrix * factor
        return converted.ravel(order="C").tolist()

    def run_mace(
        self,
        atom_types: list[str],
        coordinates: list[tuple[float, float, float]],
        calc_data: CalculationData,
    ) -> CalculationResult:
        """
        Runs a Mace calculation.

        Parameters
        ----------
        atom_types : list[str]
            List of element symbols (e.g., ["O", "H", "H"])
        coordinates : list[tuple[float, float, float]]
            List of (x, y, z) coordinates
        calc_data : CalculationData
            Object with calculation data for the run

        Returns
        -------
        CalculationResult
            The calculation results.
        """

        # make ase atoms object for calculation
        atoms = Atoms(symbols=atom_types, positions=coordinates)
        atoms.info = {"charge": calc_data.charge, "spin": calc_data.mult}
        atoms.calc = self._calc

        # Get the energy and gradients
        energy = atoms.get_potential_energy() / ENERGY_CONVERSION["eV"]
        gradient = []
        try:
            forces = atoms.get_forces()
            # Convert forces to gradient (-1) and unit conversion
            fac = -LENGTH_CONVERSION["Ang"] / ENERGY_CONVERSION["eV"]
            gradient = (fac * forces).flatten().tolist()
        except PropertyNotImplementedError:
            # forces may not be available
            pass

        # Compute Hessians
        hessian = self._get_hessian(atoms) if calc_data.dohess else []

        return CalculationResult(energy=energy, gradient=gradient, hessian=hessian)

    def calc(
        self,
        calc_data: CalculationData,
        args_parsed: Namespace,
        args_not_parsed: list[str],
    ) -> CalculationResult:
        """
        Routine for calculating energy and optional gradient.

        Parameters
        ----------
        calc_data : CalculationData
            Object with calculation data for the run
        args_parsed : Namespace
            Arguments parsed as defined in extend_parser
        args_not_parsed : list[str]
            Arguments not parsed so far

        Returns
        -------
        CalculationResult
            Energy (Eh) and, if requested, gradient (Eh/Bohr) and Hessian (Eh/Bohr^2)
        """

        settings = self.process_input_keywords(args_parsed, calc_data)

        # Set number of threads per call, before setup, so that model
        # construction also respects the core limit.
        # ORCA may change ncores in subsequent calls, e.g. in NumFreq or GOAT
        torch.set_num_threads(calc_data.ncores)

        # Setup calculator if not already set.
        # This is important as usage on a server would otherwise cause an initialization with every call so that nothing is gained.
        # Catch the warning that the `weights_only` bool is not set during `torch.load`. This will not affect the calculation.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected",
            )
            self.set_calculator(settings)

        # process the XYZ file
        atom_types, coordinates = xyzfile_to_at_coord(calc_data.xyzfile)

        # run mace
        return self.run_mace(atom_types=atom_types, coordinates=coordinates, calc_data=calc_data)


def main() -> None:
    """
    Main routine for execution.
    """
    calculator = MaceCalc()
    if calculator.handle_special_args():
        return
    inputfile, args, args_not_parsed = calculator.parse_args()
    calculator.run(inputfile=inputfile, args_parsed=args, args_not_parsed=args_not_parsed)


# Python entry point
if __name__ == "__main__":
    main()
