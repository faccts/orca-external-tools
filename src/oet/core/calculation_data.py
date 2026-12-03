import os
import shutil
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path

from oet.core.misc import (
    check_multi_progs,
    check_path,
    copy_files_to_tmpdir,
    nat_from_xyzfile,
    read_input,
    search_path,
)


class CalculationData:
    """
    Holds the data for a given calculation. Performs file handling and input reading
    """

    def __init__(self, inputfile: str | Path, program_names: Sequence[str] | None) -> None:
        """
        Initialize the calculation data. Also, create tmp dir

        Parameters
        ----------
        inputfile: str | Path
            Name  or Path of the input file
        program_names: Sequence[str] | None
            List of program names that are tried to detect for settings path to program
        """
        # Store the original input file location
        # This should not be needed after reading
        self._input_file: Path = check_path(Path(inputfile).resolve())

        # Read the input file
        # ------------------
        xyzfile, charge, mult, ncores, dograd, pointcharges, dohess = read_input(
            inputfile=self._input_file
        )
        # Original structure file location
        # It is relative to the input file directory (or already an absolute path).
        # This should not be touched after copying to tmp dir
        self._orig_xyzfile: Path = check_path(Path(self._input_file.parent / xyzfile).resolve())
        # Molecular charge
        self.charge: int = charge
        # Multiplicity
        self.mult: int = mult
        # Number of cores
        self.ncores: int = ncores
        # Do gradient?
        self.dograd: bool = dograd
        # Do Hessian?
        self.dohess: bool = dohess
        # Original point charge file location (if any)
        # This should not be touched after copying to tmp dir
        self._orig_pointcharges: Path | None = (
            check_path(Path(pointcharges).resolve()) if pointcharges else None
        )
        # Number of atoms (needed to write output for ORCA)
        self.natoms = nat_from_xyzfile(self._orig_xyzfile)

        # Paths and filenames
        # -------------------
        # Path to the orca input if it's in a different directory, e.g.,
        # orca /path/to/input
        self.orca_input_dir: Path = self._input_file.parent
        # Basename of the calculation (this is usually the ORCA BaseName + "_EXT")
        self.basename: str = self._orig_xyzfile.name.removesuffix(".xyz")
        # Directory the calculation was called from
        self.start_dir: Path = Path.cwd()
        # Tmp directory to run the calculation in
        self.tmp_dir: Path = self.orca_input_dir / self.basename
        # Output file read by ORCA
        self.orca_engrad = self.orca_input_dir / (self.basename + ".engrad")
        # Hessian output file read by ORCA (only written if self.dohess)
        self.orca_hess = self.orca_input_dir / (self.basename + ".hess")
        # Temporary output file for the external program
        # At the end of the run. this will be printed to STDOUT and deleted
        self.output_file = self.tmp_dir / (self.basename + ".out")
        # Prog Path that is used to call external binaries (and python)
        self.prog_path: Path | None = None
        # If program_names is None or if they are not found, self.prog_path remains None
        self.set_program_path(program_names)

        # Set up tmp dir and copy files
        # -----------------------------
        files_to_copy = [self._orig_xyzfile]
        if self._orig_pointcharges:
            files_to_copy.append(self._orig_pointcharges)
        # Make tmp directory so that every calculation is performed in its own directory
        copied_files = copy_files_to_tmpdir(
            files_to_copy=files_to_copy,
            tmp_dir=self.tmp_dir,
        )
        # Structure file in tmp directory (should be used for calculation)
        self.xyzfile: Path = copied_files[0]
        # Point charge file in tmp directory (should be used for calculation)
        self.pointcharges: Path | None = copied_files[1] if self._orig_pointcharges else None

    def remove_tmp(self) -> None:
        """
        Removes tmp dir. Goes back to starting dir, if necessary
        """
        # Go to starting directory (if not done before)
        if Path.cwd() == self.tmp_dir:
            os.chdir(self.start_dir)
        shutil.rmtree(self.tmp_dir)

    def set_program_path(self, exe_path_or_name: Sequence[str] | str | Path | None) -> bool:
        """
        Checks for executable of program and sets self.prog_path to it.
        If nothing was found, False is returned and self.prog_path is None

        Params
        ------
        exe_path_or_name: Sequence[str] | str | Path | None
            Full path to an executable, just its name or list of names.
            If a list is provided, the first match will set the program path.
            If just a name is provided, it is searched for and set it to the path.

        Returns
        -------
        bool: True if an executable was found, False otherwise
        """
        # If exe_path_or_name is None or empty, return False
        if not exe_path_or_name:
            return False
        # str | Path handling
        if isinstance(exe_path_or_name, (str, Path)):
            try:
                self.prog_path = search_path(exe_path_or_name)
                return True
            # The error could also be raised to the caller, but as
            # it should be standardized, it is printed here.
            except Exception as e:
                print(f"Warning: Provided executable not valid: {e}")
                return False
        # Sequence handling
        else:
            self.prog_path = check_multi_progs(exe_path_or_name)
            return self.prog_path is not None

    def create_copy_for_subcalculations(
        self,
        suffix: str,
    ) -> "CalculationData":
        """
        Create a new calculation data object with changed namespaces for subcalculations.
        Also sets up the directories for the calculation.

        Parameters
        ----------
        suffix: str
            The suffix that should be attached to the basename.
        """

        data = deepcopy(self)

        # Adjust basename and working directory.
        data.basename = f"{self.basename}_{suffix}"
        data.tmp_dir = self.tmp_dir / suffix
        data.tmp_dir.mkdir()

        # Adjust file paths.
        data.output_file = data.tmp_dir / f"{data.basename}.out"
        data.xyzfile = data.tmp_dir / f"{data.basename}.xyz"
        data.orca_engrad = data.tmp_dir / f"{data.basename}.engrad"
        data.orca_hess = data.tmp_dir / f"{data.basename}.hess"

        # Copy molecular structure.
        shutil.copy2(self._orig_xyzfile, data.xyzfile)

        # Copy point charges if present.
        if self._orig_pointcharges is not None:
            data.pointcharges = data.tmp_dir / self._orig_pointcharges.name
            shutil.copy2(self._orig_pointcharges, data.pointcharges)

        # Reset calculator-specific settings.
        data.prog_path = None
        data.start_dir = Path.cwd()

        return data
