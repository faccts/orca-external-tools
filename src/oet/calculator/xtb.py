#!/usr/bin/env python3
"""
This is a simple wrapper for the xtb binary (github.com/grimme-lab/xtb), compatible with ORCA's ExtTool interface.
It is mostly used for testing purposes, since ORCA has a native interface to xtb.

Provides
--------
class: XtbCalc(BaseCalc)
    Class for performing a xtb calculation together with ORCA
main: function
    Main function
"""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from oet.core.base_calc import BaseCalc, CalculationData, CalculationResult
from oet.core.definitions import Property
from oet.core.misc import (
    check_path,
    mult_to_nue,
    nat_from_xyzfile,
    run_command,
)

# An arbitrarily high chemical hardness is passed to xtb to suppress
# Coulomb damping of point charges, similar to the approach used in
# ORCA's XTB/QM2 ONIOM scheme.
_POINTCHARGE_HARDNESS: int = 1000


class XtbCalc(BaseCalc):
    # For xtb, in addition to the default properties, also Hessians are available.
    DEFAULT_PROPERTIES = BaseCalc.DEFAULT_PROPERTIES | {Property.HESSIAN} | {Property.POINT_CHARGES}

    @property
    def PROGRAM_NAMES(self) -> list[str]:
        """Program names to search for in PATH"""
        return ["xtb", "otool_xtb"]

    @classmethod
    def extend_parser(cls, parser: ArgumentParser) -> None:
        """Add xtb parsing options.

        Parameters
        ----------
        parser: ArgumentParser
            Parser that should be extended
        """
        parser.add_argument("-e", "--exe", dest="prog", help="Path to the xtb executable")

    @classmethod
    def process_input_keywords(
        cls, args_parsed: Namespace, calc_data: CalculationData
    ) -> tuple[str | None]:
        """
        Extract and sanitize the calculation settings from the input Namespace.

        Parameters
        ----------
        args_parsed: Namespace
            The parsed namespace.
        calc_data: CalculationData
            The calculation data.

        Returns
        -------
        str | None
            The executable path, if provided.
        """

        prog = args_parsed.prog

        return (prog,)

    def read_xtbout(self, calc_data: CalculationData, natoms: int) -> tuple[float, list[float]]:
        """
        Read the output from XTB

        Parameters
        ----------
        calc_data: CalculationData
            Calculation data
        natoms
            number of atoms in the system

        Returns
        -------
        float
            The computed energy
        list[float]
            The gradient (X,Y,Z) for each atom
        """
        xtbgrad = f"{calc_data.basename}.gradient"
        energy = None
        gradient = []
        # read the energy from the output file
        xtbout = check_path(calc_data.output_file)
        with xtbout.open() as f:
            for line in f:
                if "TOTAL ENERGY" in line:
                    energy = float(line.split()[3])
                    break
        # read the gradient from the .gradient file
        if calc_data.dograd:
            xtbgrad_path = check_path(xtbgrad)
            natoms_read = 0
            with xtbgrad_path.open() as f:
                for line in f:
                    if "$grad" in line:
                        break
                for line in f:
                    fields = line.split()
                    if len(fields) == 4:
                        natoms_read += 1
                    elif len(fields) == 3:
                        gradient += [float(i) for i in fields]
                    elif "$end" in line:
                        break
                if natoms_read != natoms:
                    raise ValueError(
                        f"Number of atoms read: {natoms_read} does not match the expected: {natoms}"
                    )
                if len(gradient) != 3 * natoms:
                    raise ValueError(
                        f"Number of gradient entries: {len(gradient)} does not match 3x number of atoms: {natoms}"
                    )
        if not energy:
            raise ValueError(f"Total energy not found in file {calc_data.output_file}")
        return energy, gradient

    def read_hessian(self, calc_data: CalculationData, natoms: int) -> list[float]:
        """
        Read the Hessian from xtb's native .hessian output file.
        The first line of the file contains the `$hessian` block followed by the
        values in Eh/Bohr**2

        Parameters
        ----------
        calc_data: CalculationData
            Calculation data
        natoms
            number of atoms in the system

        Returns
        -------
        list[float]: Flattened, row-major Hessian matrix, of length (3*natoms)**2
        """
        xtbhess_path = check_path(f"{calc_data.basename}.hessian")
        with xtbhess_path.open() as f:
            for line in f:
                if "$hessian" in line:
                    break
            hessian = [float(value) for line in f for value in line.split()]
        if len(hessian) != (3 * natoms) ** 2:
            raise ValueError(
                f"Number of Hessian entries: {len(hessian)} does not match "
                f"(3x number of atoms)**2: {(3 * natoms) ** 2}"
            )
        return hessian

    def read_pcgrad(self, calc_data: CalculationData) -> list[float]:
        """
        Read the gradient on the point charges from xtb's .pcgrad output file.

        Parameters
        ----------
        calc_data: CalculationData
            Calculation data

        Returns
        -------
        list[float]
            Flattened gradient on the point charges (Eh/Bohr), of length 3*npointcharges
        """
        pcgrad_path = check_path(f"{calc_data.basename}.pcgrad")
        with pcgrad_path.open() as f:
            pcgrad = [float(value) for line in f for value in line.split()]
        if len(pcgrad) != 3 * calc_data.npointcharges:
            raise ValueError(
                f"Number of point charge gradient entries: {len(pcgrad)} does not match "
                f"3x number of point charges: {calc_data.npointcharges}"
            )
        return pcgrad

    def prepare_pointcharge_file(self, calc_data: CalculationData) -> Path:
        """
        Prepare and write the point charge file for xtb.
        The file should have the format:
        charge, x, y, z, chemical_hardness
        The 5th chemical_hardness column is specific to xtb.
        To prevent the damped Coulomb interaction applied by xtb per default, add a 5th column with an arbitrarily high
        chemical hardness. If a row already has a 5th column (hardness or element symbol), no 5th column is added.

        Parameters
        ----------
        calc_data: CalculationData
            Calculation data. Its point charge file must be set

        Returns
        -------
        Path
            The point charge file that xtb should read

        Raises
        ------
        ValueError: If a row of the point charge file has fewer than 4 columns
        """
        if not calc_data.pointcharges:
            raise RuntimeError("Point charge file is None.")
        point_charges = calc_data.pointcharges
        output_file = calc_data.basename + ".xtb.pcgrad"
        with open(output_file, "w", encoding="utf-8") as file:
            # Write the number of point charges
            file.write(f"{len(point_charges)}\n")

            # Write each charge and its coordinates
            for q, (x, y, z), hardness in point_charges:
                hardness_to_write = hardness if hardness is not None else _POINTCHARGE_HARDNESS
                file.write(f"{q:.10f} {x:.10f} {y:.10f} {z:.10f} {hardness_to_write}\n")
        return Path(output_file).resolve()

    def write_embedding_input(self, calc_data: CalculationData, pcfile: Path) -> Path:
        """
        Write xtb's detailed input file that tells it to read the point charges.
        The CLI has no option for this. interface=orca makes xtb read the point charge
        file in ORCA's format (coordinates in Angstrom).

        Parameters
        ----------
        calc_data: CalculationData
            Calculation data
        pcfile: Path
            The point charge file that xtb should read

        Returns
        -------
        Path
            The xtb input file
        """
        xtbinp = Path(f"{calc_data.basename}.xtbinp")
        xtbinp.write_text(f"$embedding\n  input={pcfile.name}\n  interface=orca\n$end\n")
        return xtbinp

    def run_xtb(
        self,
        calc_data: CalculationData,
        args: list[str],
    ) -> None:
        """
        Run the xtb program with the given input file and redirect its STDOUT and STDERR to a logfile.

        Parameters
        ----------
        args: list[str]
            Arguments not parsed so far
        calc_data: CalculationData
            Object with calculation data for the run
        """
        # Set up a list of command-line arguments for the xtb program.
        # For the xtb package, not all additional command-line arguments (e.g., specifying a solvation model)
        # can be passed before the structure input, so pass the additional args at the end.
        args = [
            str(i)
            for i in [
                calc_data.xyzfile,
                "-c",
                calc_data.charge,
                "-P",
                calc_data.ncores,
                "--namespace",
                calc_data.basename,
            ]
        ] + args
        nue = mult_to_nue(calc_data.mult)
        if nue:
            args += ["-u", str(nue)]
        if calc_data.dograd:
            args += ["--grad"]
        if calc_data.dohess:
            args += ["--hess"]
        if calc_data.pointcharges:
            # xtb only takes a single detailed input file, so it can't be combined with a user one
            if any(a in ("-I", "--input") for a in args):
                raise ValueError(
                    "Point charges require xtb's input file option (-I/--input), "
                    "so it cannot be passed as an additional argument."
                )
            pcfile = self.prepare_pointcharge_file(calc_data)
            args += ["-I", str(self.write_embedding_input(calc_data, pcfile))]
        if not calc_data.prog_path:
            raise RuntimeError("Path to program is None.")
        run_command(calc_data.prog_path, calc_data.output_file, args)

    def calc(
        self, calc_data: CalculationData, args_parsed: Namespace, args_not_parsed: list[str]
    ) -> CalculationResult:
        """
        Routine for calculating energy and optional gradient and Hessian.
        Writes ORCA output

        Parameters
        ----------
        calc_data: CalculationData
            Object with calculation data for the run
        args_parsed: Namespace
            Arguments parsed as defined in extend_parser
        args_not_parsed: list[str]
            Arguments not parsed so far

        Returns
        -------
        CalculationResult
            Energy (Eh) and, if requested, gradient (Eh/Bohr) and Hessian (Eh/Bohr^2) and,
            with point charges, the gradient on the point charges (Eh/Bohr)
        """
        # Get parsed options
        prog = self.process_input_keywords(args_parsed, calc_data)[0]
        # Set and check the program path if its executable
        calc_data.set_program_path(prog)
        if calc_data.prog_path:
            print(f"Using executable {calc_data.prog_path}")
        else:
            raise FileNotFoundError(
                f"Could not find a valid executable from standard program names: {self.PROGRAM_NAMES}"
            )

        # run xtb
        self.run_xtb(
            calc_data=calc_data,
            args=args_not_parsed,
        )

        # get the number of atoms from the xyz file
        natoms = nat_from_xyzfile(xyz_file=calc_data.xyzfile)

        # parse the xtb output
        energy, gradient = self.read_xtbout(calc_data=calc_data, natoms=natoms)

        # parse the Hessian, if requested
        hessian: list[float] = []
        if calc_data.dohess:
            hessian = (
                self.read_hessian(calc_data=calc_data, natoms=natoms) if calc_data.dohess else []
            )

        # parse the gradient on the point charges, if applicable
        pcgrad = (
            self.read_pcgrad(calc_data=calc_data)
            if calc_data.dograd and calc_data.pointcharges
            else []
        )

        return CalculationResult(energy=energy, gradient=gradient, hessian=hessian, pcgrad=pcgrad)


def main() -> None:
    """
    Main routine for execution
    """
    calculator = XtbCalc()
    inputfile, args, args_not_parsed = calculator.parse_args()
    calculator.run(inputfile=inputfile, args_parsed=args, args_not_parsed=args_not_parsed)


# Python entry point
if __name__ == "__main__":
    main()
