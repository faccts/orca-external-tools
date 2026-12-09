#!/usr/bin/env python3
"""
Wrapper for the tblite Python API (tblite.readthedocs.io), compatible with the
ExtTool interface. tblite runs in the same process, which is best used with
oet_server, where the calculator stays in memory between calls.

Provides
--------
class: TbliteApiCalc(BaseCalc)
    Class for performing a tblite calculation via its Python API together with ORCA
main: function
    Main function
"""

import os
from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections import OrderedDict
from typing import Any

import numpy as np
from tblite.interface import Calculator

from oet.core.base_calc import BaseCalc, CalculationData, CalculationResult
from oet.core.definitions import LENGTH_CONVERSION
from oet.core.misc import mult_to_nue, symbols_to_numbers, xyzfile_to_at_coord

# Command-line method names mapped to tblite method names
METHODS = {"gfn1": "GFN1-xTB", "gfn2": "GFN2-xTB", "ipea1": "IPEA1-xTB"}

# Maximum number of calculators kept in memory, one for each directory (e.g. GOAT worker)
MAX_CACHED_CALCULATORS = 64


class TbliteApiCalc(BaseCalc):
    # The structure is read directly, so no scratch directory is needed
    needs_tmpdir = False

    def __init__(self) -> None:
        super().__init__()
        # Calculators and their last result, the most recently used last
        self._cache: OrderedDict[tuple[Any, ...], tuple[Calculator, Any]] = OrderedDict()

    @classmethod
    def extend_parser(cls, parser: ArgumentParser) -> None:
        """Add tblite API parsing options.

        Parameters
        ----------
        parser: ArgumentParser
            Parser that should be extended
        """
        parser.add_argument(
            "--method",
            default="gfn2",
            choices=sorted(METHODS),
            help="xTB method. Default: gfn2",
        )
        parser.add_argument(
            "--accuracy", type=float, help="SCC accuracy. Default: tblite default (1.0)"
        )
        parser.add_argument(
            "--max-iter",
            dest="max_iter",
            type=int,
            help="Maximum number of SCC iterations. Default: tblite default (250)",
        )
        parser.add_argument(
            "--restart",
            action=BooleanOptionalAction,
            default=True,
            help="Use the density of the previous call in the same directory as SCF guess "
            "(server mode only). Default: on",
        )

    @classmethod
    def process_input_keywords(
        cls, args_parsed: Namespace, calc_data: CalculationData
    ) -> tuple[str, float | None, int | None]:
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
        str
            The method name.
        float | None
            The SCC accuracy, if provided.
        int | None
            The maximum number of SCC iterations, if provided.
        """
        return (args_parsed.method, args_parsed.accuracy, args_parsed.max_iter)

    def calc(
        self, calc_data: CalculationData, args_parsed: Namespace, args_not_parsed: list[str]
    ) -> CalculationResult:
        """
        Routine for calculating energy and optional gradient.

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
            Energy (Eh) and, if requested, gradient (Eh/Bohr).

        Raises
        ------
        RuntimeError
            If unknown arguments were passed
        """
        if args_not_parsed:
            raise RuntimeError(f"Unknown arguments: {' '.join(args_not_parsed)}")
        method, accuracy, max_iter = self.process_input_keywords(args_parsed, calc_data)

        # tblite is parallelized with OpenMP and has no API option for it. MKL and OpenBLAS
        # read their own variables. All are read only when the libraries load, so in server
        # mode they must be set before oet_server starts (see readmes/tblite_api.md).
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[variable] = str(calc_data.ncores)

        symbols, coords = xyzfile_to_at_coord(calc_data.xyzfile)
        numbers = np.array(symbols_to_numbers(symbols))
        # ORCA writes Angstrom, tblite expects Bohr
        positions = np.array(coords, dtype=float) / LENGTH_CONVERSION["Ang"]
        uhf = mult_to_nue(calc_data.mult)

        # One entry for each directory, so that concurrent GOAT workers never get the
        # density of another worker
        key = (
            str(calc_data.orca_input_dir),
            numbers.tobytes(),
            calc_data.charge,
            uhf,
            method,
            accuracy,
            max_iter,
        )
        calculator, previous = self._cache.pop(key, (None, None))
        if calculator is None:
            calculator = Calculator(
                METHODS[method], numbers, positions, charge=float(calc_data.charge), uhf=uhf
            )
            if accuracy is not None:
                calculator.set("accuracy", accuracy)
            if max_iter is not None:
                calculator.set("max-iter", max_iter)
            calculator.set("verbosity", 0)
        else:
            calculator.update(positions=positions)

        # The density of the previous result is the SCF guess
        restart = args_parsed.restart and previous is not None
        result = calculator.singlepoint(previous if restart else None)

        # Store as most recently used and drop the oldest entry
        self._cache[key] = (calculator, result)
        if len(self._cache) > MAX_CACHED_CALCULATORS:
            self._cache.popitem(last=False)

        energy = float(result.get("energy"))
        # (natoms, 3) in Eh/Bohr, flattened to A1X, A1Y, A1Z, A2X, ...
        gradient = result.get("gradient").ravel().tolist() if calc_data.dograd else []
        print(
            f"tblite {METHODS[method]} ({'reused' if restart else 'fresh'} density): "
            f"total energy {energy:.10f} Eh"
        )
        return CalculationResult(energy=energy, gradient=gradient)


def main() -> None:
    """
    Main routine for execution
    """
    calculator = TbliteApiCalc()
    inputfile, args, args_not_parsed = calculator.parse_args()
    calculator.run(inputfile=inputfile, args_parsed=args, args_not_parsed=args_not_parsed)


# Python entry point
if __name__ == "__main__":
    main()
