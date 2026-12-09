import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

from oet.calculator.tblite_api import TbliteApiCalc
from oet.core.test_utilities import (
    TBLITE_GFN2_CASES,
    WATER,
    get_filenames,
    read_result_file,
    run_wrapper,
    write_input_file,
    write_xyz_file,
)

# Get the path to the script that should be tested
resolved_script = shutil.which("oet_tblite_api")
if resolved_script is None:
    raise RuntimeError(
        "The 'oet_tblite_api' script was not found in PATH. "
        "Run the tests with the project's virtual environment activated."
    )
script_path = Path(resolved_script)


class TbliteApiTests(unittest.TestCase):
    def test_same_results_as_tblite_executable(self):
        for (
            name,
            structure,
            charge,
            mult,
            do_gradient,
            ref_energy,
            ref_gradient,
        ) in TBLITE_GFN2_CASES:
            with self.subTest(name):
                xyz_file, input_file, engrad_out, output_file = get_filenames(name)
                write_xyz_file(xyz_file, structure)
                write_input_file(
                    filename=input_file,
                    xyz_filename=xyz_file,
                    charge=charge,
                    multiplicity=mult,
                    ncores=2,
                    do_gradient=do_gradient,
                )
                run_wrapper(inputfile=input_file, script_path=script_path, outfile=output_file)

                num_atoms, energy, gradient = read_result_file(engrad_out)
                self.assertEqual(num_atoms, len(structure))
                self.assertAlmostEqual(energy, ref_energy, places=7)
                self.assertEqual(len(gradient), len(ref_gradient))
                for g1, g2 in zip(gradient, ref_gradient):
                    self.assertAlmostEqual(g1, g2, places=6)

    def test_restart_gives_same_result(self):
        """A second call in one process reuses the density (as in server mode)."""
        moved = [(s, x + 0.01, y, z) for s, x, y, z in WATER]
        energies = {}
        for restart in (True, False):
            calc = TbliteApiCalc()
            with tempfile.TemporaryDirectory() as directory:
                xyz_file = Path(directory) / "H2O.xyz"
                input_file = Path(directory) / "H2O.extinp.tmp"
                write_input_file(input_file, xyz_file, 0, 1, 1, 1)
                args = ["--restart" if restart else "--no-restart", str(input_file)]
                inputfile, args_parsed, args_not_parsed = calc.parse_args(args)
                stdout = io.StringIO()
                for structure in (WATER, moved):
                    write_xyz_file(xyz_file, structure)
                    with contextlib.redirect_stdout(stdout):
                        calc.run(inputfile, args_parsed, args_not_parsed, directory=directory)
                energies[restart] = read_result_file(Path(directory) / "H2O.engrad")[1]
            self.assertEqual("reused density" in stdout.getvalue(), restart)
        self.assertAlmostEqual(energies[True], energies[False], places=8)


if __name__ == "__main__":
    unittest.main()
