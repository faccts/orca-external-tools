import shutil
import unittest
from pathlib import Path

from oet.core.test_utilities import (
    TBLITE_GFN2_CASES,
    get_filenames,
    read_result_file,
    run_wrapper,
    write_input_file,
    write_xyz_file,
)

# Get the path to the script that should be tested
resolved_tblite_script = shutil.which("oet_tblite")
if resolved_tblite_script is None:
    raise RuntimeError(
        "The 'oet_tblite' script was not found in PATH. "
        "Run the tests with the project's virtual environment activated."
    )
tblite_script_path = Path(resolved_tblite_script)

# Leave tblite_executable_path empty, if tblite from system path should be called
tblite_executable_path = ""


def run_tblite(inputfile: str, output_file: str) -> None:
    if tblite_executable_path:
        arguments = ["--exe", tblite_executable_path]
    else:
        arguments = None
    run_wrapper(
        inputfile=inputfile,
        script_path=tblite_script_path,
        outfile=output_file,
        args=arguments,
    )


class TbliteTests(unittest.TestCase):
    def test_gfn2(self):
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
                run_tblite(input_file, output_file)

                try:
                    num_atoms, energy, gradient = read_result_file(engrad_out)
                except Exception as e:
                    raise FileNotFoundError(
                        f"Error wrapper outputfile not found. Check {output_file} for details"
                    ) from e

                self.assertEqual(num_atoms, len(structure))
                self.assertAlmostEqual(energy, ref_energy, places=7)
                self.assertEqual(len(gradient), len(ref_gradient))
                for g1, g2 in zip(gradient, ref_gradient):
                    self.assertAlmostEqual(g1, g2, places=6)


if __name__ == "__main__":
    unittest.main()
