import os
import shutil
import signal
import subprocess
import unittest
from pathlib import Path

from oet.core.test_utilities import (
    OH,
    WATER,
    get_filenames,
    read_hess_file,
    read_result_file,
    run_wrapper,
    wait_for_server,
    write_input_file,
    write_xyz_file,
)

# Get the path to the script that should be tested
resolved_uma_client = shutil.which("oet_client")
if resolved_uma_client is None:
    raise RuntimeError(
        "The 'oet_client' script was not found in PATH. "
        "Run the tests with the project's virtual environment activated."
    )
uma_client_path = Path(resolved_uma_client)

resolved_server_script = shutil.which("oet_server")
if resolved_server_script is None:
    raise RuntimeError(
        "The 'oet_server' script was not found in PATH. "
        "Run the tests with the project's virtual environment activated."
    )
uma_server_path = Path(resolved_server_script)

# Get the path to the standalone script for downloading the model files.
resolved_uma_script = shutil.which("oet_uma")
if resolved_uma_script is None:
    raise RuntimeError(
        "The 'goet_xtb' script was not found in PATH. "
        "Run the tests with the project's virtual environment activated."
    )
uma_script_path = Path(resolved_uma_script)

# Maximum time (in sec) to download the model files if not present
timeout_download = 600
# Maximum time (in sec) for a single wrapper run (includes loading the model files)
timeout_run = 60
# Default ID and port of server. Change if needed
ip_port = "127.0.0.1:9000"
# UMA model to use
uma_model = "uma-s-1p2"


def cache_model_files(basemodel: str, param: str = "omol") -> None:
    """
    Wrapper to set up an UMA calculator that downloads the model files into the same cache-directory used for actual oet calculations.

    basemodel: str
        Basemodel used to calculate the test cases
    param: str, default: omol
        Parameter set.
    cache_dir: str, default: DEFAULT_CACHE_DIR
        The cache directory used to store the model data.
    """
    subprocess.run(
        [
            uma_script_path,
            "--download-only",
            "--model",
            basemodel,
            "--task",
            param,
        ],
        check=True,
        timeout=timeout_download,
    )


def run_uma(inputfile: str, output_file: str) -> None:
    run_wrapper(
        inputfile=inputfile,
        script_path=uma_client_path,
        outfile=output_file,
        args=["--bind", ip_port, "--model", uma_model],
        timeout=timeout_run,
    )


class UmaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """
        Test starting the server
        """
        # Pre-download UMA model files
        print("Checking the model files and downloading them if necessary.")
        try:
            cache_model_files(uma_model)
        except subprocess.TimeoutExpired:
            raise unittest.SkipTest(
                "Loading the model files timed out. Please check your internet connection."
            )
        except subprocess.CalledProcessError:
            raise unittest.SkipTest("Loading the model files failed. ")

        # Start the server
        server_out = Path("server.out").resolve()
        print(f"Starting the server. A detailed server log can be found on file {server_out}")
        with open(server_out, "a") as f:
            cls.server = subprocess.Popen(
                [uma_server_path, "uma", "--bind", ip_port, "--nthreads", "2"],
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        # Wait for the server to be ready.
        wait_for_server(
            process=cls.server,
            ip_port=ip_port,
            timeout=30.0,
        )

    @classmethod
    def tearDownClass(cls):
        """
        Shut the server at the end
        """
        print("Killing the server.")
        os.killpg(os.getpgid(cls.server.pid), signal.SIGTERM)
        cls.server.wait(timeout=10)

    def test_H2O_engrad(self):
        xyz_file, input_file, engrad_out, output_file = get_filenames("H2O_client")

        write_xyz_file(xyz_file, WATER)
        write_input_file(
            filename=input_file,
            xyz_filename=xyz_file,
            charge=0,
            multiplicity=1,
            ncores=2,
            do_gradient=1,
        )
        run_uma(input_file, output_file)
        expected_num_atoms = 3
        expected_energy = -76.43349702138
        expected_gradients = [
            -0.007337750867009,
            -0.005432968493551,
            0.003837814554572,
            0.00266041746363,
            0.006180475465953,
            0.001055206754245,
            0.00467733386904,
            -0.0007475070888177,
            -0.004893021192402,
        ]

        try:
            num_atoms, energy, gradients = read_result_file(engrad_out)
        except Exception as e:
            raise FileNotFoundError(
                f"Error wrapper outputfile not found. Check {output_file} for details"
            ) from e

        self.assertEqual(num_atoms, expected_num_atoms)
        self.assertAlmostEqual(energy, expected_energy, places=7)
        for g1, g2 in zip(gradients, expected_gradients):
            self.assertAlmostEqual(g1, g2, places=7)

    def test_H2O_hessian(self):
        xyz_file, input_file, engrad_out, output_file = get_filenames("H2O_hess_client")
        hess_out = "H2O_hess_client.hess"

        write_xyz_file(xyz_file, WATER)
        write_input_file(
            filename=input_file,
            xyz_filename=xyz_file,
            charge=0,
            multiplicity=1,
            ncores=2,
            do_gradient=0,
            do_hessian=1,
        )
        run_uma(input_file, output_file)

        expected_num_atoms = 3
        expected_energy = -76.43349702138
        # Reference Hessian generated with oet_uma (uma-s-1p2, omol) on this geometry.
        expected_hessian = [
            0.27672228217,
            0.074667826295,
            -0.21202637255,
            -0.068091906607,
            -0.11263144761,
            -0.0047238990664,
            -0.20863038301,
            0.037963613868,
            0.21675026417,
            0.074667781591,
            0.48884168267,
            0.20776745677,
            -0.15132603049,
            -0.42307072878,
            -0.099027469754,
            0.076658241451,
            -0.065770953894,
            -0.10873997211,
            -0.21202640235,
            0.20776742697,
            0.33162361383,
            -0.027207927778,
            -0.13591310382,
            -0.05743002519,
            0.23923432827,
            -0.071854315698,
            -0.27419355512,
            -0.068091906607,
            -0.15132603049,
            -0.027207931504,
            0.062799669802,
            0.12229061127,
            0.014832817949,
            0.005292236805,
            0.029035428539,
            0.012375113554,
            -0.11263141036,
            -0.42307069898,
            -0.13591311872,
            0.12229058892,
            0.43660113215,
            0.13490189612,
            -0.0096591794863,
            -0.013530440629,
            0.0010112223681,
            -0.0047239041887,
            -0.099027492106,
            -0.057430028915,
            0.014832821675,
            0.13490191102,
            0.068063624203,
            -0.01010891702,
            -0.03587442264,
            -0.010633593425,
            -0.20863044262,
            0.076658241451,
            0.23923432827,
            0.0052922363393,
            -0.0096591776237,
            -0.010108918883,
            0.20333819091,
            -0.066999070346,
            -0.22912542522,
            0.037963625044,
            -0.065770953894,
            -0.071854308248,
            0.029035428539,
            -0.01353044156,
            -0.035874433815,
            -0.066999055445,
            0.079301394522,
            0.10772874206,
            0.21675029397,
            -0.10873997957,
            -0.27419355512,
            0.012375115417,
            0.0010112236487,
            -0.010633596219,
            -0.22912542522,
            0.10772874951,
            0.28482717276,
        ]

        try:
            num_atoms, energy, gradients = read_result_file(engrad_out)
        except Exception as e:
            raise FileNotFoundError(
                f"Error wrapper outputfile not found. Check {output_file} for details"
            ) from e

        self.assertEqual(num_atoms, expected_num_atoms)
        self.assertAlmostEqual(energy, expected_energy, places=7)
        # No gradient was requested, so none must be written
        self.assertEqual(gradients, [])

        try:
            hessian = read_hess_file(hess_out)
        except Exception as e:
            raise FileNotFoundError(
                f"Error Hessian outputfile not found. Check {output_file} for details"
            ) from e

        self.assertEqual(len(hessian), (3 * expected_num_atoms) ** 2)
        for h1, h2 in zip(hessian, expected_hessian):
            self.assertAlmostEqual(h1, h2, places=5)

        # Check symmetry
        ndim = 3 * expected_num_atoms
        for i in range(ndim):
            for j in range(ndim):
                self.assertAlmostEqual(hessian[i * ndim + j], hessian[j * ndim + i], places=5)

    def test_OH_anion_eng_grad(self):
        xyz_file, input_file, engrad_out, output_file = get_filenames("OH_anion_client")
        write_xyz_file(xyz_file, OH)
        write_input_file(
            filename=input_file,
            xyz_filename=xyz_file,
            charge=-1,
            multiplicity=1,
            ncores=2,
            do_gradient=1,
        )
        run_uma(input_file, output_file)
        expected_num_atoms = 2
        expected_energy = -75.80629576637
        expected_gradients = [
            -0.001069449353963,
            -0.003442365908995,
            -0.0009807788301259,
            0.001069449353963,
            0.003442365908995,
            0.0009807788301259,
        ]

        try:
            num_atoms, energy, gradients = read_result_file(engrad_out)
        except Exception as e:
            raise FileNotFoundError(
                f"Error wrapper outputfile not found. Check {output_file} for details"
            ) from e

        self.assertEqual(num_atoms, expected_num_atoms)
        self.assertAlmostEqual(energy, expected_energy, places=7)
        for g1, g2 in zip(gradients, expected_gradients):
            self.assertAlmostEqual(g1, g2, places=7)

    def test_OH_rad_eng_grad(self):
        xyz_file, input_file, engrad_out, output_file = get_filenames("OH_rad_client")
        write_xyz_file(xyz_file, OH)
        write_input_file(
            filename=input_file,
            xyz_filename=xyz_file,
            charge=0,
            multiplicity=2,
            ncores=2,
            do_gradient=1,
        )
        run_uma(input_file, output_file)
        expected_num_atoms = 2
        expected_energy = -75.74246624356
        expected_gradients = [
            0.001333198044449,
            0.004291299730539,
            0.001222655177116,
            -0.001333198044449,
            -0.004291299730539,
            -0.001222655177116,
        ]

        try:
            num_atoms, energy, gradients = read_result_file(engrad_out)
        except Exception as e:
            raise FileNotFoundError(
                f"Error wrapper outputfile not found. Check {output_file} for details"
            ) from e

        self.assertEqual(num_atoms, expected_num_atoms)
        self.assertAlmostEqual(energy, expected_energy, places=7)
        for g1, g2 in zip(gradients, expected_gradients):
            self.assertAlmostEqual(g1, g2, places=7)


if __name__ == "__main__":
    unittest.main()
