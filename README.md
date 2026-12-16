# orca-external-tools

This repository contains wrapper scripts compatible with the `otool_external` interface in ORCA.
The scripts call an external program, which computes the energy and gradient of a system, 
then pass this information back to ORCA for use in optimization, NEB, GOAT, MD, etc.

## Available calculators

| Script | Method | Requires | Hessian | Options |
|---|---|---|---|---|
| `oet_aenet` | [aenet](http://ann.atomistic.net) | `predict.x` program and network files | No | `oet_aenet --help` |
| `oet_aimnet2` | [AIMNet2](https://github.com/isayevlab/aimnetcentral) | `-e aimnet2` | Yes | `oet_aimnet2 --help` |
| `oet_gxtb` | [g-xTB](https://github.com/grimme-lab/g-xTB) | `gxtb` program | No | `oet_gxtb --help` |
| `oet_mace` | [MACE](https://github.com/ACEsuit/mace) | `-e mace` | Yes | `oet_mace --help` |
| `oet_mlatom` | [MLatom](http://mlatom.com) | `-e mlatom` | No | `oet_mlatom --help` |
| `oet_mopac` | [MOPAC](https://github.com/openmopac/mopac) | `mopac` program | Yes | `oet_mopac --help` |
| `oet_tblite` | [tblite](https://github.com/tblite/tblite) | `tblite` program | No | `oet_tblite --help` |
| `oet_uma` | [UMA](https://github.com/facebookresearch/fairchem) | `-e uma` | Yes | `oet_uma --help` |
| `oet_xtb` | [xtb](https://github.com/grimme-lab/xtb) | `xtb` program | Yes | `oet_xtb --help` |

All calculators provide energies and gradients.
Programs must be installed separately and be in your `PATH`, or be given with the script's `--exe` option.
Entries like `-e mace` are options of `install.py`, see below.

## Installation

Use the `install.py` to install the scripts. 
It will create a virtual environment, whose path should later on not be changed due to scripts linking the absolute path. 
The installation name and path of the virtual environment can be set upon installation:

```
python install.py --venv-dir <path/to/venv/dir/>
```

If you want to use AIMNet2, MACE, MLatom or UMA, add `-e aimnet2`, `-e mace`, `-e mlatom` or `-e uma` to additionally install the required dependencies. 
As these dependencies may not be compatible with each other, 
we recommend creating separate installations for each by specifying different virtual environment and script directories, e.g.:

```
python install.py -e uma --venv-dir .venv_uma --script-dir bin_uma
```

After installation, you should have a directory called `bin` (by default)
which contains all wrapper scripts that are usable out of the box. 
They may be moved and renamed freely as long as the original virtual environment stays in place. 
You can also modify the path to these scripts upon installation with the `--script-dir path/to/scripts/` keyword. 
If you want to have multiple installations, e.g., to use UMA as well as AIMNet2, 
be careful to provide different script paths to avoid overwriting.

The minimum Python version is currently 3.11.

### Testing
To test your installation, you can use the provided `run_tests.py` script.
It takes over the execution of tests located in the `tests` directory.
The basic usage is

```
python run_tests.py <name_of_the_test> --bin-dir <name_of_the_bin_dir>
```

where `--bin-dir` is used to define the directories with the `oet_` scripts. 
If `--bin-dir` is not used, the script will install OET with the required extras.
It is also possible to run multiple tests by adding multiple `<name_of_the_test>`.

## Usage

### ORCA 5
A link named `otool_external` must be created in the ORCA executables directory, 
which points to the chosen script.
Optional arguments are not supported, so additional wrappers or hard-coded modifications may be necessary.

### ORCA 6
In addition to the `otool_external` route which is backwards-compatible,
it is also possible to set the full path to the chosen script via the environment variable `EXTOPTEXE`,
or via the ORCA input:
``` 
%method
  ProgExt "/full/path/to/script"
  Ext_Params "optional command line arguments"
end
```

For example, a geometry optimization with MOPAC:
```
! ExtOpt Opt PAL4
%method
  ProgExt "/full/path/to/bin/oet_mopac"
  Ext_Params "--method PM7"
end
* xyzfile 0 1 molecule.xyz
```
The keyword `ExtOpt` can be combined with other tasks, e.g. `NEB-TS` or `GOAT`.

### Server
For MLIPs like AIMNet2, MACE and UMA, we recommend to use a server/client combination, 
as the calculations will otherwise take significantly longer,
due to heavy imports of dependencies like `torch`. 
Therefore, start a calculation server with the `oet_server` script, e.g., `oet_server aimnet2`. 
It will handle the single-point and gradient calculations and can remain active for multiple ORCA runs. 
The number of cores it is allowed to use can be specified with `-n <integer>`. 
In your ORCA input, you then have to specify the `oet_client` as `ProgExt`. 
It will forward all the calculation requests to the server. 
If you want to keep multiple servers running for different types of calculations, 
you have to specify different ports for the server and clients with the `-b <hostname>:<port>` keyword. 
Provide the keyword to the client via the ORCA input line `Ext_Params "-b <hostname>:<port>"`.

Options of the calculator, such as the model or device, also belong in `Ext_Params` of the client. 
`oet_server` only accepts its own options and ignores others with a warning. 
Note that `-m` of `oet_server` sets the memory per thread, not the model.

`-n` is also the maximum number of parallel calculations. Each may load its own copy of the model, 
so make sure that the GPU memory is sufficient.

For example, start the server with 4 cores from the script directory or with its full path:
```
oet_server uma -n 4 -b 127.0.0.1:8888
```
and use it in ORCA:
```
! ExtOpt Opt PAL4
%method
  ProgExt "/full/path/to/bin_uma/oet_client"
  Ext_Params "-b 127.0.0.1:8888 -m uma-s-1p2 -d cuda"
end
* xyzfile 0 1 molecule.xyz
```

### AIMNet2 options

`oet_aimnet2` and, when using `oet_server aimnet2`, the client accept model-selection
and performance flags specific to AIMNet2. See
[`readmes/aimnet2.md`](readmes/aimnet2.md) for the full reference: model
families and when to use which, open-shell / biradical caveats,
performance flags (`--compile`, `--nb-threshold`, `--ensemble-member`),
long-range Coulomb (`--coulomb-method`, `--coulomb-cutoff`), DFT-D3
flags, GPU server deployment notes, and complete ORCA-input examples.

### MACE options

`oet_mace` and, when using `oet_server mace`, the client accept model-selection
and performance flags specific to MACE. See
[`readmes/mace.md`](readmes/mace.md) for further details.

### UMA options

`oet_uma` and, when using `oet_server uma`, the client accept the options described in
[`readmes/uma.md`](readmes/uma.md), which also explains how to get access to the models.

### Troubleshooting

- **The external program is not found:** add it to your `PATH` or give its full path with `--exe` in `Ext_Params`.
- **`does not support Hessian calculations`:** choose a calculator with Hessian support from the table above.
- **`Connection error` from `oet_client`:** check that the server is running and that both use the same `-b <hostname>:<port>`.
- **`Requested N cores but only M total available`:** start the server with at least as many cores (`-n`) as ORCA requests. The default is 1.
- **UMA model files cannot be downloaded:** you need access on Hugging Face, see [`readmes/uma.md`](readmes/uma.md).
- **Compute nodes have no internet access:** download the model files beforehand with `--download-only`, available for `oet_aimnet2`, `oet_mace` and `oet_uma`. For `oet_uma`, also add `--offline` to the calculation to prevent any download attempt.

## Interface

All scripts must be executable as:
```
scriptname <basename_EXT.extinp.tmp> [args]
```
where `basename_EXT.extinp.tmp` is the name of an input file generated 
by ORCA (see below) and `args` are optional command line arguments.
The latter can be provided in the ORCA input file (starting with ORCA 6) 
and are directly passed to the external script.

### Input syntax
The `extinp` file has the following format:
```
basename_EXT.xyz # xyz filename: string, ending in '.xyz'
0 # charge: integer
1 # multiplicity: positive integer
1 # NCores: positive integer
0 # do gradient: 0 or 1
pointcharges.pc # point charge filename: string (optional)
0 # do Hessian: 0 or 1 (optional)
```
Comments from `#` until the end of the line should be ignored.

The file `basename_EXT.xyz` will also be present in the working directory with standard XYZ format:
```
<NAtoms>
comment line
<Element> <X> <Y> <Z>
...
```

### Output syntax
The script must generate a file called `basename_EXT.engrad` using the same `basename` as the XYZ file. 
This file must have the following format:
```
#
# Number of atoms: must match the XYZ
#
3
#
# The current total energy in Eh
#
-5.504066223730
#
# The current gradient in Eh/bohr: Atom1X, Atom1Y, Atom1Z, Atom2X, etc.
#
-0.000123241583
0.000000000160
-0.000000000160
0.000215247283
-0.000000001861
0.000000001861
-0.000092005700
0.000000001701
-0.000000001701
```
In ORCA 5, exactly 3 comment lines must be present between entries (as above).
In ORCA 6, comments from `#` until the end of the line are ignored, 
as are the (now optional) comment-only lines.

The script may also print relevant output to STDOUT and/or STDERR. 
STDOUT will either be printed in the ORCA standard output, 
or redirected to a temporary file and removed afterwards,
depending on the type of job and ORCA output settings.

#### Hessian file
Starting with ORCA 7, the Hessian may be requested in the input file.
If so, the script must also generate a file called `basename_EXT.hess` with the minimal contents:
```
$orca_hessian_file

# Raw Cartesian Hessian in atomic units.
$hessian
9
                    0                  1                  2                  3                  4
    0      2.4309659100E-01   7.4547259000E-02  -1.8841559650E-01  -6.0829219500E-02  -1.0430097640E-01
    1      7.4547259000E-02   4.1724966000E-01   1.7138810660E-01  -1.3382120690E-01  -3.6300802930E-01
    2     -1.8841559650E-01   1.7138810660E-01   2.7919598840E-01  -1.9773597200E-02  -1.1150718580E-01
    3     -6.0829219500E-02  -1.3382120690E-01  -1.9773597200E-02   5.3590756900E-02   1.0648762350E-01
    4     -1.0430097640E-01  -3.6300802930E-01  -1.1150718580E-01   1.0648762350E-01   3.7848104580E-01
    5     -2.6203284000E-03  -8.3366926900E-02  -4.5944037800E-02   1.0791008500E-02   1.1841363580E-01
    6     -1.8226737150E-01   5.9273947900E-02   2.0818919380E-01   7.2384626000E-03  -2.1866471000E-03
    7      2.9753717400E-02  -5.4241630700E-02  -5.9880920800E-02   2.7333583400E-02  -1.5473016500E-02
    8      1.9103592490E-01  -8.8021179700E-02  -2.3325195060E-01   8.9825888000E-03  -6.9064499000E-03
                    5                  6                  7                  8
     0     -2.6203284000E-03  -1.8226737150E-01   2.9753717400E-02   1.9103592490E-01
     1     -8.3366926900E-02   5.9273947900E-02  -5.4241630700E-02  -8.8021179700E-02
     2     -4.5944037800E-02   2.0818919380E-01  -5.9880920800E-02  -2.3325195060E-01
     3      1.0791008500E-02   7.2384626000E-03   2.7333583400E-02   8.9825888000E-03
     4      1.1841363580E-01  -2.1866471000E-03  -1.5473016500E-02  -6.9064499000E-03
     5      5.8519839600E-02  -8.1706801000E-03  -3.5046708900E-02  -1.2575801700E-02
     6     -8.1706801000E-03   1.7502890890E-01  -5.7087300800E-02  -2.0001851370E-01
     7     -3.5046708900E-02  -5.7087300800E-02   6.9714647200E-02   9.4927629600E-02
     8     -1.2575801700E-02  -2.0001851370E-01   9.4927629600E-02   2.4582775230E-01

$end
```

The file consists of keyword lines starting with `$`,
each of which may require a value in a specific format, followed by an empty line.
The first keyword must be `$orca_hessian_file` and the last `$end`, neither of which has a value.

The other mandatory key is `$hessian`, which must be followed by the size of the Hessian matrix ($3 N_\text{Atoms}$).
The next lines are the raw Cartesian Hessian in atomic units, stored as a full symmetric matrix,
with rows and columns in the same order as the gradient (Atom1X, Atom1Y, Atom1Z, Atom2X, etc.).
Rows and columns are numbered, starting from 0, as in the example above.
Each line contains 5 matrix columns (and the row index), except in the last block of columns.

Comments are only allowed between sections and must start with `#`.
Additional keywords like `$atoms`, `$vibrational_frequencies`, `$dipole_derivatives`, `$ir_spectrum`, etc.
are allowed but ignored by ORCA.


# License
## Open Source License
This open source project is released publicly under the following open source license: `GPL-3.0`. 
This license governs all public releases of the code and allows anyone to use, modify, 
and distribute the project freely, in accordance with its terms.
## Proprietary License
The program, including all contributions, may also be included in our proprietary software products under a commercial license. 
This enables us to:
- Combine open source and closed source components into a single product,
- Offer the project under alternative licensing terms to customers with specific commercial needs,
- Ensure open source compliance for all public parts, while simplifying license obligations in private or embedded distributions.

## Contributor License Agreement (CLA)
To maintain this licensing model, all contributors must sign our Contributor License Agreement (CLA). 
This CLA is an adapted industry-standard CLA (Apache CLA) with minor modifications. 
By signing the CLA, you
- Retain ownership of your contributions,
- Grant us a non-exclusive license to use, sublicense, relicense and distribute your contributions 
  under both open source and proprietary terms.

## We use a two-part CLA system:
- [Individual CLA (ICLA) for personal contributions](CLA.md),
- Corporate CLA (CCLA) for contributions made on behalf of an employer (available upon request to info@faccts.de).
