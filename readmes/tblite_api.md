# tblite

Two variants to drive GFN*n*-xTB calculations via [tblite](https://github.com/tblite/tblite) are supported. One can either call the `tblite` executable (`oet_tblite`) or use [tblite's Python API](https://tblite.readthedocs.io/en/latest/api/python.html) with `oet_tblite_api`, which calls the library in the same process and writes no scratch files to disk.
`oet_tblite_api` is recommended to be used with `oet_server`, because the server worker imports tblite once and keeps the calculator in memory, while `oet_tblite_api` imports tblite and numpy on each call.
The standalone script is possibly used best for testing purposes.

## Installation

The simplest install of Python bindings is achieved with the wheel from PyPI:

```bash
pip install -e '.[tblite_api]'
```

On Linux, it is recommended to build tblite from source, e.g., with an OpenBLAS backend. The Linux wheel of tblite 0.8.0 contains the reference BLAS and LAPACK 3.8.0 from netlib, which are not tuned for the processor. The macOS arm64 wheel already contains OpenBLAS, so a source build on macOS changes little.

Building tblite from source and installing the Python bindings is explained in the following steps (see also the [tblite install instructions](https://tblite.readthedocs.io/en/latest/installation.html)).

> [!NOTE]
> The virtual environment where OET is installed should already be activated (`source <path_to_venv>/bin/activate`).

1. Set the compilers and the location of OpenBLAS. Use the C and C++ compilers of the same GCC as `gfortran`, so that all parts use one OpenMP runtime:
   ```bash
   export FC=gfortran CC=gcc CXX=g++
   export PKG_CONFIG_PATH=/path/to/openblas/lib/pkgconfig:$PKG_CONFIG_PATH
   ```
   If your OpenBLAS has no `openblas.pc`, `PKG_CONFIG_PATH` has no effect. Then set `LIBRARY_PATH=/path/to/openblas/lib` instead.

   On macOS with Homebrew, use (change 16 to your GCC version):
   ```bash
   export FC=gfortran-16 CC=gcc-16 CXX=g++-16
   export PKG_CONFIG_PATH=$(brew --prefix openblas)/lib/pkgconfig
   ```

2. If tblite is already installed, for example from the `tblite_api` extra, remove it. Otherwise pip keeps it and builds nothing:
   ```bash
   pip uninstall -y tblite
   ```
3. Build and freshly install tblite:
   ```bash
   pip install tblite==0.8.0 --no-binary tblite --no-cache-dir \
       -Csetup-args=-Dtblite:lapack=openblas \
       -Csetup-args=-Dmulticharge:lapack=openblas \
       -Csetup-args=-Ddftd4:lapack=openblas \
       -Csetup-args=-Dddx:lapack=openblas
   ```

   We use `--no-binary tblite`, to build from the source distribution, `--no-cache-dir` to stop pip from using a tblite that it built before (e.g. with a different BLAS). `-Csetup-args=-D<project>:lapack=openblas` sets the LAPACK library for the respective (sub-)projects. If meson finds HDF5, tblite links it. OET does not use HDF5. To remove this run-time dependency, add `-Csetup-args=-Dtblite:hdf5=disabled`.

> [!CAUTION]
> Do not install or upgrade OET with the `tblite_api` extra after a source build, for example with `pip install -U '.[tblite_api]'`.
> pip can then replace your build with the wheel from PyPI.

> [!TIP]
> To check that tblite uses OpenBLAS, run:
> ```bash
> ldd "$(python -c 'import tblite._libtblite as m; print(m.__file__)')" | grep -E 'blas|lapack|omp'
> ```
> On macOS, use `otool -L` in place of `ldd`. If `ldd` shows `not found` for OpenBLAS, add its `lib` directory to `LD_LIBRARY_PATH`. Set it also in the shell or job script that starts `oet_server`, otherwise the import of tblite fails.

## Supported Flags

| Flag | Default | Effect |
|------|---------|--------|
| `--method {gfn1,gfn2,ipea1}` | `gfn2` | GFN*n*-xTB method. |
| `--accuracy X` | tblite default (1.0) | SCC threshold. |
| `--max-iter N` | tblite default (250) | Maximum number of SCC iterations. |
| `--restart`, `--no-restart` | on | Use the converged density of the previous call in the same directory as the SCF guess, as xtb does with `xtbrestart`. Has an effect only in server mode. |

## Threads

tblite uses OpenMP. If `libtblite` is linked against a threaded MKL, MKL reads `MKL_NUM_THREADS` before `OMP_NUM_THREADS`. OpenBLAS reads `OPENBLAS_NUM_THREADS` if it uses pthreads, and `OMP_NUM_THREADS` if it uses OpenMP. On Linux, a numpy from pip also brings OpenBLAS with its own thread pool. These libraries read the variables only when they load. Thus, in server mode, set them before you start the server:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    oet_server tblite_api -n 8 -b 127.0.0.1:8888
```

On macOS, numpy from pip uses Apple Accelerate. Accelerate ignores these variables. This is usually not a problem, because numpy only passes arrays to tblite, and does no linear algebra. tblite itself does not use Accelerate. The macOS wheel and a source build with `lapack=openblas` both use OpenBLAS.

On macOS, do not load two different OpenMP runtimes into one process, for example `libgomp` of GCC and `libomp` of LLVM, because this can lead to conflicts.

## Examples

### Use with server 

First, start the server with the tblite Python API calculator:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    oet_server tblite_api -n 8 -b 127.0.0.1:8888
```

Then, point ORCA to `oet_client`. In this exemplary GOAT run, each worker gets one core:

```
! ExtOpt GOAT
%method
  ProgExt "/full/path/to/oet_client"
  Ext_Params "-b 127.0.0.1:8888 --method gfn2"
end
%pal nprocs 8 end
* xyzfile 0 1 coord.xyz
```

### Standalone use

ORCA calls `oet_tblite_api` directly. No server is needed, and `-b` is not used:

```
! ExtOpt Opt
%method
  ProgExt "/full/path/to/oet_tblite_api"
  Ext_Params "--method gfn2"
end
* xyzfile 0 1 coord.xyz
```
