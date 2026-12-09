# Changelog

## [2.2.0] - 2026-12-08

### Added
- tblite calculator (`oet_tblite`), which runs the [tblite](https://github.com/tblite/tblite)
  executable for energies and gradients. The executable can be set with `-e/--exe`
  ([#49](https://github.com/faccts/orca-external-tools/pull/49))
- Hessian calculations (requires ORCA 7.0). ORCA can request a Cartesian Hessian through the input
  file, and OET writes it to a `.hess` file. Supported by AIMNet2, MACE, UMA, xTB and MOPAC. Other
  calculators stop with an error if a Hessian is requested
  ([#52](https://github.com/faccts/orca-external-tools/pull/52))
- MACE: `-c/--cachedir` sets the directory for downloaded model files. By default they are now stored
  in the OET assets directory instead of `~/.cache/mace`, as for UMA and AIMNet2
  ([#64](https://github.com/faccts/orca-external-tools/pull/64))
- MACE: `--download-only` downloads the selected model without running a calculation
  ([#64](https://github.com/faccts/orca-external-tools/pull/64))

### Changed
- UMA: the default model is now `uma-s-1p2` (previously `uma-s-1p1`) ([#61](https://github.com/faccts/orca-external-tools/pull/61))
- Results (energy, gradient, Hessian) are checked before they are written for ORCA, so invalid
  results cause an error instead of reaching ORCA silently
  ([#52](https://github.com/faccts/orca-external-tools/pull/52))
- Server: the error message is clearer when the server has to shut down, e.g. because it ran out of
  memory ([#54](https://github.com/faccts/orca-external-tools/pull/54))
- The minimum `fairchem-core` version for UMA is now 2.17.0 (needed for Hessians)
  ([#52](https://github.com/faccts/orca-external-tools/pull/52))
- `numpy` is now an explicit dependency of the `mace` extra
  ([#59](https://github.com/faccts/orca-external-tools/pull/59))

### Fixed
- AIMNet2, MACE and UMA: the number of cores requested by ORCA is now set before the model is loaded,
  so model initialization also uses the requested cores instead of the PyTorch default
  ([#62](https://github.com/faccts/orca-external-tools/pull/62))
- Server: when a calculator ended its process (via `sys.exit()`), the server sent no answer and the
  client waited forever. The failure is now sent to the client, which exits with a non-zero exit code
  ([#53](https://github.com/faccts/orca-external-tools/pull/53))

## [2.1.0] - 2026-11-02

### Added
- MACE calculator (`oet_mace`) for the [MACE](https://github.com/ACEsuit/mace) machine-learning
  potentials. It supports the MACE-OMOL (default) and MACE-MP suites (`--suite`), model selection
  (`--model`), CPU or CUDA (`--device`), and optional DFT-D3 dispersion for MACE-MP
  ([#22](https://github.com/faccts/orca-external-tools/pull/22))
- AIMNet2: support for aimnet 0.2, with new options for model compilation, the members of a model
  ensemble, long-range Coulomb handling and DFT-D3 dispersion. Which elements are supported is now
  checked against the selected model instead of a fixed list. The default model stays `aimnet2`, and
  `aimnet2-2025` can be selected ([#38](https://github.com/faccts/orca-external-tools/pull/38))
- UMA and AIMNet2: `--download-only` downloads the model files without running a calculation
  ([#46](https://github.com/faccts/orca-external-tools/pull/46))
- UMA: `--compile` turns on model compilation (`torch.compile`, server mode only). It is now off by
  default, which avoids the start-up overhead ([#47](https://github.com/faccts/orca-external-tools/pull/47))
- `run_tests.py` runs the integration tests. It either sets up the OET installations it needs or
  tests an existing installation ([#46](https://github.com/faccts/orca-external-tools/pull/46))

### Changed
- AIMNet2 now uses the maintained `aimnet` package ([aimnetcentral](https://github.com/isayevlab/aimnetcentral)),
  which gives access to all of its models ([#34](https://github.com/faccts/orca-external-tools/pull/34))
- AIMNet2 now requires `aimnet>=0.2,<0.3` ([#38](https://github.com/faccts/orca-external-tools/pull/38))
- MLatom now requires version 3.12.0 or newer (previously 2.0.3)
  ([#40](https://github.com/faccts/orca-external-tools/pull/40))
- Installation: the requirements of the optional calculators moved into `pyproject.toml` as extras,
  and `install.py` was cleaned up ([#42](https://github.com/faccts/orca-external-tools/pull/42))
- Updated Ruff and adapted the code to its additional checks
  ([#45](https://github.com/faccts/orca-external-tools/pull/45))

### Fixed
- UMA stopped working with `setuptools` 82 and newer, because `fairchem-core` still uses the removed
  `pkg_resources`. The UMA extra now installs `setuptools<82`
  ([#31](https://github.com/faccts/orca-external-tools/pull/31))
- Server: worker processes are now started with `spawn`, so calculators can use CUDA in server mode
  ([#29](https://github.com/faccts/orca-external-tools/pull/29))
- UMA no longer warns about missing model files when they are present
  ([#29](https://github.com/faccts/orca-external-tools/pull/29))
- UMA offline mode did not prevent downloads, because the HuggingFace environment variable was set
  too late. Downloads are now blocked directly
  ([#51](https://github.com/faccts/orca-external-tools/pull/51))
- xTB: additional command line arguments (e.g. for a solvation model) are now passed after the
  structure file, as xTB expects ([#36](https://github.com/faccts/orca-external-tools/pull/36))
- xTB: errors are now raised as exceptions instead of ending the process, so they are handled
  properly, also in server mode ([#47](https://github.com/faccts/orca-external-tools/pull/47))
- MLatom: `oet_mlatom` now also finds the MLatom executable in OET's own virtual environment, not only
  in `$PATH` ([#40](https://github.com/faccts/orca-external-tools/pull/40))
- AIMNet2: numerical frequency calculations (NumFreq) now work. The number of threads is set for
  every calculation instead of being fixed when the model is loaded
  ([#47](https://github.com/faccts/orca-external-tools/pull/47))
- The XYZ input file is now found when ORCA runs in a directory other than the current one
  ([#43](https://github.com/faccts/orca-external-tools/pull/43))
- Server: the original working directory is restored when a calculation fails
  ([#47](https://github.com/faccts/orca-external-tools/pull/47))

## [2.0.0] - 2025-12-17

### Added
- Nox-based code quality checks (formatting, linting, type and spell checks) in the pull request
  workflow ([#25](https://github.com/faccts/orca-external-tools/pull/25))

### Changed
- Complete overhaul for stability, efficiency and maintainability
  ([#23](https://github.com/faccts/orca-external-tools/pull/23)):
  - OET is now one installable Python package (`oet`), installed into its own virtual environment
    with `install.py`. This also makes upgrades straightforward.
  - Each calculator has its own `oet_<method>` script (e.g. `oet_xtb`, `oet_uma`). All calculators
    share one base class, so new methods can be added with little code.
  - A single server/client pair (`oet_server`, `oet_client`) works for all methods. The server loads
    calculators on demand.

### Removed
- The separate per-method scripts of 1.0.0 (e.g. `aimnet2.sh`, `uma.sh`, `*client.sh`/`*server.sh`,
  `mlatom4orca.py`), replaced by the `oet_*` scripts ([#23](https://github.com/faccts/orca-external-tools/pull/23))

### Fixed
- UMA tests check that the model files are present and download them if needed ([#27](https://github.com/faccts/orca-external-tools/pull/27))