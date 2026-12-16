# MACE ExtTool for ORCA

Wrapper around MACE calculators to use ORCA's `otool_external` interface.

- Suites: `mace-mp` (Materials Project) and `mace-omol` (OMOL foundation model)
- Extras: `dispersion` (MP only), `default_dtype` (`float32` or `float64`), optional `device`, and `head` for advanced MP heads.

## Arguments

| Category | Argument | Values / Description | Default |
|---|---|---|---|
| Common | `-s, --suite` | `mp` or `omol` | `omol` |
| Common | `-m, --model` | Model spec or local path. MP examples: `medium-mpa-0`, `medium`, `small`; OMOL: `extra_large` or local path | — |
| Common | `--default-dtype` | `float32` (MD speed) or `float64` (optimization accuracy) | `float64` |
| Common | `-d, --device` | Compute device, `cpu` or `cuda` | `cpu` |
| Common | `--compile` | Enable torch.compile using MACE's default compilation mode. Ignored for Hessians | Off |
| Common | `-c, --cachedir` | Directory to store downloaded model files in | `oet/assets/mace` |
| Common | `--download-only` | Only download the model files for the given suite and model into the cache directory, then exit (no input file needed) | Off |
| MP only | `--dispersion` | Enable D3 dispersion correction. Requires the package `torch_dftd`, which is not installed by default | Off |
| MP only | `--damping` | Advanced dispersion damping controls | — |
| MP only | `--dispersion-xc` | Exchange-correlation functional for dispersion | — |
| MP only | `--dispersion-cutoff` | Dispersion cutoff distance | — |
| MP only | `--head` | MACE head selection for multi-head variants | — |

With `oet_server mace`, pass these arguments to `oet_client`, not to the server.

## Model files

Downloaded model files are stored in `oet/assets/mace` inside the installation, or in the directory given with `-c, --cachedir`.
To download a model before running calculations, e.g. on a cluster node with internet access, use `oet_mace --download-only` with the same suite, model and cache directory, e.g. `oet_mace --download-only -s mp -m medium`.
