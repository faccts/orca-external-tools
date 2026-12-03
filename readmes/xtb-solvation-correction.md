# xTB solvation correction

**Note:** This feature is experimental and has not yet been systematically benchmarked. Results should therefore be interpreted with caution.

For methods that do not support implicit solvation, an xTB-based solvation correction can be applied using the `--xtb-solvent <solvent>` flag.
Here, `<solvent>` must match a solvent name available in the xtb program.
The correction is computed from additional xTB calculations in the gas phase and in the specified solvent. The resulting differences are used as additive solvation corrections to the energy, gradient, and Hessian of the underlying method.

This feature requires an xtb executable, which can be obtained from the [xTB GitHub repository](https://github.com/grimme-lab/xtb/releases).
By default, the `xtb` executable is searched for in the system's `PATH`. Alternatively, a custom executable can be specified using `--xtb-solvation-exe`.

## Arguments

| Argument | Values / Description | Default |
|---|---|---|
| `--xtb-solvent` | Solvent name (e.g., `water`, `thf`). Enables the xTB solvation correction. | Off |
| `--xtb-solvation-model` | Implicit solvation model: `alpb`, `gbsa`, or `cosmo`. | `cosmo` |
| `--xtb-solvation-method` | Method used to compute the solvation correction: `gfn2`, `gfn1`, or `gfnff`. | `gfn2` |
| `--xtb-solvation-exe` | Path to or name of the xTB executable. | Automatic detection |

## Examples

Apply a solvation correction for water using the default GFN2-xTB method with COSMO:

```bash
--xtb-solvent water
```

Use ALPB instead of COSMO:

```bash
--xtb-solvent water --xtb-solvation-model alpb
```

Use GFN1-xTB with GBSA and a custom xTB executable:

```bash
--xtb-solvent water --xtb-solvation-model gbsa --xtb-solvation-method gfn1 --xtb-solvation-exe /path/to/xtb
```