# UMA ExtTool for ORCA

Wrapper around the [UMA models](https://huggingface.co/facebook/UMA) from
[fairchem](https://github.com/facebookresearch/fairchem) to use ORCA's `otool_external` interface.
For installation and server/client basics see the main [README](../README.md).

## Access to the models

The model files are only available after requesting access on Hugging Face and logging in on the computer that downloads them.
See the [fairchem instructions](https://fair-chem.github.io/core/install.html#access-to-gated-models-on-huggingface).

## Arguments

| Argument | Values / Description | Default |
|---|---|---|
| `-t, --task` | UMA task, e.g. `omol` for molecules. `oet_uma --help` lists all tasks | `omol` |
| `-m, --model` | UMA base model. `oet_uma --help` lists all models | `uma-s-1p2` |
| `-d, --device` | `cpu` or `cuda` | `cpu` |
| `-c, --cachedir` | Directory to store downloaded model files in. Can also be set with the environment variable `FAIRCHEM_CACHE_DIR` | `oet/assets/fairchem` |
| `--compile` | Enable `torch.compile`. Only useful with the server. Do not use with NEB, OptTS or IRC. Ignored for Hessians | Off |
| `--download-only` | Only download the model files, then exit (no input file needed) | Off |
| `-o, --offline` | Never connect to the internet. Fails if the model files are missing | Off |

With `oet_server uma`, pass these arguments to `oet_client`, not to the server.

## Model files

To download a model before running calculations, e.g. on a cluster node with internet access:

```
oet_uma --download-only -m uma-s-1p2
```

Use the same model and cache directory for the calculations and add `--offline`:

```
! ExtOpt Opt
%method
  ProgExt "/full/path/to/oet_uma"
  Ext_Params "-m uma-s-1p2 --offline"
end
* xyzfile 0 1 molecule.xyz
```
