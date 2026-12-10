# AI4S Models

[FengWu](fengwu/README.md) provides global medium-range weather training and forecasting. The unified source release is **1.0.10** (`unified-multiplatform-milestone-20261026`). Prepare the qualified vendor runtime and site configuration, ERA5 input data, normalization statistics, and the weights required by the selected workflow.

Start with the [FengWu run and maintenance guide](docs/fengwu-ai4s-usage-20261210.md) for entry points, configuration, and result checks. The [three-card instructions](fengwu-ddp3-training-config.md) cover the separate DDP experiment.

## Validation records

The unified release passed 40-step inference and 400-epoch single-device training on NVIDIA H100, Huawei Ascend 910C, Hygon BW1101/gfx938, MetaX C550, Moore Threads MTT S5000, and T-Head PPU-ZW810E. See the [six-platform results](docs/fengwu-ai4s-completed-results-20261028.md) and [machine-readable evidence](docs/fengwu-ai4s-completed-results-20261028.json). The H100 single-device reference uses [the measured run on node 41](docs/fengwu-h100-long-completed-results-20261030.md) with FlagGems off.

- [Domestic site deployment and qualification](docs/fengwu-ai4s-redeployment-20261026.md) · [structured evidence](docs/fengwu-ai4s-redeployment-20261026.json)
- [H100 pair deployment](docs/fengwu-h100-pair-deployment-results-20261030.md) · [October 28 node 152 preparation](docs/fengwu-h100-ai4s-deployment-20261028.md)
- [Optimizations against UniCodeVersion1.0](docs/fengwu-all-optimizations-vs-unicode1-20261028.md) · [Word report](docs/fengwu-all-optimizations-vs-unicode1-20261028.docx) · [file-level evidence](docs/fengwu-optimization-evidence-20261028/README.md)

## Layout

| Path | Contents |
| --- | --- |
| `fengwu/` | Model release source, training and inference entry points, shared runtime, and the maintenance source for the project supplement in `fengwu_gems/`. See the [Git deployment workflow](fengwu/docs/deploy-from-git.md). |
| [`FlagGems/`](FlagGems/README.md) | Standalone source bundle for offline deployment. `bases/` holds the five pinned vendor source trees. `supplement/fengwu_gems/` is the matching delivery copy of the project supplement. `reproduction/fg/` holds the vendor-base rebuild patches and locks. |
| `deployment/` | Dated deployment and restoration kits. The [October 26 kit](deployment/fengwu-1.0.10-20261026/README.md) retains its matching `fg/` snapshot. The [H100 pair kit](deployment/h100-pair-20261030/README.md) contains the node-specific entry points and restoration records. |
| `docs/` | Run guides and dated device validation records. Use the links above for the exact node, runtime, and run. |

## Conventions

Each model subfolder should be independently runnable and follow these guidelines:

1. **Self-contained** — keep code, configs, and dependency declarations inside the model's own folder. Avoid cross-model imports.
2. **Documented** — include a `README.md` covering the task, data, how to train, and how to run inference.
3. **Reproducible** — pin dependencies (`requirements.txt`, `environment.yml`, or `pyproject.toml`) and document the Python/CUDA versions used.
4. **Training-ready** — provide a clear training entry point and config, e.g. `scripts/train.sh` or `python -m src.train --config configs/train.yaml`.
5. **Inference-ready** — provide a clear inference entry point, e.g. `scripts/infer.sh` or `python -m src.infer --checkpoint <path>`.
6. **Weights & data** — keep large checkpoints and datasets out of git (use `.gitignore`); document where to download or how to regenerate them.
7. **Multi-platform** — the same codebase must run on all six accelerators. Take a
   `--device` argument (never hard-code `cuda`), document the actual vendor backend
   used for validation, and confirm every item in the acceptance checklist of
   the [Multi-Platform User Guide](docs/multi-platform-guide.md).

## Adding a New Model

```bash
# from within the ai4s/ directory
mkdir my-model
cd my-model
# add your code, configs, and a README.md following the conventions above
```

Then verify that a fresh checkout can both train and run inference before committing.

## License

See the [LICENSE](../LICENSE) file at the repository root.
