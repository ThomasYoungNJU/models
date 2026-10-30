# AI4S Models

FengWu unified source release: **1.0.10 / unified-multiplatform-milestone-20261026**.
Training, inference and the project FlagGems supplement share one source manifest.
The [FlagGems source bundle](FlagGems/README.md) packages the common1.0.10 project supplement and exact per-platform vendor bases with source locks and verification/export scripts; vendor upstream commits remain platform specific, and H100 keeps FlagGems off.
As of 2026-10-30, H100 primary152 and new secondary41 share `/public-mixed/yanglei/Ai4s`, with FlagGems off. Secondary41 passed CPU73, cold/warm40-step inference, the original34-field240h gate and3-epoch training/loss/checkpoint checks. Its400-epoch run `h10041_long_20261030_v1` completed successfully and passed the original full400-epoch train/validation loss gate, final checkpoint finite/optimizer checks and refresh policy. See [the completed H100 training results and measured six-platform MFU](docs/fengwu-h100-long-completed-results-20261030.md). Primary152 retains CPU qualification; its occupied GPUs and missing personal-container GPU injection require separate acceptance before use. See [the current pair deployment and results](docs/fengwu-h100-pair-deployment-results-20261030.md), [pair restoration evidence](deployment/h100-pair-20261030/README.md), and [the dated primary152 preparation](docs/fengwu-h100-ai4s-deployment-20261028.md).
See [the FengWu README](fengwu/README.md) and [Git deployment workflow](fengwu/docs/deploy-from-git.md).
As of 2026-10-28, all five domestic Ai4s 400-epoch runs have completed and passed the original full-loss gate and final checkpoint validation. See [the unified inference/training results](docs/fengwu-ai4s-completed-results-20261028.md) and [structured evidence](docs/fengwu-ai4s-completed-results-20261028.json).
See [the actual deployment results](docs/fengwu-ai4s-redeployment-20261026.md), [machine-readable evidence](docs/fengwu-ai4s-redeployment-20261026.json) and [the pinned FG base reconstruction kit](deployment/fengwu-1.0.10-20261026/README.md).

See [all optimizations versus the supplied UniCodeVersion1.0](docs/fengwu-all-optimizations-vs-unicode1-20261028.md), the [Word report](docs/fengwu-all-optimizations-vs-unicode1-20261028.docx) and [file-level evidence](docs/fengwu-optimization-evidence-20261028/README.md). The report opens with the five active model and FlagGems code locations.

A collection of **AI for Science (AI4S)** models. This directory hosts multiple, independent model repositories. Each model lives in its own subfolder and is self-contained, so that both **training** and **inference** work out of the box.

Every model must run training **and** inference on all six supported accelerator
families — NVIDIA, Huawei Ascend (华为昇腾), MetaX (沐曦), Hygon DCU (海光),
T-Head PPU (平头哥), and Moore Threads (摩尔线程). See the
[Multi-Platform User Guide](docs/multi-platform-guide.md) for detailed,
step-by-step setup and run instructions for each.

## Available models

| Model | Task | Platforms |
|---|---|---|
| [FengWu](fengwu/README.md) | Global medium-range weather training and 40-step inference | NVIDIA H100, Huawei Ascend 910C, Hygon BW1101/gfx938, MetaX C550, Moore Threads MTT S5000, T-Head PPU-ZW810E |

## Layout

```
ai4s/
├── README.md            # this file
├── <model-a>/           # one self-contained model
│   ├── README.md        # model-specific docs
│   ├── requirements.txt # (or environment.yml / pyproject.toml)
│   ├── configs/         # training & inference configs
│   ├── data/            # data or data-download scripts
│   ├── src/             # model, dataset, and utility code
│   ├── scripts/         # train.sh / infer.sh entry points
│   ├── checkpoints/     # saved weights (usually git-ignored)
│   └── ...
├── <model-b>/
└── ...
```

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
