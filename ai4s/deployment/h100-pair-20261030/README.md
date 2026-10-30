# H100 pair personal deployment, 2026-10-30

Primary152 and secondary41 share `/public-mixed/yanglei/Ai4s`. Model1.0.10, 378-file manifest `92c347649b98ad370d7cc21b2dcdc2c63d01c7fd40c057a4a92d23dc7c2b0ec8`; reuse the source/assets/offline wheel kit from `../h100-ai4s-20261028/` and the live shared store.

Secondary41 passed CPU73, actual CUDA, cold/warm40 inference, fixed historical34-field240h gate and3-epoch training/loss/checkpoint checks. Long tag `h10041_long_20261030_v1` was confirmed running; evidence is a snapshot, not400-epoch completion.

`deploy/h100_launch.py` is the live shared host adapter. `infer/`, `train/`, `tests/train-short/` contain actual host wrappers and configs. Use their `./applepen.sh <verified_free_physical_card>` on the intended host. Do not repeat a tag already in shared submissions. Model source and science/precision policies were not modified. FlagGems stays off.

Container IDs and GPU qualification are node specific. Primary152 is CPU-only and its existing personal container lacks NVIDIA devices. Its GPUs remain occupied by existing jobs. Secondary41's working container recipe is recorded in `deploy/nodes/h10041/GPU_volume_recreate.json`, including the existing NVIDIA runtime and `/dev/null:/var/run/nvidia-container-devices/all:ro` device declaration. Do not replay a create command over a live container or change public runtime settings. No public image, driver or Docker daemon was changed.

`reference_nccl_flagcx.sh` archives the supplied multi-GPU environment variables; single-GPU runs did not source it. Existing asset-specific SSH key and host trust were used. No password, temporaryToken, privatekey, weight, NC, or checkpoint binary is included here.

The Python validation helpers retain original local access-helper paths as evidence; they are not standalone credentials or automatic restoration scripts. Full stage logs, timing, loss, intent/completion and qualification receipts are in `evidence/`. The current report is `../../docs/fengwu-h100-pair-deployment-results-20261030.md`.
