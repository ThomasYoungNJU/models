# Periodic device-resident training data

Domestic `./applepen.sh <card>` training defaults to
`FENGWU_DATA_REFRESH_EPOCHS=200`. For a 400-epoch run, source reads, original
CPU FP32 normalization, CPU input concatenation and completed H2D copies run at
epochs **1 and 201**. Between refreshes only the original sampler's indices
select already prepared device tensors. Validation shares identical pairs.
Model predictions, gradients and optimizer states are never cached.

Change the interval with `FENGWU_DATA_REFRESH_EPOCHS=100 ./applepen.sh <card>`,
or set this key in the training site's `defaults` for a persistent setting.
The Python entry also accepts `--data-refresh-epochs 100`. Zero explicitly
disables this feature and restores the original per-batch path. H100 defaults
are unchanged. Saved training options include the effective interval and budget.

Each refresh really reopens the source files and calls the original
`Dataset.get_data`; values changed on disk are observed at the next boundary.
The configured timestamp/sample list stays fixed for that run. Replace files
atomically between refreshes; this is not a producer/consumer snapshot protocol
and it does not discover new timestamps or silently rotate dataset subsets.

Initial qualification covers deterministic `era5_npy_f32`, `process_num=0`,
batch size one, no constants/equator removal, no replay and from-scratch
`mts2d_model`. Unsupported data modes fail explicitly. Larger production
datasets must fit the device cache; the default payload budget is **8 GiB**,
adjustable via `FENGWU_DATA_CACHE_MAX_GIB` or `--data-cache-max-gib`. This is a
cache payload cap, not a reservation or estimate of total training memory.
Over-budget plans fail before weather arrays are read, without dropping samples.
The current fixed benchmark uses 8 unique frames and 6 input/target pairs:
4.803739786 GiB of device payload. CPU frames are shared while packing; CPU
temporary memory and model/optimizer/driver memory are additional.

The cache belongs to the main process; GPU tensors are not passed through
DataLoader workers. Original sampler/batch sampler and CPU iterator base-seed
consumption are preserved. Device buffers are reused at refresh, avoiding a
second full device cache. Inputs and labels must remain immutable downstream.

`resident_data.json` records configured interval, planned size and completed
refresh events with epoch, uploaded bytes, read/normalization/packing/H2D wall
times and available runtime memory counters. `[ResidentData]` marks the same
events in logs. Refreshes are fully included in launch-to-finish end-to-end time
and excluded from the existing pure-compute windows. A fresh process does not
reuse a previous process's cache.
