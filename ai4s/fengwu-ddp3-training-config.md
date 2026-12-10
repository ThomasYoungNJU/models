# FengWu 三卡训练操作

1. **改数据配置。** 复制训练 YAML 到三卡实验目录。把 `era5`、`dataset.train`、`dataset.test` 的 `data_dir` 都改为本机的三卡 ERA5 目录。复现本次基线时，三个配置段中的 `years.train` 设为 `2019-01-03 00:00:00` 至 `2019-01-07 18:00:00`，`years.valid` 和 `years.test` 设为 `2019-01-01 00:00:00` 至 `2019-01-02 18:00:00`，`years.all` 设为 `2019-01-01 00:00:00` 至 `2019-01-07 18:00:00`。
2. **改卡号和启动参数。** 把卡列表改成同一台机器上的 3 张可用卡。把启动命令改成 `torchrun --standalone --nnodes=1 --nproc_per_node=3`，训练参数设为 `--world_size 3 --init_method env://`。
3. **改运行目录并启动。** 把 `--outdir` 和缓存路径改到三卡实验目录，把 `FENGWU_DATA_REFRESH_EPOCHS` 设为 `0`，然后用三卡入口传入这 3 个卡号启动。
