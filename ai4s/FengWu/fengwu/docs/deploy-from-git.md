# 从源码部署 FengWu

1. 在目标环境准备[对应厂商运行时](platforms.md)。选择匹配的厂商 Torch、SDK 与驱动，并按平台配置启用 FlagGems。H100 使用原生 Torch。
2. 将本目录放入模型工作目录，运行 `python -B scripts/verify_release.py`。需要归档时，在暂存副本执行 `python -B scripts/build_release.py --archive /path/to/fengwu-1.0.10.tar.gz`。
3. 按[数据准备](data-and-checkpoints.md)配置输入、归一化统计量和权重。使用容器时，将输入资产挂到容器可读的路径，并准备可写的独立输出目录。
4. 使用本目录的 `scripts/train.sh` 或 `scripts/infer.sh`。先确认所选设备及 `--dry-run` 解析出的配置，再运行任务。
5. 按[验收步骤](validation.md)核对训练 loss、checkpoint 或预报文件。设备环境发生变化时，在目标环境执行相应验证。
