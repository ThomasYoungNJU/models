# FengWu 1.0.10 运行指南

## 准备环境

按[平台配置表](../fengwu/docs/platforms.md)准备厂商运行时、Torch、Python 依赖和可用设备。按[数据与权重说明](../fengwu/docs/data-and-checkpoints.md)配置 ERA5、推理输入、归一化统计量和转换后的推理权重。运行环境应能读取这些资产并写入单独的日志、缓存与结果目录。

H100 使用 `nvidia` 平台，FlagGems 关闭。华为、海光、沐曦、摩尔线程与平头哥使用[各自匹配的 FlagGems 基础及项目补充](../FlagGems/README.md)。

## 执行训练与推理

从 `fengwu/` 运行下列命令。示例使用 H100，将配置路径、资产路径、输出目录和设备号替换为本机值。各平台参数见[平台配置表](../fengwu/docs/platforms.md)。

```bash
FENGWU_FLAGGEMS=off bash scripts/train.sh --platform nvidia --device 0 \
  --config /path/to/train.yaml --outdir /path/to/train-results --desc train_run_001

FENGWU_FLAGGEMS=off FENGWU_TORCH_COMPILE=on bash scripts/infer.sh \
  --platform nvidia --device 0 --model-dir /path/to/inference-assets \
  --output-dir /path/to/forecast-results --init-time 2023010200 --steps 40
```

配置和输出使用绝对路径。可以在命令末尾加 `--dry-run` 核对解析后的平台、设备、配置及输出位置。起报时刻与输入场对应，训练和推理每次使用新的结果目录和运行标识。具备站点适配的宿主也可使用该站点配置的 `applepen.sh` 入口。

## 检查产物

- 训练查看 `training_options.yaml` 和 `training_loss.jsonl`。完整 400 轮任务检查两列 loss 有限、轮次连续并确认末轮 checkpoint 可读取。
- 推理查看正常结束日志和 40 份 NetCDF。核对 6 至 240 小时各时次、经纬网格、34 个字段及数值有限性。
- 质量与性能复核采用[统一计时与验收口径](fengwu-ai4s-completed-results-20261028.md)。

在 `ai4s/` 中可运行源码和 CPU 核验命令。

```bash
python -B fengwu/scripts/verify_release.py
python -B FlagGems/scripts/verify_bundle.py
(cd fengwu && python -B -m unittest discover -s tests -v)
```
