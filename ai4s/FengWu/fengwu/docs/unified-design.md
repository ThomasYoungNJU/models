# FengWu 统一实现

训练与预报使用同一版本的代码，共用设备接口、精度配置、算子启用及计时模块。每个工作负载通过独立入口加载对应的模型、配置和权重。

| 部分 | 位置与职责 |
| --- | --- |
| 训练 | `FengWu_train/train.py` 及 `FengWu_train/models/` 负责训练、验证和 checkpoint。激活重算和磁盘 checkpoint 分别配置。 |
| 预报 | `FengWu/networks/run_fengwu.py` 加载转换权重，按 6 小时时效逐步预报并写出 NetCDF。 |
| 公共运行层 | `fengwu_runtime/` 负责设备选择、平台精度、算子启用与计时。 |
| 平台适配 | 各入口的 `utils/*_opt` 与 `fengwu_gems/` 提供已验证的适配和算子。各进程按对应平台和任务初始化。 |

训练和预报权重的用途见[资产说明](data-and-checkpoints.md)。源文件位置和指纹见[源码清单](source-inventory.json)，适用硬件与环境见[平台配置](platforms.md)。
