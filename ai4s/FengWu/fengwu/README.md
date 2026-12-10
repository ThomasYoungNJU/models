# FengWu 1.0.10

FengWu 提供全球中期天气训练与自回归预报。统一源码支持 NVIDIA H100、华为昇腾 910C、海光 BW1101、沐曦 C550、摩尔线程 S5000 和平头哥 PPU-ZW810E。

| 目录 | 用途 |
| --- | --- |
| `FengWu_train/` | 训练模型、数据加载、训练参数及权重输出 |
| `FengWu/networks/` | 预报模型、自回归推理及 NetCDF 输出 |
| `fengwu_runtime/` | 公共设备接口、精度控制、计时和资源管理 |
| `fengwu_gems/` | 项目补充算子、来源校验和平台路由 |
| `scripts/` | 训练、推理、源码校验及打包入口 |

按[平台配置](docs/platforms.md)选择厂商运行时和设备，按照[资产说明](docs/data-and-checkpoints.md)准备数据、统计量及权重。从本目录运行 `bash scripts/train.sh` 或 `bash scripts/infer.sh`。可以加 `--help` 查看参数，加 `--dry-run` 核对解析后的配置和输出目录。

| 任务 | 已验证范围 |
| --- | --- |
| 单卡训练 | 400 轮，连续训练与验证 loss，末轮 checkpoint |
| 单卡推理 | 40 步，每步 6 小时，输出 34 个 NetCDF 字段 |

参见[发布说明](docs/release-1.0.10.md)、[验收步骤](docs/validation.md)、[计时定义](docs/timing-and-coverage.md)及[源码来源与许可](NOTICE.md)。
