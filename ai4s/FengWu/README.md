# FengWu AI4S

本目录提供 FengWu 1.0.10 多平台训练与预报源码及配套的 FlagGems 源码。已完成 NVIDIA H100、华为昇腾 910C、海光 BW1101、沐曦 C550、摩尔线程 S5000 和平头哥 PPU-ZW810E 的单卡 400 轮训练与 40 步推理验证。

| 用途 | 入口 |
| --- | --- |
| 配置环境与运行训推 | [运行指南](docs/fengwu-ai4s-usage-20261210.md) |
| 选择平台并核对软件栈 | [平台配置](fengwu/docs/platforms.md) |
| 配置输入数据、统计量和权重 | [数据与权重](fengwu/docs/data-and-checkpoints.md) |
| 核对结果与计时口径 | [六平台验收结果](docs/fengwu-ai4s-completed-results-20261028.md) |
| 查看运行优化 | [优化说明](docs/fengwu-optimization.md) |
| 按平台导出配套算子源码 | [FlagGems 源码包](FlagGems/README.md) |

`fengwu/` 包含模型、平台配置、运行入口和项目算子补充。`FlagGems/` 提供五种厂商基础源码及配套补充，`deployment/` 提供基础源码重建工具。Torch、厂商 SDK、驱动、数据和权重须在部署环境中准备。来源及许可见 [FengWu 声明](fengwu/NOTICE.md)和 [FlagGems 声明](FlagGems/NOTICE.md)。

## 代码入口

| 模块 | 从入口到实现 |
| --- | --- |
| 推理 | `fengwu/scripts/infer.sh` → `fengwu/FengWu/networks/run_fengwu.py` |
| 训练 | `fengwu/scripts/train.sh` → `fengwu/FengWu_train/train.py` → `fengwu/FengWu_train/models/model.py` |
| 设备选择、数据驻留与计时 | `fengwu/fengwu_runtime/` |
| 项目算子与平台适配 | `fengwu/fengwu_gems/`，加载入口为 `loader.py` |
| 厂商基础源码与重建 | `FlagGems/bases/`、`FlagGems/reproduction/` 和 `deployment/` |
| 复现检查 | `tools/validate.py`，示例见[运行指南](docs/fengwu-ai4s-usage-20261210.md) |

审阅模型时可从 `fengwu/` 开始。修改运行代码后应更新关联清单，运行 CPU 回归，并在受影响的平台复核训推结果。历史验收数据对应各自记录的版本与环境。
