# FengWu 1.0.10 运行与维护指南

1.0.10 已在 H100、华为 910C、海光、沐曦、摩尔线程和平头哥完成 40 步推理及单卡 400 轮训练验收。H100 单卡成绩采用 41 节点实测。按具体节点和运行读取[六平台终态](fengwu-ai4s-completed-results-20261028.md)、[部署与环境记录](fengwu-ai4s-redeployment-20261026.md)和 [H100 终态](fengwu-h100-long-completed-results-20261030.md)。模型包内的 README 和平台说明记录了发版当时的状态。

## 选择入口与配置

- **已验收宿主。** 在相应的 `train/`、`tests/train-short/` 或 `infer/` 目录运行 `./applepen.sh "$card"`，将 `card` 设为本站点绑定且已核验空闲的宿主物理卡号。按站点记录核对容器、镜像、挂载和容器内可见编号。单卡进程通常使用逻辑设备 `0`。H100 使用[节点专用入口](../deployment/h100-pair-20261030/README.md)，保持 FlagGems 关闭。
- **容器内可移植入口。** 从 `fengwu/` 运行 `bash scripts/train.sh` 或 `bash scripts/infer.sh`。提交前用 `--dry-run` 核对实际平台、设备、训练配置和输出位置。`--device` 会参与可见设备掩码设置，按已验收容器的映射取值。显式使用 `npu:N` 时搭配 `ascend`，使用 `musa:N` 时搭配 `mthreads`。端口、芯片映射和精度按相应平台的已验收站点设置。
- **显式训练配置。** 容器内 `--config` 覆盖 `FENGWU_CONFIG`。未提供路径时先选平台 YAML，随后可回退到通用样例。现有入口也会对找不到的显式路径执行回退，且下层训练脚本会切换工作目录。请使用容器内可读的绝对路径，并在提交前核对 `--dry-run` 显示的 `Config`。额外的 `train.py` 参数放在 `--` 后。
- **推理输入与输出。** `--model-dir` 指向已配齐转换后权重、均值、标准差和输入场的目录。样例使用 `2023010200_fengwu_inpt.npy`，起报时刻为 `2023010200`。更换起报时刻时，在独立资产目录中放置对应的两个连续 6 小时输入场，文件名仍使用现有入口的固定名称。启动前核对真实日期和输入时次，`--init-time` 只设置起报标记。每次使用新 `--output-dir`，训练也为每次运行指定独立的 `--outdir`、`--desc`，后台运行再指定独立日志。
- **三卡。** 按[三卡操作](../fengwu-ddp3-training-config.md)使用独立入口和每个 rank 独立的日志目录。当前 400 轮三卡结果来自 H100、海光、沐曦、摩尔线程和平头哥，华为三卡尚无实测。现有训练入口以写入模式打开逐轮 loss 文件，续训先另设输出目录并保留前一段记录。

国产宿主的 `.fengwu_unified/sites.json` 以宿主 `hostname` 为键。下面是训练入口的字段示例，把主机名、路径和卡号换成现场值。镜像和 bind mount 由站点容器负责，YAML 与缓存路径使用容器内路径。

```json
{
  "replace-with-hostname": {
    "release": "/srv/fengwu/releases/1.0.10",
    "container": "yl-fengwu-hygon",
    "workload": "train",
    "default_device": 0,
    "defaults": {
      "FENGWU_CONFIG": "/work/fengwu/configs/hcu.yaml",
      "TMPDIR": "/work/fengwu/cache/tmp",
      "TRITON_CACHE_DIR": "/work/fengwu/cache/triton",
      "TORCHINDUCTOR_CACHE_DIR": "/work/fengwu/cache/inductor"
    }
  }
}
```

站点默认值补齐环境中缺少的项。确保示例中的发布树已被容器挂载，并提前创建可写的个人缓存目录。H100 日期部署使用另一种 `site.json` 格式，见[实际训练配置](../deployment/h100-pair-20261030/train/site.json)。旧节点路径可在[资产准备说明](../fengwu/docs/data-and-checkpoints.md)追溯，恢复时以对应站点的资产回执为准。

## 源码与数据从哪里查

| 项目 | 维护位置及当前约定 |
| --- | --- |
| 模型与权重 | `fengwu/FengWu_train/` 为训练树，均值与方差输出共 138 通道，完整 checkpoint 含模型、优化器、调度器和轮次。`fengwu/FengWu/networks/` 为正式预报入口，加载转换后的权重，逐步输出 69 通道。`FengWu_train/continuous_inference.py` 是训练树的滚动预测工具，使用训练权重。复现时显式提供有效 `--checkpoint`。 |
| 公共运行层 | `fengwu/fengwu_runtime/` 负责设备、精度、FlagGems 启用和计时。训练与推理各有 `utils` 和厂商适配目录，沿用各自入口的导入路径。按进程使用一个平台和一种工作负载，从[统一设计](../fengwu/docs/unified-design.md)与[计时和覆盖说明](../fengwu/docs/timing-and-coverage.md)查启用阶段和回退。 |
| 第三方环境 | 实测 Torch、厂商插件和 SDK 从[平台表](../fengwu/docs/platforms.md)与相应部署回执核对。`requirements.txt` 给出通用 Python 依赖，厂商基础树依据 [FlagGems 锁文件](../FlagGems/platforms.lock.json)识别。数据、统计量、权重和厂商运行环境在站点准备。 |
| 项目算子 | 项目补充的维护位置是 `fengwu/fengwu_gems/`。`FlagGems/supplement/fengwu_gems/` 是独立交付副本。`FlagGems/reproduction/fg/` 记录基础库的重建补丁和锁，`deployment/fengwu-1.0.10-20261026/fg/` 保留该次部署的对应快照。 |
| 科学配置 | `fengwu/FengWu_train/config/platforms/` 保留各平台完整 YAML。复现时将对应 YAML 复制到实验目录，按需要填写资产路径，再对照运行产出的 `training_options.yaml`。训练的 activation checkpoint 控制重算，磁盘 checkpoint 由独立的输出策略控制。 |

正式预报使用两个连续 6 小时场拼接成 138 通道，网格为 `721 × 1440`。每个预报步推进 6 小时，NetCDF 只保存验收所需的 34 个变量，具体顺序、单位变换和坐标见 [`run_fengwu.py`](../fengwu/FengWu/networks/run_fengwu.py)。推理会保留各步全场并在写出前拼接，请预留宿主内存和磁盘空间，关闭锁页复制时同样存在这段内存开销。

## 判断运行是否完成

1. 核对本次运行标识、配置、日志和正常退出。提供 `intent.json`、`completion.json` 的宿主入口以对应 tag 的结束回执和退出码为准。只返回 PID 的入口还需查结束日志及完整产物。
2. 推理核对 40 份 NetCDF，对应 `006` 到 `240` 小时，确认时次、坐标、34 个变量和有限性，再按固定科学基准核对 240 小时末时次。中间 `timing.json` 可能早于 NetCDF 完整落盘。
3. 完整训练长测检查 `training_loss.jsonl` 轮次连续到 400、train/val loss 有限、末轮 checkpoint 可读，并使用原验收口径比对。计时采用 `user_compute_v3` 的原约定，见[既有终态证据](fengwu-ai4s-completed-results-20261028.md)。

在 `ai4s/` 可运行以下源码与 CPU 核验。打包会写入工作树里的模型 `release.json`，需要重建时使用单独暂存目录。FlagGems 校验按普通 Python 模式执行。

```bash
python -B fengwu/scripts/verify_release.py
python -B FlagGems/scripts/verify_bundle.py
(cd fengwu && python -B -m unittest discover -s tests -v)
```
