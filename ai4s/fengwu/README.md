# FengWu：同一版本、多平台训练与推理

统一源码版本 **1.0.10**，revision `unified-multiplatform-milestone-20261026`。
以1.0.9为运行基线，整理模型、公共运行层、项目新增FlagGems代码与Git部署流程。
本次不改模型数学实现、优化核或精度；补入原字节H100 Inductor适配器及NVIDIA专用入口控制，
六项版本字段SHA随版本迁移，数学准入条件与容差保留。
同一完整源码面向NVIDIA H100、华为910C、沐曦C550、摩尔S5000、平头哥PPU-ZW810E、海光BW1101/gfx938。
**1.0.10当前仅完成本地源码/CPU检查，各平台重新部署的设备验收需后续执行。**

## 代码结构

| 目录 | 内容 |
|---|---|
| `FengWu_train/` | 一份训练模型、损失、数据、trainer，平台配置与准入适配 |
| `FengWu/networks/` | 一份预报模型、40步AR、NC输出，推理准入适配 |
| `fengwu_runtime/` | 设备/精度、生命周期、计时、锁页D2H、末轮checkpoint、周期数据驻留 |
| `fengwu_gems/backends/` | 五国产FG补充算子、dispatch、缺失算子及策略 |
| `fengwu_gems/inference/hcu/`、`training/hcu/` | 新海光项目数学核 |
| `scripts/` | 容器内可移植入口、个人容器宿主适配、发行打包和校验 |
| `tests/` | CPU控制层、源指纹、计时及数据驻留检查 |

训练均值/方差138通道与预报69通道AR保留各自模型及权重语义。
平台实现惰性加载，同一完整源码包分发到各平台；节点路径、容器、设备绑定和资产留在站点层。
唯一版本由`fengwu_version.py`提供，`release.json`记录整包SHA。

项目FlagGems补充与模型共享版本，通过`catalog.json`校验厂商已有基础环境并在进程内加载，
不改安装目录。“同一版本”不要求统一厂商Torch二进制，也不表示任意上游FG均可直接运行。
见[新增FG代码说明](docs/flaggems-supplement.md)及[机器可读清单](docs/source-inventory.json)。

## 启动

在已准备好的厂商容器内，从本目录使用同一组入口。可移植参数见[平台说明](docs/platforms.md)。

```bash
# 国产示例，另四个后端为ascend、mthreads、thead、hcu。
# --device必须符合容器创建时的可见设备绑定。
FENGWU_DATA_REFRESH_EPOCHS=200 bash scripts/train.sh \
  --platform metax --device 0 --desc unique_run_name
bash scripts/infer.sh --platform metax --device 0 \
  --model-dir /path/to/model --output-dir /path/to/new-output

# H100同一源码，FG off，训练eager、推理Inductor。
FENGWU_FLAGGEMS=off bash scripts/train.sh --platform nvidia --device 0
FENGWU_FLAGGEMS=off FENGWU_TORCH_COMPILE=on bash scripts/infer.sh \
  --platform nvidia --device 0 --model-dir /path/to/model --output-dir /path/to/new-output
```

已完成挂载和站点验收的五国产宿主仍使用原简单命令：

```bash
cd <宿主训练目录>
./applepen.sh <绑定一致且空闲的物理号>
cd <宿主推理目录>
./applepen.sh <绑定一致且空闲的物理号>
```

国产宿主默认后台、FG/合格项目优化on、训练400轮、推理40步，独立run和日志。
训练每200轮刷新数据：第1、201轮读源NPY、CPU原处理、集中H2D，其余轮复用设备输入/标签。
可修改`FENGWU_DATA_REFRESH_EPOCHS`，0恢复逐批路径。默认8 GiB缓存payload预算，当前小样本4.803740 GiB。
磁盘checkpoint默认仅末轮完整输出，activation checkpoint重算不变。
H100驻留默认0，若显式启用需要独立验证；不把国产成绩或H100估算当作其验收。
可移植入口不自动套用宿主的全部默认项，复现方案时应显式给出数据刷新参数。

## 从Git重新部署

按[Git重部署流程](docs/deploy-from-git.md)核对环境、数据与源码，在隔离目录中验收后再切换入口。

```bash
python -B scripts/verify_release.py
python -B -m unittest discover -s tests -v
python -B scripts/build_release.py --archive /path/out/fengwu-1.0.10.tar.gz
```

无Torch环境可运行控制层检查，CPU tensor测试会明确跳过。打包不会更新数学准入。
归档固定成员顺序、时间戳、权限及gzip头，同字节源码在相同打包工具环境中产生同字节归档。
`.gitattributes`保留源码原字节；仓库提交钩子对本模型跳过自动改写，保留只读检查。

计时沿用`user_compute_v3`：训练全部有效train+validation计算段，长测保留首批；
完整端到端包含启动、刷新、CPU、传输、日志和末轮checkpoint。
推理正式40步loop包含真实D2H，不含初始化、额外空跑及NC写盘；整程序墙钟单列。
华为推理主计算指标包含CPU FP64反归一化，不称纯卡内忙碌时间。

- [本版变更和历史验收基线](docs/release-1.0.10.md)
- [架构和平台差异](docs/unified-design.md)
- [重新验证清单](docs/validation.md)
- [计时及覆盖](docs/timing-and-coverage.md)
- [周期数据驻留的模式和内存边界](docs/resident-training-data.md)
- [外部数据与权重](docs/data-and-checkpoints.md)
- [来源与授权](NOTICE.md)

源码不包含数据、权重、NC、驱动、SDK或历史运行大日志。
