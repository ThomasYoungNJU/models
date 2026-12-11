# FengWu 1.0.10 单卡复现指南

每个平台执行两次 40 步推理和一次 400 轮训练。推理读取转换后的权重，训练从头开始。对照[六平台历史结果](fengwu-ai4s-completed-results-20261028.md)时，以本次运行的 JSON 报告为准。

## 1. 准备运行环境

下文所有命令均从 `ai4s/FengWu/` 执行，在同一个 Linux Bash 会话中按顺序运行。建议先用 `tmux new -s fengwu` 进入持久会话。先确认分配的设备空闲，使用专用容器，按[平台配置](../fengwu/docs/platforms.md)准备驱动、SDK、Torch、torchvision 和设备扩展。国产平台还需安装匹配的厂商 FlagGems 发行包及其依赖。

| 设备 | `--platform` | FlagGems | MFU 峰值分母（TFLOPS） |
| --- | --- | --- | ---: |
| NVIDIA H100 | `nvidia` | 关闭 | 494.5 |
| 华为昇腾 910C | `ascend` | 开启 | 188 |
| 海光 BW1101 | `hcu` | 开启 | 170 |
| 沐曦 C550 | `metax` | 开启 | 160 |
| 摩尔线程 S5000 | `mthreads` | 开启 | 215 |
| 平头哥 PPU-ZW810E | `thead` | 开启 | 65 |

海光宿主机用 `hy-smi` 核对设备和进程。按站点分配向容器开放相应 `kfd`、`dri` 设备及驱动库。只读挂载输入和参考文件，工作盘可写。源码工作副本需要能创建一个数据链接，也可以预先将训练数据直接只读挂到 `fengwu/FengWu_train/fengwu_era5`。单次完整复现建议预留至少 40 GiB 工作盘空间，另留编译缓存余量。两组预报约 22 GiB，末轮权重及优化器状态约 6.38 GiB。海光整批输出还需要约 21.35 GiB 主机锁页内存，请核对容器内存及 `ulimit -l`。供排期参考，海光一次实测首跑约 276 秒、暖测约 114 秒、训练约 3 小时。

先替换平台、卡号和五个绝对路径。`DEVICE` 指启动脚本设置可见性之前容器内的设备编号。海光脚本设置 `HIP_VISIBLE_DEVICES`，进程内使用逻辑卡 0。

```bash
set -eo pipefail
PLATFORM=hcu
DEVICE=0
INFER_ASSETS=/path/to/model
ERA5_DATA=/path/to/era5
REF_NC=/path/to/reference/Fengwu_V1_GLB_0P25_HOUR_2023010200_240.nc
REF_LOSS=/path/to/reference/training_loss.jsonl
WORK_ROOT=/path/to/writable-scratch

if [[ "$PLATFORM" == hcu ]]; then
  source /opt/dtk-26.04-DCC2602-0317/env.sh
  export ROCM_PATH=/opt/dtk
fi
set -u
test -f fengwu/scripts/verify_release.py
mkdir -p "$WORK_ROOT"
WORK="$(mktemp -d "$WORK_ROOT/fengwu-${PLATFORM}-XXXXXX")"
printf '本次工作目录 %s\n' "$WORK"
df -h "$WORK"
ulimit -l
python3 -m venv --system-site-packages "$WORK/venv"
source "$WORK/venv/bin/activate"
python3 -c 'import sys; print(sys.executable); sys.exit(sys.prefix == sys.base_prefix)'
python3 -m pip --version
export PIP_REQUIRE_VIRTUALENV=true
if [[ "$PLATFORM" == hcu ]]; then
  python3 -m pip install -r fengwu/requirements.txt h5py==3.16.0 netCDF4==1.7.4 cftime==1.6.5
else
  python3 -m pip install -r fengwu/requirements.txt
fi
python3 -B fengwu/scripts/verify_release.py
```

缺少 `ensurepip` 或虚拟环境激活失败时，先在专用镜像中补齐对应 Python 的 venv 组件，再新建环境。每次重新进入海光容器，均须先加载上述 DTK 环境并设置 `ROCM_PATH`，再激活本次虚拟环境，CPU 检查也需要这些库。海光参考组合为 Python 3.10.12、Torch `2.10.0+das.opt1.dtk2604.20260325.g6b060a`、HIP `6.3.26093`、Triton `3.5.0`、FlagGems `5.0.2`，设备为 gfx938。源码检查只覆盖 `fengwu/release.json` 列出的文件。

## 2. 核对数据、算子和启动参数

向项目数据管理员申请版本 1.0.10 使用的[输入清单](inputs-1.0.10.json)和[固定参考](fengwu-ai4s-completed-results-20261028.json)。大文件单独分发。清单的 `model/` 和 `era5/` 前缀分别对应上文的 `INFER_ASSETS` 和 `ERA5_DATA`。

| 用途 | 所需文件 |
| --- | --- |
| 推理 | `fengwu_v1_converted.pth`、`data_mean.npy`、`data_std.npy`、`2023010200_fengwu_inpt.npy`。样例含 2023-01-01 18 时和 01-02 00 时两个 UTC 状态。不要用 ONNX 替换转换后的权重 |
| 训练 | `era5_npy_f32` 的 552 个 NPY。根目录下一层为 `2024/`，从 2024-01-01 00 时至 01-02 18 时 UTC，每 6 小时 69 个字段。训练统计量随模型放在 `fengwu/FengWu_train/datasets/mean_std{,_single}.json` |
| 复核 | 固定 H100 的 +240 小时 NetCDF 和 400 轮 loss JSONL。按 SHA256 匹配，不能用本次输出代替 |

保留模板中的 **`era5.data_dir: ./fengwu_era5`**。训练入口会切换到 `fengwu/FengWu_train/`，海光会比对整份配置。通过挂载或下面的软链接指定实际目录。若现有链接或目录指向别处，本段会停止，请先核实路径。

```bash
test -d "$ERA5_DATA/2024"
link=fengwu/FengWu_train/fengwu_era5
if [[ ! -L "$link" && ! -e "$link" ]]; then
  ln -sT -- "$ERA5_DATA" "$link"
fi
readlink -f "$link"
[[ -d "$link" && "$link" -ef "$ERA5_DATA" ]] || { echo "ERA5 路径不一致" >&2; exit 1; }
python3 -B tools/validate.py inputs --model "$INFER_ASSETS" --era5 "$link" \
  --nc "$REF_NC" --loss "$REF_LOSS" | tee "$WORK/inputs.json"

export TRITON_CACHE_DIR="$WORK/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$WORK/inductor-cache"
export FENGWU_HCU_OPT_CACHE_DIR="$WORK/hcu-cache"
if [[ "$PLATFORM" == nvidia ]]; then
  export FENGWU_FLAGGEMS=off FENGWU_TORCH_COMPILE=on
  TRAIN_TEMPLATE=fengwu/FengWu_train/config/fengwu_single_sample.yaml
else
  python3 -B FlagGems/scripts/export_platform.py --platform "$PLATFORM" --output "$WORK/vendor"
  export PYTHONPATH="$WORK/vendor/FlagGems/src${PYTHONPATH:+:$PYTHONPATH}"
  export FENGWU_FLAGGEMS=on
  export "FENGWU_${PLATFORM^^}_INFER_OPT=on"
  export "FENGWU_${PLATFORM^^}_TRAIN_OPT=on"
  TRAIN_TEMPLATE="fengwu/FengWu_train/config/platforms/$PLATFORM.yaml"
fi
cp -- "$TRAIN_TEMPLATE" "$WORK/train.yaml"
python3 -B tools/validate.py env --platform "$PLATFORM" | tee "$WORK/env.json"
bash fengwu/scripts/infer.sh --platform "$PLATFORM" --device "$DEVICE" --dry-run \
  --model-dir "$INFER_ASSETS" --output-dir "$WORK/infer-first" --init-time 2023010200 --steps 40
bash fengwu/scripts/train.sh --platform "$PLATFORM" --device "$DEVICE" --dry-run \
  --config "$WORK/train.yaml" --outdir "$WORK/train" --desc repro400
```

`inputs` 校验 556 项输入、两份统计量和两份参考。`env` 读取 Torch 版本，在国产平台核对实际解析到的 [FlagGems](../FlagGems/README.md) 源码和项目补充，并在海光对照运行时版本要求。若 editable 安装优先于 `PYTHONPATH`，以报告中 `base` 的实际路径为准，摘要必须匹配。预检不执行 GPU 算子，设备可用性和算子执行由正式运行确认。需要单独回归时运行 `(cd fengwu && python3 -B -m unittest discover -s tests -v)`。

## 3. 执行并核验 40 步推理

首跑和暖测共用缓存，分别写入新目录。预热由程序完成。每步 6 小时，起报为 2023-01-02 00:00 UTC。

```bash
for PASS in first warm; do
  OUT="$WORK/infer-$PASS"
  [[ ! -e "$OUT" ]] || { echo "输出已存在 $OUT" >&2; exit 1; }
  FENGWU_METRICS_DIR="$OUT" bash fengwu/scripts/infer.sh \
    --platform "$PLATFORM" --device "$DEVICE" --foreground \
    --model-dir "$INFER_ASSETS" --output-dir "$OUT" \
    --init-time 2023010200 --steps 40 2>&1 | tee "$OUT.log"
  python3 -B tools/validate.py infer --platform "$PLATFORM" --run "$OUT" \
    --nc "$REF_NC" | tee "$OUT.json"
done
```

每次检查 `202301/2023010200/` 下 006 至 240 小时的 40 份预报。核对 UTC 时次、经纬坐标、`1 × 721 × 1440` 形状、字段集合、掩码和有限值。四个地面字段为 `t2m/u10m/v10m/msl`，另有 100、200、500、700、850、925 hPa 各层的 `z/t/q/u/v`。写盘时温度减 273.15，位势除以 9.8。按文件中的数值比较，无须二次换算。

只对 +240 小时逐字段计算 `100 × Σ|预报 − 参考| / Σ|参考|`，每个字段均须低于 5%。填报 `infer-warm.json` 的字段等权平均误差、最大误差及对应字段。

## 4. 执行并核验 400 轮训练

单卡、每轮 6 个训练 batch 和 2 个验证 batch，batch size 为 1。保留 AdamW、初始学习率 `5e-4`、400 轮 cosine 调度和 seed 0。训练输入为两个连续状态，输出的 138 个通道分为 69 个均值和 69 个对数方差。概率损失含对数方差项，可能为负。

```bash
RUN="$WORK/train/train/world_size1-repro400"
[[ ! -e "$WORK/train" ]] || { echo "训练目录已存在" >&2; exit 1; }
printf '训练结果 %s\n' "$RUN"
WORLD_SIZE=1 TENSOR_MODEL_PARALLEL_SIZE=1 PIPELINE_MODEL_PARALLEL_SIZE=1 \
  FENGWU_DATA_REFRESH_EPOCHS=200 FENGWU_CHECKPOINT_OUTPUT=last \
  bash fengwu/scripts/train.sh --platform "$PLATFORM" --device "$DEVICE" --foreground \
  --config "$WORK/train.yaml" --outdir "$WORK/train" --desc repro400 \
  --timing on -- --seed 0 2>&1 | tee "$WORK/train.log"
python3 -B tools/validate.py train --platform "$PLATFORM" --run "$RUN" \
  --loss "$REF_LOSS" | tee "$WORK/train.json"
```

`RUN` 中的第二个 `train` 来自配置文件名 `train.yaml`。训练期间可用 `tail -n 3 "$RUN/training_loss.jsonl"` 查看进度。断开前可按 Ctrl+B 再按 D，重连用 `tmux attach -t fengwu`。若 SSH 意外中断，先检查已有进程、日志和产物，避免重复提交。只以本次运行的最终 `timing.json` 和验收结果判定完成。

验收要求轮次 1 至 400 连续，两列 loss 有限。分别按 `100 × Σ|实测 − 参考| / Σ|参考|` 计算 train 和 val 的整体误差，各自不得超过 5%。另列第 400 轮数值和单轮误差超过 5% 的轮数。检查第 1、201 轮刷新、仅第 400 轮写盘，并在 CPU 读取 `checkpoint_latest.pth`，检查模型、优化器、调度器及浮点张量。

## 5. 填报耗时和 MFU

检查命令成功返回 0，失败返回非零。保留 `env.json`、`inputs.json`、两次推理报告、`train.json`、原始日志和 `training_options.yaml`。报告中的 `timing` 根据本次成功结束的 `user_compute_v3` 记录计算。

| 报告字段 | 推理 | 训练 |
| --- | --- | --- |
| `compute_s` | 正式 40 步计算，昇腾含 CPU FP64 反归一化 | 2,400 个训练和 800 个验证 batch，含首批 |
| `end_to_end_s` | 正式预报循环含 D2H，排除初始化、预热和 NetCDF 写盘 | 从启动至完成，含数据刷新、验证和末轮写盘 |
| `program_total_s` | Python 入口至最终计时点 | Python 入口至最终计时点 |

[MFU 口径](../fengwu/docs/timing-and-coverage.md)为 `100 × 固定工作量 / (峰值分母 × 对应秒数)`。推理为 651.6 TFLOP，训练为 169,416 TFLOP。两种相对 MFU 分别以[历史 H100](fengwu-ai4s-completed-results-20261028.json)同任务、同口径的 MFU 为分母，按百分比填报。
