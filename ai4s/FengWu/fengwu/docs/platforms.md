# 平台环境与设备参数

| 平台参数 | 参考 Python / Torch | 设备接口及 FlagGems |
| --- | --- | --- |
| `nvidia`（H100） | Torch `2.10.0a0+b558c986e8.nv25.11` | CUDA，FlagGems 关闭，推理支持 Inductor |
| `ascend`（昇腾 910C） | 3.11.14 / Torch `2.8.0+cpu`、torch_npu `2.8.0.post2` | NPU，triton_ascend，FlagGems `5.3.0rc2` |
| `hcu`（海光 BW1101） | 3.10.12 / Torch `2.10.0+das.opt1.dtk2604.20260325.g6b060a` | gfx938，DTK `26.04-DCC2602-0317`，HIP `6.3.26093`，Triton `3.5.0`，FlagGems `5.0.2` |
| `metax`（沐曦 C550） | 3.12.11 / Torch `2.8.0+metax3.3.0.2` | MACA，Triton `3.1.0`，FlagGems `5.0.2` |
| `mthreads`（摩尔线程 S5000） | 3.10.12 / Torch `2.5.0`、torch_musa `2.5.0+40465d1` | MUSA，Triton `3.1.0`，FlagGems `5.0.2` |
| `thead`（平头哥 PPU-ZW810E） | 3.12.3 / Torch `2.10.0` | CUDA Bridge，Triton `3.5.0+gitcc5446cf`，FlagGems `5.0.2` |

按目标设备和厂商环境核对运行库。相同版本号的厂商 FlagGems 可能来自不同提交，使用 `fengwu_gems/catalog.json` 规定的来源和校验值。H100 启动时设置 `FENGWU_FLAGGEMS=off`。

训练使用 `bash scripts/train.sh --platform <平台参数> --device <设备号>`。推理使用 `bash scripts/infer.sh --platform <平台参数> --device <设备号> --model-dir <资产目录> --output-dir <新目录>`。设备号取部署环境内已绑定的设备。需要复现周期数据驻留时，将 `FENGWU_DATA_REFRESH_EPOCHS` 设置为 `200`，适用条件见[数据驻留说明](resident-training-data.md)。

数据、权重和统计量见[资产说明](data-and-checkpoints.md)。
