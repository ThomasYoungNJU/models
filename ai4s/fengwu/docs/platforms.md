# 平台环境与部署入口

所有平台使用1.0.10同一完整源码。下表为此前环境，不能替代本版重新部署的设备验收。
不要用通用CUDA Torch覆盖国产Torch/SDK。

| 平台/可移植参数 | 历史Python / Torch | Triton / FG基础 | 接口 |
|---|---|---|---|
| H100 / `nvidia` | 历史2.10.0a0+b558c986e8.nv25.11（适配器严格限定），现场须回读 | 原生Torch/Inductor，FG off | `torch.cuda` |
| 华为910C / `ascend` | 3.11.14 / 2.8.0+cpu、torch_npu2.8.0.post2 | 原triton_ascend / FG5.3.0rc2 | `torch.npu`、单Chip |
| 沐曦C550 / `metax` | 3.12.11 / 2.8.0+metax3.3.0.2 | 3.1.0 / FG5.0.2 | MACA CUDA兼容，`/opt/conda/bin/python3` |
| 摩尔S5000 / `mthreads` | 3.10.12 / 2.5.0、torch_musa2.5.0+40465d1 | 3.1.0 / FG5.0.2 | `torch.musa`，既有容器固定物理7 |
| 平头哥810E / `thead` | 3.12.3 / 2.10.0 | 3.5.0+gitcc5446cf / FG5.0.2 | CUDA Bridge、PPU-ZW810E |
| 海光BW1101/gfx938 / `hcu` | 3.10.12 / 2.10.0+das.opt1.dtk2604.20260325.g6b060a | 3.6.0+gitc73250c4.staging / FG5.0.2 | HIP/DTK，CUDA兼容API |

环境版本名不足以准入；FG整集合SHA、模型/helper源、设备架构、FP32策略及排除表都须匹配。
`fengwu_gems/catalog.json`锁定五套基础源，不包含完整厂商FG或任意upstream安装器。
旧BW1000编译策略按原gfx936条件保留，不套为gfx938资格。

## 容器内可移植入口

使用`bash scripts/train.sh --platform <参数> --device <可见设备>`和
`bash scripts/infer.sh --platform <参数> --device <可见设备> --model-dir <资产> --output-dir <新目录>`。
H100参数是`nvidia`；`h100`用于历史默认项/项目比较标识。
设备参数须符合容器创建时绑定，不越过固定可见性。

可移植入口不套用宿主`apply_defaults`全部策略。国产训练显式设置
`FENGWU_DATA_REFRESH_EPOCHS=200`复现驻留方案；H100默认0。
磁盘checkpoint默认`last`，`legacy`用于明确原版对照。

## 既有国产宿主入口

两处`applepen.sh <物理号>`调用统一`site_launch.py`，支持已知五国产个人容器。
默认后台、FG/合格项目优化on、训练400轮、推理40步、N=200、独立日志/输出。
容器未知/有歧义时报错，停止的容器不会自动启动；不搜索或抢占设备。
H100尚无此Docker适配，使用上面的同源可移植入口，后续独立验收宿主适配。

`site_adapter.py`配合外部`.fengwu_unified/sites.json`保留原宿主路径与简单命令。
容器、挂载、设备绑定以实际回读为准。摩尔固定7、Ascend特权/非特权逻辑号不同、
海光用`HIP_VISIBLE_DEVICES`；此前海光6卡数值异常排除不因本版整理解除。

可用`FENGWU_CONTAINER`指定已知个人容器、`FENGWU_DRY_RUN=1`打印命令、
`FENGWU_BACKGROUND=0`前台运行。编译socket/cache留在个人容器目录，不清理共享`/tmp`或放CPFS。

训练外部数据链接至`FengWu_train/fengwu_era5`，推理通过`FENGWU_MODEL_PATH`/`--model-dir`引用。
输出选择宿主可见的新目录，数据、归一化、权重及科学配置不因整理改变。
资产见[data-and-checkpoints.md](data-and-checkpoints.md)，完整流程见[deploy-from-git.md](deploy-from-git.md)。
