# 统一训练、推理和FlagGems补充

当前源码1.0.10，以1.0.9为国产运行基线。
模型数学实现、项目核、基础环境要求、精度和平台配置保持原字节。
原已验收H100 Inductor适配器按归档SHA收录到共同推理入口，仅新增NVIDIA控制分支；
六个contract仅迁移版本字段SHA，准入条件与容差不变。见[控制迁移](control-migrations-1.0.10.json)。

## 职责

`FengWu_train`保留一份训练模型/损失/AdamW/checkpoint包装/数据处理；
`FengWu/networks`保留一份预报模型/69通道AR/NC逻辑。
训练均值/方差138通道输出与转换权重预报入口不能互换。
两入口兼容`utils`转发共用运行层，保留pickle/checkpoint历史类路径。
每个进程只运行一个workload和一个后端。

`fengwu_gems/backends`保存五国产FG补充；两入口的`utils/*_opt`保留模型准入与生命周期。
海光新增核在`fengwu_gems/inference/hcu`和`training/hcu`。
准确来源、目录和SHA见[source-inventory.json](source-inventory.json)。
FG补充在原`flag_gems.*`命名空间内加载，保留注册与相对导入；
基础源码整集合须匹配catalog，不升级或改写公共环境。

## 保留的后端差异

| 平台 | 训练 | 推理 |
|---|---|---|
| H100 | 原生Torch、FG off、eager | 原生Torch/Inductor、FG off |
| 华为910C | matmul HF32 off / conv HF32 on；完整FP32 RoPE VJP、静态工作消除 | 已验收Attention/Linear/RoPE；CPU FP64反归一化 |
| 沐曦C550 | 原native TF32 on；RN RoPE、loss视图 | 分段Inductor、布局、原生矩阵路由、设备FP64反归一化 |
| 摩尔S5000 | 原native TF32 on；完整RoPE VJP、window/pyramid布局、静态mask | RNE生产者融合、局部ConvTranspose2d IEEE修复、设备FP64反归一化 |
| 平头哥810E | 原native TF32 on；window/pyramid/RN RoPE/static；原版冷步完整回滚后优化 | 保守RoPE/window/mask/布局、设备FP64反归一化 |
| 海光BW1101/gfx938 | 串行FP32 bmm、RoPE/window/pyramid/attention布局、mask/loss视图 | 已验收gfx938路由、私有BLAS/布局、设备FP64反归一化 |

旧海光BW1000/gfx936分支保留原硬件条件，不作为gfx938新资格。
全部保持FP32参数/输入、AMP off、原seed/优化器/分辨率、activation checkpoint和400轮scheduler。
不把推理专用补丁套入训练，不放宽FG排除、数值或覆盖门槛。

平头哥冷步回滚模型、AdamW、scheduler、梯度及Python/NumPy/CPU/设备RNG，额外有效更新0；
成本计入完整端到端。仅从头训练合格，resume沿用原auto/on处理。
非确定性训练沿用原loss门槛，不宣称400轮权重逐位相同。

## IO和计时

推理额外空跑申请并验证CPU锁页输出，正式40步仍计实际D2H复制/等待。
磁盘checkpoint仅末轮输出完整payload，不减少activation checkpoint重算。
周期数据驻留每N轮读源NPY、CPU原处理和集中H2D；国产宿主默认200，0恢复逐批路径。
仅缓存输入/标签，不缓存预测、梯度或优化器；原sampler及更新数保留，验证共享相同对。
生产数据须符合已声明的确定性模式和payload预算，不自动轮换子集或发现新时间戳。
原平台配置保留worker/pin差异，驻留由主进程管理设备tensor，不交给worker。

纯计算与完整端到端沿用[timing-and-coverage.md](timing-and-coverage.md)。
完整训练端到端含全部刷新；推理loop与整程序墙钟分别记录。

## 来源与部署

release清单锁定整包，provenance保留原模型对应，guard_migrations及历史integration保留已批准迁移。
本版仅迁移明确记录的版本元数据指纹，不刷新数学准入或重写历史硬件验收。
覆盖沿用固定原生API集合D，F须有源码、成功launch、硬件回链和语义映射；
`|D∩F|/|D|`不按注册数/导入数/文件数替代，融合不缩小D。

相同包部署到个人隔离release，链接外部资产，核对环境及绑定，完成CPU、设备短测和完整推理后切换入口。
节点路径、容器、设备和调度归站点层，不复制平台专属源码包。
本次本地整理没有切换远端站点或重启历史作业。
