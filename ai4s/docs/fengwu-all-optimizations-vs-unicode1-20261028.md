# FengWu统一版相对原始版的全部优化说明

比较基线为用户指定的UniCodeVersion1.0原始训练与推理源码，目标版本为已重新部署的统一版1.0.10。本文说明实际增加的优化、平台差异、FlagGems补充、部署与计时改造，并附最新验收结果及文件级追溯依据。五国产平台已完成本轮40步推理及400轮训练验收；H100保留已接受的历史实现，本文不把估算成绩写成新实测。

整理日期为2026年10月28日。部署路径依据10月26日重部署记录及10月28日终态核验；本次整理没有修改模型、原始版本或远端部署，也没有重新提交作业。

## 1 五个平台的当前部署位置

以下都是我方yanglei目录下本轮新建Ai4s的活动路径。模型包中的两个入口分别是`FengWu/networks`和`FengWu_train`。FlagGems基础包与模型包中的项目补充共同构成实际运行代码，二者都要保留。相同路径出现在不同主机时，表示各自主机的目录。

### 华为910C

主机 `bm-jn-zs-zone1-910C-64G-10-110`，归档节点ascend110，实际验收物理卡4，活动容器 `yl-fengwu-910c`。

- 模型代码 `/public-flash/yanglei/Ai4s/fengwu`
- FlagGems基础包 `/public-flash/yanglei/Ai4s/FlagGems/src/flag_gems`
- 项目FlagGems补充 `/public-flash/yanglei/Ai4s/fengwu/fengwu_gems/backends/ascend`
- 模型侧优化还在模型包两个入口的 `utils/ascend_infer_opt` 和 `utils/ascend_train_opt`。

### 沐曦C550

主机 `bm-zksg-wx-zone1-d-mc550-64g-2-122`，归档节点metax122，实际验收物理卡0，活动容器 `yl-fengwu-metax`。

- 模型代码 `/public-flash/yanglei/Ai4s/fengwu`
- FlagGems基础包 `/public-flash/yanglei/Ai4s/FlagGems/src/flag_gems`
- 项目FlagGems补充 `/public-flash/yanglei/Ai4s/fengwu/fengwu_gems/backends/metax`
- 模型侧优化还在模型包两个入口的 `utils/metax_infer_opt` 和 `utils/metax_train_opt`。

### 摩尔线程MTT S5000

主机 `bm-mthreads-bjsjq-zone1-moer-s5000-80g-38-16`，归档节点mthreads16，实际验收物理卡7，活动容器 `yl-fengwu-moore-data-musa7`，本轮训推共用此容器。

- 模型代码 `/datapool/yanglei/Ai4s/fengwu`
- FlagGems基础包 `/datapool/yanglei/Ai4s/FlagGems/src/flag_gems`
- 项目FlagGems补充 `/datapool/yanglei/Ai4s/fengwu/fengwu_gems/backends/mthreads`
- 模型侧优化还在模型包两个入口的 `utils/mthreads_infer_opt` 和 `utils/mthreads_train_opt`。

### 平头哥PPU ZW810E

主机 `dsw-766246-9578bd86-vmm4s`，归档节点thead229，实际验收物理卡0，活动容器 `yl-fengwu-pingtou-shared`。

- 模型代码 `/mnt/cpfs/yanglei/Ai4s/fengwu`
- FlagGems基础包 `/mnt/cpfs/yanglei/Ai4s/FlagGems/src/flag_gems`
- 项目FlagGems补充 `/mnt/cpfs/yanglei/Ai4s/fengwu/fengwu_gems/backends/thead`
- 模型侧优化还在模型包两个入口的 `utils/thead_infer_opt` 和 `utils/thead_train_opt`。

### 海光BW1101

主机 `bm-srwl-sh-zone9-d-bw1100-144g-1-2`，归档节点hygon1_2，实际设备BW1101及gfx938，验收物理卡0，活动容器 `yl-fengwu-hygon`。主机名中的bw1100不作为实际芯片识别依据。

- 模型代码 `/public-flash/yanglei/Ai4s/fengwu`
- FlagGems基础包 `/public-flash/yanglei/Ai4s/FlagGems/src/flag_gems`
- 项目FlagGems补充 `/public-flash/yanglei/Ai4s/fengwu/fengwu_gems/backends/hcu`
- 新海光推理数学补充 `/public-flash/yanglei/Ai4s/fengwu/fengwu_gems/inference/hcu`
- 新海光训练数学补充 `/public-flash/yanglei/Ai4s/fengwu/fengwu_gems/training/hcu`
- 模型侧准入与生命周期在两个入口的 `utils/hcu_infer_opt` 和 `utils/hcu_train_opt`。

### 容器路径和输出位置

五个活动容器统一只读挂载FlagGems至 `/root/FlagGems`，包位置为 `/root/FlagGems/src/flag_gems`。华为与摩尔原site packages位置、平头哥 `/workspace/FlagGems`保留兼容链接，最终指向这份活动代码。基础包校验成功后，项目补充在进程内映射到原`flag_gems.*`命名空间；仅看site packages链接无法定位全部优化。

令A为各平台上列Ai4s根目录。宿主手动入口分别是 `A/infer/applepen.sh`、`A/tests/train-short/applepen.sh`、`A/train/applepen.sh`；在相应目录直接执行 `./applepen.sh 卡号`。结果在 `A/results`，后台日志在 `A/logs`；训练run中的 `training_loss.jsonl`、最终checkpoint和计时JSON均落到宿主bind目录。旧版本保存在 `A/backups`；未修改的FG原始材料在 `A/sources/FlagGems-pristine`。带`before-ai4s-20261026`的旧容器属于备份，不是当前活动部署。

代码定位和宿主输出的证据为重部署summary及五份host output audit；10月28日又核对模型378项受控源码。卡号是本轮实际记录，不表示该卡被长期预留或当前空闲。

## 2 比较版本与原始已有功能

### 两个比较对象

原始目录为 `D:\项目_国产气象AI大模型\初期代码版本\FengWu\移植初步完成的整合统一版\UniCodeVersion1.0`。

最新模型目录为 `D:\项目_国产气象AI大模型\GitFengwu\models\ai4s\fengwu`，版本1.0.10，revision为 `unified-multiplatform-milestone-20261026`。工作区镜像是 `D:\CodeXworkspace\FengWuUnified`。下文源码路径均相对于最新模型目录；I表示`FengWu/networks/utils`，T表示`FengWu_train/utils`，G表示`fengwu_gems/backends`，R表示`fengwu_runtime`。

当前release清单SHA256为 `92c347649b98ad370d7cc21b2dcdc2c63d01c7fd40c057a4a92d23dc7c2b0ec8`。用于五国产重部署的压缩包SHA256为 `965efd54eb8e1a1b689db9b4c496486ec2d1d409bedf6118221bf358490fc826`。本地Git分支仍为FengwuInit，HEAD为 `bc7059bc87a4b86ff10b7227244af4135f64952d`；不能将工作区版本误称已经提交或推送的Git版本。

按排除pycache后的原始53个文件与当前release的378个受控文件逐SHA比较，共有47个同路径文件，其中32个字节不变、15个改变；另有331个当前新增文件，6个原始文件不在当前受控清单。新增数包含文档、测试、清单和控制层，不能换算为优化或算子数量。文件对照附录逐项列明。

### 原始已有内容不算新增优化

原始版已经有六后端识别、CUDA及NPU及MUSA设备抽象、部分设备Event计时、FlagGems自动接入及平台排除表、宿主applepen包装和结构化loss日志。因此“第一次支持国产卡”“第一次接入FlagGems”“第一次具备计时”均不符合此次差异事实。

原始训练配置已经是721×1440、batch 1、FP32、AMP关闭、AdamW、400轮cosine scheduler和 `use_checkpoint: true`。激活checkpoint用于反向重算，原始版就存在。新增的“只在最后一轮写checkpoint”控制的是磁盘输出，与激活重算是两件独立的事。

两份LGUnet主体、Attention、Blocks、位置编码、原始Dataset及均值标准差、checkpoint wrapper和基础训练YAML均与指定原始目录逐字节一致。优化主要通过受条件限制的运行时替换、项目核和外围数据输出路径接入；源文件未改不等于运行时完全沿用原执行路径。

训练仍保留138通道均值和方差输出、原Possloss及完整AdamW更新；推理保留69通道自回归输入更新、40个6小时预报时次和NC业务输出。训练权重与预报转换权重不能直接互换。未以减少分辨率、减少有效更新、开启AMP、缓存预测或丢弃方差通道换取成绩。

## 3 训练和推理的公共性能优化

### C1 推理在空跑阶段预分配锁页内存

原始循环每步调用 `pred_device.cpu().numpy()`，在正式循环中取得新的CPU输出存储。当前新增 `R/output_transfer.py` 的PreparedD2H，在正式40步之前申请与后端匹配的pinned CPU内存，建立NumPy视图，并与原CPU复制做全张量逐值一致检查。申请、首次触页和校验成本属于准备阶段。

正式每步改为向已准备目的地 `copy_(non_blocking=True)`，随后等待设备完成，再让CPU读取。实际D2H及其完成等待仍计入loop。这里改善的是锁页目的地和复用分配，不是把真实复制移到计时范围外，也没有宣称异步覆盖了计算。

华为先复制69通道原始FP32预测，再由CPU双精度反归一化返回独立数组，因此可复用一个286554240字节的槽。其他四平台先在设备生成FP64结果，40步各保留独立目的地，合计22924339200字节，约21.35 GiB。不能用一个可覆写槽保存全部40时次。代码检查主机及cgroup可用内存、shape及dtype和严格的步序。

控制项是 `FENGWU_PINNED_D2H=on/off`，国产默认on。此次五平台记录均为40次正式复制、准备期逐值检查通过。证据入口为 `R/output_transfer.py::PreparedD2H` 和 `FengWu/networks/run_fengwu.py::prepare_inference`。

### C2 把惰性初始化和编译放在正式推理前完成

新增可丢弃的准备迭代：克隆初始输入，在inference mode中执行模型、自回归cat、反归一化及输出准备，保留常量与编译缓存，恢复CPU和设备RNG。平台适配完成准备后再额外空跑一轮，正式输入及40个输出不被准备过程推进。海光还预热两线程分支调度。

原始版没有这一完整准备生命周期，因此首次kernel编译或库惰性初始化可能进入正式loop。当前编译成本仍保留在整程序墙钟和准备日志中。H100及沐曦记录正式循环新图数，五国产重部署分别完成冷运行和稳定复测；稳定复测观察到没有新增二进制kernel缓存。此举改善稳定测量与后续重复运行，不能推断首次启动全流程同比例加速。

### C3 磁盘checkpoint只在末轮保存

原始默认 `save_best: true`、`save_last: false`，每逢验证指标刷新best就保存完整checkpoint；不能写成原始必定每epoch输出一次。当前 `R/checkpoint_output.py::write_epoch_checkpoint` 默认last，仅在本次训练末epoch保存 `checkpoint_latest.pth`，中间仍更新原metric_best，但不写中间文件。

保留原 `model/optimizer/lr_scheduler/epoch/metric_best` payload、原序列化实现、激活checkpoint及其反向重算。`FENGWU_CHECKPOINT_OUTPUT=legacy`可恢复原save_best及save_last策略。若原配置禁用checkpoint写盘，仍尊重该禁用设置。

最新五项400轮训练均只有epoch400的最终checkpoint。实测checkpoint策略累计耗时约5.25至12.29秒，占完整端到端约0.088%至0.111%。因此本轮完整端到端与纯计算之间的余量已主要由GC、初始化、日志和控制等构成，不能继续归因于大量checkpoint写盘。仅末轮输出也意味着途中不再提供本策略产生的周期恢复点。

### C4 按可配置周期完成源读取 CPU处理与H2D

已确认指定原始版的Dataset每个batch读取样本各帧，CPU按原mean及std归一化，再在data_preprocess中逐batch拼接及H2D；没有每200轮的设备数据驻留。当前新增 `R/resident_data.py`，先规划固定训练和验证样本，按数据根、字段顺序、normalization摘要及时间戳去重源帧，调用原 `Dataset.get_data` 在CPU完成原FP32归一化、输入拼接及float处理，再集中上传输入和标签。

设备只缓存确定性的输入和目标，不缓存预测、loss、梯度、激活或优化器状态。其余epoch按原sampler及batch_sampler索引取设备数据；验证可共享相同输入目标对。DataLoader迭代器原CPU base seed消耗也保留，避免通过缓存意外改变后续随机序列。设备缓存由主进程管理，不把GPU tensor交给worker。

国产宿主默认 `FENGWU_DATA_REFRESH_EPOCHS=200`，400轮在第1和201轮真正重新打开源文件、CPU处理并完成H2D；刷新复用既有设备buffer，不额外维持第二套完整设备缓存。设置100即为第1、101、201、301轮；0恢复逐batch原路径。也可通过 `--data-refresh-epochs` 或站点defaults修改。所有刷新成本计入完整端到端，排除在纯计算窗口之外。

当前小样本是8个不同源帧、6个不同输入目标对，每轮6个train及2个validation batch。每次设备payload为5157976320字节，约4.80374 GiB；两次H2D合计10315952640字节。它不同于实际从源NPY读入的净数据量，因为各输入目标对仍有重叠帧。

按当前69字段、FP32和固定样本推导，原逐batch400轮需读取9600次帧，即662400次字段NPY载荷；驻留两次刷新仅16次不同源帧、1104次NPY载荷。净字段payload从2750920704000字节降至4584867840字节，减少至原来的1/600。该值不含NPY头、元数据和初始化，也不是物理硬盘读取计数；OS页缓存可能使真实设备IO更小。与此独立，逻辑H2D从3200个batch输入目标变为12个去重对上传，数据量减少至原来的1/266.67。

默认 `FENGWU_DATA_CACHE_MAX_GIB=8` 是输入目标payload上限，并非总显存预留。模型、优化器、激活、运行库及CPU临时内存另占空间。超预算在读取天气数组前明确失败，不静默丢样本。已验收模式限定确定性era5_npy_f32、process_num 0、batch 1、无constants、无赤道裁剪和无replay；实际大数据需满足这些条件及内存预算。运行中的样本时间戳表固定；磁盘值变化在下次刷新可见，新增时间戳不会自动发现。本功能不提供外部写入者的原子快照协议。

### C5 固定常量 掩码与无消费者结果的重复工作消除

多个平台把不可训练scale、RoPE三角系数提前放到目标设备，按静态几何、device及dtype缓存shift mask，减少逐block重建和隐式上传。仅在父block确实不消费attention mean且无相关观察hook时略去该归约；直接调用、需要save_attn或观察的路径保留完整结果。部分平台还保留原表层分支及真实代表调用。

这类静态缓存与C4天气输入缓存不同。前者缓存只依赖模型几何的常量，后者按N轮刷新实际气象数据。沐曦训练最终组合只部署RoPE及loss视图，不能把其他平台或沐曦推理的static及window方案混算成其训练收益。

### C6 平台DataLoader与非驻留数据路径配置

原始公共YAML为num_workers 0、pin_memory false、persistent_workers false。当前保留基本YAML原字节，同时新增平台配置：华为、沐曦、海光使用2个worker且不锁页；摩尔使用1个worker且不锁页；平头哥使用2个worker且锁页。各平台prefetch_factor为1、persistent_workers为true。它们是此前逐batch取数路径的预取及worker生命周期优化，参数位于 `FengWu_train/config/platforms`。

当前N为200的设备驻留由主进程完成原数据处理及上传，稳态不通过这些worker反复读天气文件，不能再将预取收益与驻留收益重复相加。N为0时仍按平台配置运行原逐batch数学路径；这不等于把平台DataLoader配置也回退成指定原始YAML。不同后端保留不同pin设置，不把CPU锁页对D2H的收益直接推断成任意训练H2D场景的收益。

## 4 各平台推理优化

### I1 H100的Inductor路径

相对原始eager入口，增加受版本及H100型号限制的 `torch.compile`，使用Inductor、固定shape、允许图断开，记录每张FX图及准备后新增图数。编译并发固定最多2，缓存外置。保持FG关闭、FP32参数及输入、AMP关闭和原生精度策略；检查Parameter身份没有改变。新增路径来自已验收的历史适配器原字节，并非1.0.10重新设计的数学核。

源码为 `I/h100_infer_opt.py`。训练仍使用原生Torch eager，没有新增H100训练专属融合核。国产默认的数据刷新和锁页D2H没有自动强加给H100；报告中的H100最新端到端是估算，不能用其证明已部署这些IO优化。

### I2 华为910C

RoPE按窗口几何切tile，把原mul、加减和拼接融合；对选定32及64维局部形状从原QKV存储直接生成Q及K，减少连续化副本。192维负收益族保留原路径，不一概替换。提前上传常量，并验证常量往返数值及参数存储指针。

全局及合格的局部Attention选择厂商 `npu_fusion_attention` FP32路径，缓存bool mask；其他局部族仍保留真实FG softmax及mean。Linear按shape、weight stride及bias合同选择原生厂商实现，并对额外合格形状冻结策略；剩余矩阵仍走原FG。推理原生HF32按已接受策略开启，FP32存储不等于每条内部乘法严格IEEE。

反归一化由设备FP64广播运算改为复制原始FP32后，在CPU以原FP64 means及stds完成先乘后加。`host_denorm.cpp`及对应共享库使用2个CPU线程，禁止FMA收缩，输出独立FP64数组。该CPU数学耗时单列并加回推理主计算时间，本轮为0.880049秒，不能隐藏到IO中。

源码入口为 `I/ascend_infer_opt/__init__.py`；关键文件是 `rope_tiled.py`、`rope_qk.py`、`attention_fused.py`、`linear_selected.py`、`linear_expanded.py`、`policy.json`和 `host_denorm.cpp`。厂商FA及Linear不算FG覆盖。NPUGraph、多流、TorchAir局部MLP和失败的手写Attention未进入最终组合。

### I3 沐曦C550

卷积后的BasicLayer、BasicLayer_up及全局net分段Inductor，首个表层编码层保留eager及真实FG。整编码器会遇到厂商卷积布局契约问题，因此没有采用整网强行compile或关闭断言。关闭该环境不利的comprehensive padding及cudagraphs，准备后记录正式循环新图，提前上传scale及三角系数并缓存静态mask。

私有精确索引核合并全分辨率channels last拼接、Q及K配对RoPE与布局；全局FP32 softmax冻结4 warps，正式运行不再调优。GPU反归一化单遍完成FP64乘及加，禁止FMA，保留原双精度输出。

两类全局BMM和合格Linear addmm.out由进程内C++桥选择原生厂商TF32矩阵路径，检查shape、stride、dtype、eval模式和alias；三类静态权重的等值连续化缓存按指针及版本失效，参数身份及值不变。其他族保留FG。厂商BLAS与私有核不因接口名称而计入FG。

源码为 `I/metax_infer_opt` 的入口、`native_matrix.py`及桥接C++、`cat.py`、`rope.py`、`mask_cache.py`、`global_softmax.py`、`denorm.py`及 `policy.json`。FP32融合SDPA、在线Attention、CUDAGraph和通用FG BMM固定TF32块均未成为最终收益来源。

### I4 摩尔线程S5000的布局与融合

保留第一阶段的常量及mask缓存、配对RoPE、window pack及unpack与shift及roll索引融合、72列mask加softmax融合、V打包和FP64设备反归一化。进一步在 `round2` 部署九类helper，逐项如下。

| helper | 实际改变 |
|---|---|
| unused_mean | 略去未消费且未观察的attention mean，保留原代表路径 |
| layout_opt | PatchEmbed转置及PatchMerging四分块gather与PatchExpand重排，原norm及Linear保留 |
| selected_norm | 在合格eval及pre norm和Identity drop path下融合残差加法与norm2，192维保留原路径 |
| surface_layout | 五个真实表层block的窗口及mask布局融合，保留原softmax、V及原生矩阵 |
| conv_layout | 转置卷积前一次精确NHWC存储至连续NCHW整理 |
| decoder_cat | skip concat合成一次精确索引搬运 |
| norm_chain | 合格相邻block复用残差与下一norm1结果，减少全张量读写 |
| head_layout | 最后多次cat合成一次gather，完整138通道都保留 |
| rope_scale | Q乘scale并入RoPE store前，保持FP32运算及舍入顺序 |

这些是推理专用布局和点操作融合，未部署整网compile。源码为 `I/mthreads_infer_opt` 的入口、`window_fused.py`、`rope_pair.py`、`masked_softmax.py`及 `round2`。

### I5 摩尔线程推理的跨H100精度修复

仅对同平台原版一致不足以保证长自回归接近H100。早期跨H100末时次曾只有17/34场通过。当前在TF32乘法操作数边界采用显式round to nearest even，把RNE并入已有window、RoPE及Q scale、残差norm、GELU和softmax生产者，减少额外全张量量化搬运。通过存储来源标记避免重复处理；Linear只缓存非持久打包buffer，原Parameter和state_dict不变。

另对六处ConvTranspose2d局部关闭muDNN TF32，执行IEEE FP32，并用try finally恢复开关；Conv2d和其他矩阵仍保持已接受策略。残差状态、原模型输入和FP64反归一化不整体量化。FG排除仍为addmm、mm、bmm、mul，没有通过新增排除绕过验收。

该修复既改善末时次正确性，也在当时三组成对40步中改善性能；不把不同日期的最短值相加为总收益。源码为 `I/mthreads_infer_opt/precision.py` 与 `G/mthreads/fengwu_inference_precision.py`。后者包含RNE及对应生产者核。该eval专用策略不接入训练；最新34场均通过固定H100门槛。

### I6 平头哥的保守精确融合

采用Q及K配对RoPE和布局、window pack及unpack及roll、静态mask缓存、72列mask加softmax融合、V打包、PatchEmbed连续化和GPU FP64反归一化。仅省略确实未消费且未观察的mean，原表层编码分支保留。Q scale继续原FG mul，`FUSE_SCALE=False`。

保持原生TF32设置及原FG MM内部精度，不部署torch.compile、FG TF32 RNE或TF32x3重写、额外out排除和自动调优。研发阶段曾有更快但误差更大的矩阵精度候选，用户最后选择当前保守方案。历史同环境完整40步与原FG基线全部69通道逐位一致；这不等于与H100逐位相同。

源码为 `I/thead_infer_opt` 中入口、`rope_pair.py`、`window_fused.py`、`mask_cache.py`、`masked_softmax.py`和 `denorm_candidate.py`。

### I7 新海光gfx938的矩阵 布局与分支调度

BW1101单独做架构、Torch及Triton及HIP、输入及权重资产、源码及精度合同准入。沿用已资格化的精确布局、RoPE及Q scale、window及mask、无消费者mean消除、残差LayerNorm及跨block carry，FP64反归一化仍在GPU且计入计算段。

矩阵不按API全盘替换，而按真实Linear及BMM的shape和stride冻结有收益规则：8类Linear及合格全局QK和PV，其他形状回原FG。部分项目乘法使用范围保护的TF32 RNE及缩放后FP16临时承载、FP32累加；另一部分使用显式FP32 RNE操作数和私有XF32 BLAS句柄。公开模型输入、参数与输出仍FP32、AMP关闭，但不能称所有内部乘法均严格IEEE，也不能称上述模拟是原生TF32指令。

六个独立encoder及六个独立decoder使用2个工作线程及私有设备流，显式连接等待、allocator生命周期及最终拼接顺序。所有依赖完成后才计时结束及释放句柄，不把enqueue当作计算完成。训练不使用此多流路径。

源码入口是 `I/hcu_infer_opt/gfx938.py`；数学和调度在 `fengwu_gems/inference/hcu` 的 `layouts.py`、`routing.py`、`scaled_rne.py`、`private_xf32.py`、`private_blas.py`、`residual_norm.py`和 `branch_streams.py`。厂商BLAS不算FG；额外打包或补偿FLOPs不加到科学工作量分子。当前不启用Inductor。

旧BW1000及gfx936仍保留独立条件分支 `legacy.py`、`out_adapter.py`及tile合同：表层eager、部分Inductor、out overload适配等只属于旧硬件资格，不能写成当前gfx938在使用或已重新验收的优化。

## 5 各平台训练优化

### T1 训练优化的共同要求

训练融合必须同时提供完整一阶反向VJP，保持原checkpoint重算、原Parameter身份、optimizer绑定、state_dict结构和随机序列。只把推理核的requires grad限制删掉不能得到正确训练。组件前向、输入及参数梯度、完整一次AdamW更新、短训和长训loss是不同层次的验证。

部署适配器按已接受条件安装并在结束时可逆卸载。沐曦及海光在原入口真正执行model.train之后安装，避免提前eval状态导致回退；平头哥有额外冷步回滚。几何、软件及源码不符时按auto或on的既定策略明确回退或报错，不能关闭guard冒充兼容。

### T2 华为训练

第一层是不可训练常量预载、按几何缓存原FP32 mask，以及仅在父block不消费且没有观察时省略mean。保留原表层分支、需要观察的完整return和真实代表路径；不改变Attention及MLP数学、checkpoint wrapper或RNG。

第二层是完整FP32 RoPE前向及一阶VJP，覆盖局部32、64及192维和全局90×180×192几何。按窗口分块、保持原乘加减及反向关联顺序，禁额外FMA，不存额外冗余激活。训练matmul HF32关闭、conv HF32开启，不套用推理的厂商FA或Linear策略。

源码为 `T/ascend_train_opt/ascend_static.py`、`ascend_rope_complete.py`及 `ascend_static_rope_complete.py`。历史完整138通道预测逐位一致、完整更新门禁通过，但部分短测loss超过辅助1e-6筛线，原记录与用户接受边界保留。训练FA完整更新超原门槛、window负收益、未联合验收的foreach热发射组合均未部署。

### T3 沐曦训练

显式FP32 RN配对RoPE及Q scale和完整一阶VJP，保留原V别名及stride，反向以单写者写回原QKV布局，减少转置再clone。实际vendor RN语言及IR来源参与校验，不能仅凭“禁止FMA”开关就认定正确舍入。表层编码分支保留原路径，观察hook存在时保留完整调用。

Possloss只把mean、target及log_var等组织成连续二维视图，仍执行原FG及ATen softplus、exp、pow、mul、mean及其反向，归约调用与目标函数不变。该布局优化减少复杂rank及broadcast的调度开销，没有用近似loss代替原目标。

源码为 `T/metax_train_opt/rope.py`、`flat_loss.py`及入口的 `after_original_train`。最终完整138输出、梯度、参数及AdamW门禁通过；短测辅助1e-6并非全部通过，后续400轮按原整体loss规则验证。连续V原型、整体loss Inductor、负收益strict addmm或TF32x3、未资格化static及window草案不计入最终训练。

### T4 摩尔线程训练

配对RoPE前向及完整VJP保留原V视图；window及roll以精确pack、unpack和逆VJP减少大rank拷贝；扩大合格窗口范围，同时留一个原shifted block。PatchMerging及PatchExpand采用精确整数索引和对应逆变换，原norm及Linear顺序不变。

缓存raw及head dense静态mask，利用flat一维视图调用原FG add，减少高rank广播；省略未观察且父block未消费的mean。所有新增布局核覆盖真实几何及checkpoint重算。训练GEMM和softmax精度不改，不包含推理后加的RNE及转置卷积IEEE修复。

源码为 `T/mthreads_train_opt/train_rope.py`、`train_window.py`、`train_static_masks.py`、`train_pyramid_layout.py`及入口。完整一次更新及绑定门禁通过，短测仍有部分辅助loss差异，保留接受记录；最新400轮整体轨迹通过。

### T5 平头哥训练

采用RN RoPE及Q scale完整VJP、原V布局、window及roll精确正逆布局、Patch merge及expand、静态mask与flat原FG add、未消费mean消除。原表层编码器及原矩阵内部精度保持。通用FG MM只将进程内autotune候选约束为已验证的16×32×32、4 warps、1 stage，避免病态搜索，不重写该MM数学核。

为通过实际冷启动对照，正式有效训练前，用首个真实batch执行一次原版forward、checkpoint重算、backward及AdamW，再完整恢复模型、optimizer、scheduler、梯度、绑定和Python及NumPy及CPU及设备RNG，然后安装优化。回滚步骤额外有效更新为0，开销计入完整端到端，不加到有效FLOPs及有效batch数。

源码为 `T/thead_train_opt` 的 `cold_start.py`、`state.py`、`train_rope_rn.py`、`train_static_rope.py`、`train_window.py`、`train_pyramid_layout.py`及入口；MM启动配置在 `R/runtime_guard.py::configure_training_launch`。仅从头训练资格化，resume按原auto或on规则处理，不能将其宣称为已验证续训优化。

### T6 新海光训练

保持串行、原生Torch matmul TF32关闭及cudnn TF32开启、precision highest、原GEMS TF32策略和排除表。采用RN RoPE及Q scale与单写者VJP、原V视图、Possloss二维视图、window与roll正逆索引、静态mask和flat加法、未消费mean、Patch merge及expand正逆布局。HCU缺少对应mul rn时，以显式FP32边界及禁FMA并检查实际IR保持约定顺序。

矩阵只对两个完整更新通过的精确BMM签名使用私有标准FP32 BLAS句柄，math mode读回0，原FP32输入及输出保留，其他形状回原FG。曾有四形状方案完整更新失败，最终没有照搬。该路径不含推理的XF32、RNE运输、FP16临时承载及两线程分支调度。

源码为 `T/hcu_train_opt` 准入入口，以及 `fengwu_gems/training/hcu` 的 `rope.py`、`loss_views.py`、`attention_layout.py`、`window.py`、`mask.py`、`pyramid.py`、`fp32_bmm.py`和 `bmm_shapes.json`。完整更新通过；短测极小loss差异及原失败保留。GELU显式平方和双流反向失败；另一个独立GELU索引候选未与最终BLAS联合验收，不能叠加进当前组合。

## 6 FlagGems新增补充与基础重建

### F1 项目补充的组织和通用算子族

指定原始目录没有完整FlagGems源码，所以本文能证明“模型包新增了这些补充”，不能仅凭此断言厂商基础目录里的每一处差异都在本阶段首次开发。当前将项目补充收敛在 `fengwu_gems`，通过loader校验基础全源集合后在原 `flag_gems.*`命名空间加载；不写安装目录，不在同一进程切换后端或重复注册。

五套backend补充共159个受控文件，分别华为34、沐曦27、摩尔27、平头哥30、海光41，包含策略JSON。新海光训推数学补充另各9个文件，模型侧opt也另列。159不是159个算子，更不是159项实际执行覆盖。

| 算子族 | 新增或改造的方法与边界 |
|---|---|
| mean及mean_dim | 按非最内层连续布局、行批量及特定尺寸选择归约，减少通用stride开销；不替换未匹配输入 |
| softmax及backward | 72列多行批处理和实际小N反向核；全局大行及不同平台策略单列 |
| LayerNorm | 特定通道及行布局的批处理或persistent路径，保留epsilon及权重；被训练排除的backward不能算实际FG覆盖 |
| mul | 华为top1至top11布局及广播族，其他后端移植stride-aware及portable路径；公共入口按选择器接入，兼容的旧backward类不代表全部启用 |
| add sub neg及add inplace | 连续或已测广播布局的点操作，保持alpha、dtype和inplace或alias语义；直接写回减少不必要临时拷贝 |
| mm addmm bmm | 合格shape及stride的tile、bias及alpha beta处理；FP32 strict核与特定HCU准TF32策略分别管理，原生BLAS单列 |
| GELU及backward | 保留原none或tanh公式及舍入边界，对实际布局做发射和索引优化 |
| copy cat stack及to copy | 连续、转置或广播布局的精确搬运，处理真实out及存储语义；CPU或跨设备传输按准入回原路径 |
| addcdiv及softplus backward | 补足训练缺失入口，先保留官方语义，再按平台policy选已资格化候选 |
| foreach优化器族 | add、mul、div、lerp、addcmul、addcdiv及sqrt的真实FP32 TensorList设备路径；有界分段或逐tensor发射，保留更新公式 |
| convolution backward | 其他四后端保留模型特定batch 1及3×2 stride 2核与注册入口；训练显式排除时实际仍走原生，不能算该核已执行 |

dispatch只做dtype、device、shape、stride、布局和语义条件判断；operators保存数学核及launch；ops包装和厂商backend glue负责选路及fallback。这种分离便于把五平台同类策略整理在一版源码中，又保留不同kernel及软件资格。

### F2 各后端的专项补充

华为补充了原有mul热点布局族、非最内层mean、72列softmax、LayerNorm、addmm及后续GELU前反向、softmax反向、sub、add、neg、add inplace、stack、mm及mean专项核。只认公共入口实际选择的前向路径；源码保留的试验性mul反向API不自动成为正式训练策略。addcdiv及softplus目前选择官方语义，candidate policy关闭。

沐曦在portable族上增加精确dense to copy、已测broadcast add inplace及末维cat专项核；同类addmm、LayerNorm、mean、mul、softmax按固定policy接入。缺失点操作的candidate policy关闭，不能把保留的候选文件算作当前加速项。

摩尔增加strict FP32 addmm及BMM特定tile、broadcast strided mul、flat及transpose copy专项核，以及前述推理RNE生产者。缺失点操作的candidate policy按实际布局开启，未匹配回官方语义。矩阵和mul受训推排除表限制，不能把源码中存在的所有新核都说成正式模型已使用。

平头哥增加批量BMM、实际shape的deep MM及addmm followup和点操作专项路径。addcdiv及softplus候选使用runtime标量、受限grid、固定工作块及严格FP32边界减少重编译及搬运，但仍仅匹配policy。推理保留原MM精度，不采用研发TF32改写。

海光除portable族和deep或extra addmm外，有特定LayerNorm及mean、copy及to适配和带保护的TF32 RNE模拟。`fengwu_hcu_tf32.py`将预打包与可表示性检查放在可复用阶段，保留FP32公开张量及累加；不可将其描述为硬件原生TF32。新gfx938的专用数学和BLAS路由另见I7及T6。

KernelGen相关policy中的采集几何、原始device字符串及历史筛选结果是来源材料，实际是否命中仍由当前运行谓词及成功launch决定。候选文件名、旧研究注释或import成功都不能单独证明在本轮执行或产生收益。

### F3 训推排除与精度策略分开

原始版以公共排除加平台追加为主；当前新增workload专用策略及注册核验，修复同一排除表不能兼顾训练反向、推理快路径和厂商实现的问题。下表为源码显式排除，真实有效项及厂商自身排除另外记录在RuntimeEvidence。

| 平台 | 推理显式排除 | 训练显式排除 |
|---|---|---|
| 华为 | conv2d add | conv2d layer_norm_backward slice_backward mm add neg |
| 沐曦 | cat addmm | conv2d layer_norm_backward slice_backward convolution_backward cat copy_ bmm |
| 摩尔 | addmm mm bmm mul | conv2d layer_norm_backward slice_backward mm addmm bmm convolution_backward mul |
| 平头哥 | addmm bmm copy_ | conv2d layer_norm_backward slice_backward mm convolution_backward addmm bmm copy_ |
| 海光 | cat add copy_ | conv2d layer_norm_backward slice_backward cat stack convolution_backward mm copy_ |

源码是 `R/flaggems.py`。native TF32或HF32开关仅作用于原生Torch，不能据此推断FG内部dot精度。华为训练与推理不同、HCU训练与推理不同、摩尔eval专用修复与训练不同，均保留明确合同。

### F4 从未修改原始材料重建基础包

新部署先备份旧个人FG，再从原始Git归档或wheel恢复未修改材料，应用固定来源差异并核对整个源码集合，随后只读挂载。重建工具拒绝覆盖已存在输出，检查原始归档SHA和最终文件集；不是将一份修改过的旧目录重命名为pristine。

| 平台 | 未修改材料 | 原始文件数 | 合格基础文件数 | 固定增改文件数 | 删除数 |
|---|---|---:|---:|---:|---:|
| 华为 | Git 98fae44cdf2898f39c7f24f080d7c88b83d7c593 | 1697 | 1720 | 35 | 0 |
| 沐曦 | Git bc598906b9e495907bc0efbf20e24302b339f2fe | 1744 | 1760 | 30 | 0 |
| 摩尔 | flag_gems 5.0.2原wheel | 1396 | 1413 | 27 | 0 |
| 平头哥 | Git 6d8afe3d04d5280a4ed0a971583031f3fe3abe48 | 1658 | 1677 | 31 | 0 |
| 海光 | 同上游原始归档再补厂商基础适配 | 1658 | 1663 | 66 | 15 |

固定增改合计189个文件，是基础重建资料，与模型包159个overlay文件不是同一集合。海光旧恢复树没有可核实Git信息，不补造其原厂商commit。不能把全部基础差异算作对UniCodeVersion1.0的新增性能优化。

本地重建资料在 `D:\项目_国产气象AI大模型\GitFengwu\models\ai4s\deployment\fengwu-1.0.10-20261026`，包括原始来源摘要、固定patch、重建脚本、许可证和完整源集验证。包内 `fengwu_gems/catalog.json`规定合格基础源前提；改变Torch、Triton、SDK或基础FG需重新适配验收，不能只重算SHA消除报错。

## 7 统一源码 部署与可维护性改造

### E1 共用运行层与独立平台数学

两个入口原有的accelerator及flaggems runtime收敛为 `fengwu_runtime`，原utils保留兼容转发，维持历史pickle类路径。统一lifecycle接口调度各平台训练和推理适配器，模型文件不复制五份；平台数学、precision和软件合同分别保留。一个进程只使用一个workload和后端。

发行新增version、release、provenance、source inventory、control migrations及guard migrations。启动前校验受控源，记录实际解释器、设备、厂商、dispatch key和注册成功项；设备不可用或平台冲突时拒绝静默CPU fallback。注册成功不等于设备kernel已覆盖科学计算。

1.0.10的国产数学实现与已接受1.0.9逐SHA相同；本版补入历史H100适配器及必要控制和版本元数据迁移。它属于统一交付，不另造国产数学加速成绩。固定清单下的新说明文档放在ai4s/docs，不改378项发行源及其manifest。

### E2 站点配置与宿主手动命令

原applepen中大量容器名及路径分支收敛到共同 `scripts/site_launch.py` 及站点JSON，源码和节点路径分开。输入模型资产只读链接到包外，物理卡与容器映射、可见设备、宿主bind、输出路径及站点defaults在启动层处理。摩尔固定物理卡绑定不能靠容器内改可见号假装切卡。

所有新部署使用同一模型发行包，站点各自保存容器及目录配置。训练、推理和短测均从宿主 `./applepen.sh 卡号` 实际提交，不用直接docker exec长命令替代手动入口。后台日志、trainloss、NC及checkpoint经宿主与容器dev及inode及内容摘要核对；容器可写层无这些正式结果。

编译缓存与临时目录外置到我方宿主临时区，控制编译并发；CPFS上不支持的Unix socket等放本地磁盘。资产、模型源和结果分离，回滚保留旧目录及旧容器，不改共享公共框架或其他作业。源码相同、CPU检查通过、设备验收和长测完成各自独立记录。

### E3 数据依赖和Git字节稳定性

训练requirements转发到根目录的受控依赖说明，避免按原旧通用Torch固定版本覆盖厂商环境。71通道数据转换工具取消历史写死机器路径，源目录及目标目录改显式必填，转换数学未改变。缺省环境安装不写入GPU厂商框架。

`.gitattributes`及父仓库相关hook排除保护已资格化源字节，避免CRLF、formatter或encoding变换使SHA失效；只读检查仍保留。Git往返、归档、CPU测试和站点dry run提供可复现依据，但不以它们替代设备性能和数值验证。当前没有替用户stage、commit或push。

### E4 覆盖审计和测试体系

新增固定原生语义分母D及项目覆盖计算，成功执行集合F必须有源码SHA、实际launch、硬件回链和语义映射，按去重交集计算种类覆盖。融合可以减少调用及中间张量，不缩小D；native BLAS、Inductor、纯CPU控制和仅数据打包不自动计FG数学覆盖。

历史已接受训练种类覆盖为华为34/41、沐曦33/38、摩尔36/42、平头哥36/42、海光33/38；推理常用固定20类，华为及新海光记录与其专门审计对应。各平台审计窗口及分母不同，不能把这些数合为统一调用、时间或FLOPs占比。本轮未重新跑完整硬件覆盖审计，复用了原合格数学源和门禁，记录来源链。

新增CPU检查覆盖配置、loader、来源、计时、checkpoint输出、驻留刷新及入口规则等。最近本地无Torch环境71通过及2跳过；五个实际容器均73通过。CPU语法及控制测试不能代替训练反向组件和40步科学诊断。

## 8 计时和MFU的统一口径

计时与报表改造提升可解释性，不作为数学加速项。普通入口不再开启StepProfile或活动采样，不把旧单batch硬件kernel忙碌时间与当前普通stream区间混比。历史profiler工具仅保留离线证据。

训练纯计算在输入及H2D完成后开始，在loss标量D2H前结束，累计全部train及validation batch；包括zero grad、前向、loss、反向、激活重算及优化器的设备工作。设备Event优先，不支持时明确记录有完成等待的墙钟回退。段内主机提交和stream等待空隙仍存在，因此不是纯kernel忙碌时长。完整端到端从宿主启动到最终摘要前，包含导入、初始化、刷新、日志、GC、checkpoint和退出前处理。

短测从主时间及工作量对称剔除第一个有效train及validation冷批，原始完整值另存；400轮长测保留首批。平头哥已回滚冷步不是有效更新，也不重复累计。

推理主计算为原accelerator compute，包括模型、cat及设备反归一化和等待，华为额外加入CPU数学反归一化。推理次指标“端到端”严格指正式40步loop，包含D2H及循环控制，不含准备、循环后拼接和NC写盘；整程序墙钟另列，不能称loop为完整程序端到端。

有效计算量为推理每步16.29 TFLOP、40步651.6 TFLOP；训练每batch65.16 TFLOP包含重算，验证每batch16.29 TFLOP；400轮2400训及800验共169416 TFLOP。MFU百分数等于100乘有效TFLOP除以峰值TFLOPS与对应时间。固定分子不因消掉冗余搬运或未消费mean而改小，不将打包及补偿多算的FLOPs加进去。

比较峰值按项目约定采用H100 494.5、华为188、沐曦160、摩尔215、平头哥65、海光170 TFLOPS。这是项目比较分母，不能替代实测峰值或统一厂商硬件规格。相对MFU为同任务该平台MFU除以H100 MFU；大于100%不表示绝对速度超过H100。

## 9 最新部署的训推结果

以下国产推理为10月26日稳定40步，训练为同轮提交且10月28日核验完成的400轮。表中时间单位为秒，MFU单位为百分数。H100纯计算沿用历史实测，端到端及其MFU为估算；没有本轮H100新作业。

### 推理40步

| 平台 | 纯计算秒 | 端到端秒 | 计算MFU | 端到端MFU | 相对计算MFU | 相对端到端MFU |
| --- | --- | --- | --- | --- | --- | --- |
| H100 历史及估算 | 7.413 | 8.612 估 | 17.775 | 15.300 | 100.00 | 100.00 |
| 华为910C | 21.652 | 21.937 | 16.007 | 15.800 | 90.06 | 103.27 |
| 沐曦C550 | 22.538 | 23.245 | 18.070 | 17.520 | 101.66 | 114.51 |
| 摩尔S5000 | 19.939 | 20.365 | 15.199 | 14.882 | 85.51 | 97.27 |
| 平头哥PPU | 20.695 | 21.499 | 48.440 | 46.629 | 272.53 | 304.76 |
| 海光BW1101 | 25.422 | 26.025 | 15.077 | 14.728 | 84.83 | 96.26 |



### 训练400轮

| 平台 | 纯计算秒 | 端到端秒 | 计算MFU | 端到端MFU | 相对计算MFU | 相对端到端MFU |
| --- | --- | --- | --- | --- | --- | --- |
| H100 历史及估算 | 3311.952 | 3467.354 估 | 10.344 | 9.881 | 100.00 | 100.00 |
| 华为910C | 10875.885 | 11086.641 | 8.286 | 8.128 | 80.10 | 82.26 |
| 沐曦C550 | 10825.373 | 10946.675 | 9.781 | 9.673 | 94.56 | 97.90 |
| 摩尔S5000 | 7164.433 | 7298.884 | 10.999 | 10.796 | 106.32 | 109.26 |
| 平头哥PPU | 5814.578 | 5937.998 | 44.825 | 43.894 | 433.33 | 444.23 |
| 海光BW1101 | 10613.727 | 10759.158 | 9.389 | 9.262 | 90.77 | 93.74 |



### 整程序墙钟和训练余量

| 平台 | 推理程序秒 | 训练余量秒 | checkpoint秒 | GC及barrier秒 | 刷新秒 |
| --- | --- | --- | --- | --- | --- |
| 华为910C | 78.720 | 210.755 | 12.286 | 133.919 | 5.191 |
| 沐曦C550 | 118.867 | 121.302 | 11.844 | 67.741 | 7.443 |
| 摩尔S5000 | 187.986 | 134.451 | 7.268 | 91.635 | 5.106 |
| 平头哥PPU | 175.612 | 123.421 | 5.252 | 50.695 | 4.797 |
| 海光BW1101 | 111.449 | 145.432 | 11.225 | 81.773 | 14.633 |

训练余量为完整端到端减纯计算。GC及barrier和checkpoint为日志分项；刷新处于另有包含关系的墙钟范围内，不能将表列机械相加当作严格互斥分解。初始化、调度、日志及其他CPU工作也在余量中。

### 末时次预报正确性

| 平台 | 场平均误差百分数 | 最差误差百分数 | 最差场 | Z500百分数 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 华为910C | 0.402038 | 1.300307 | v500 | 0.009567 | 34 场通过 |
| 沐曦C550 | 0.158203 | 0.491050 | v500 | 0.003866 | 34 场通过 |
| 摩尔S5000 | 0.369691 | 1.211676 | v500 | 0.009790 | 34 场通过 |
| 平头哥PPU | 0.165125 | 0.507216 | v500 | 0.003508 | 34 场通过 |
| 海光BW1101 | 0.439237 | 1.425326 | v500 | 0.009891 | 34 场通过 |

### 完整400轮loss正确性

| 平台 | train误差百分数 | val误差百分数 | 单轮超5数量 train及val | 结果 |
| --- | --- | --- | --- | --- |
| 华为910C | 0.590958 | 0.874674 | 0 / 7 | 整体通过 |
| 沐曦C550 | 0.807183 | 1.102204 | 1 / 7 | 整体通过 |
| 摩尔S5000 | 0.642782 | 0.865954 | 0 / 3 | 整体通过 |
| 平头哥PPU | 0.688372 | 0.942488 | 1 / 7 | 整体通过 |
| 海光BW1101 | 0.629036 | 0.927944 | 0 / 4 | 整体通过 |

### 正确性和性能证据的边界

五国产均有40份NC结构、时次、网格、dtype和有限性检查；跨固定H100逐字段全网格比较覆盖240小时末时次34场，按原相对MAE规则逐字段小于5%。不能据此称其余39时次也全部做过同样跨H100逐字段比较，更不能称与原版或H100逐位一致。

完整训练400行loss逐epoch匹配H100科学参考，分别对train及validation使用100乘Σ绝对误差除以Σ参考绝对值，原5%整体门槛不变。五平台两列均通过，但少量单轮超过5%；这些单轮记录保留，不改成“每轮都通过”。最终checkpoint实际CPU读取，epoch400、1177个模型tensor及3531个optimizer tensor全有限、Adam step均为2400，metric_best与最小validation loss一致。此验证不代表最终权重逐位相同，也不是训练后权重的新预报技巧验收。

H100端到端估算沿用此前约定：取五国产当前非计算余量与历史余量之比的中位数，仅缩放H100历史非计算余量，再加历史计算时间。推理中位比例0.107567，训练0.039119，对应估算8.612414秒和3467.353879秒。五种映射所得范围分别约8.393至13.532秒、3410.106至3506.989秒，只是映射敏感性范围，不是置信区间。依赖估算的端到端相对MFU须随估算一起解释。

指定UniCodeVersion1.0没有一套经证明逐字节对应、且与当前相同节点及计时合同的成对性能记录。因此本文提供可验证的源码差异和最新绝对成绩，不给出“相对该指定原始版整网加速若干倍”的无依据总数。历史各阶段成对实验有各自日期及范围，不能跨节点或跨口径累加。

## 10 未采用方向与后续使用条件

| 范围 | 不在当前正式组合中的方向 | 原因或使用条件 |
|---|---|---|
| 华为推理 | NPUGraph及多流、局部TorchAir、部分手写Attention及window | 无收益、负收益或资源限制 |
| 华为训练 | 厂商融合FA、window替换、未联合验收的热foreach组合 | 完整更新未过线或性能不合格 |
| 沐曦推理 | 整编码器compile、FP32 SDPA、在线Attention、CUDAGraph | 布局契约、环境能力或性能问题 |
| 沐曦训练 | 整体loss compile、连续V最终路线、TF32x3及static window草案 | 梯度或完整更新、性能、联合资格不足 |
| 摩尔推理 | 整网及MLP compile、全局PV粗放FAST TF32、全局关TF32 | 慢或长AR数值不合格 |
| 摩尔训练 | eval专用RNE和转置卷积精度补丁 | 属于不同工作负载，未混入训练 |
| 平头哥推理 | 更快的FG TF32 RNE或TF32x3、Q scale后期候选 | 保留用户接受的保守原MM精度方案 |
| 平头哥训练 | 无完整状态回滚的额外冷步、直接续训资格 | 会改变有效更新或尚未验收 |
| 新海光推理 | 沿用gfx936资格、Inductor、小窗口BMM全替换、第三线程 | 架构不同或收益不足 |
| 新海光训练 | 四形状BLAS、GELU平方、双流反向、未联合的GELU索引 | 完整更新失败或非当前组合 |
| 公共数据路径 | 任意数据模式、超预算静默子集、自动发现新时次 | 当前仅资格化固定确定性数据模式 |

生产数据若更换字段、样本规模、动态增强、replay、多卡、batch、模型几何或训练恢复方式，应重新确认驻留内存及sample身份、适配器准入和数值边界；N可配置不等于这些模式已验收。模型版本相同也不意味着可跳过厂商软件与FG基础验证。

## 11 源码差异和证据索引

正文按优化机制归类，配套文件级附录覆盖全部378项受控文件及原始53项SHA，给出当前新增、改变、不变和原始仅有文件、分组及Python符号行号。共享文件unified diff同时保留，方便逐行审阅。该附录统计文件，不把新增文件数换算为性能成果。

15个同路径改变文件中，主要执行变化是推理入口、训练入口及两个trainer文件；4个原accelerator或flaggems文件改兼容转发，2个applepen改共同宿主入口，run_train补启动时间，requirements与README改统一说明，转换脚本改路径参数，推理__init__只新增换行。其余32个同路径文件逐SHA不变。

原始仅有的6项为旧PLATFORM_RUNTIME说明两份、旧.gitignore、cmp_yc.sh、npy_to_grads.py及loss SVG绘图工具。当前受控清单不收录这些文件，不表示删除科学计算或NC输出。用户原始目录完整保留。

关键本地证据入口如下，路径是文档生成时的真实归档位置。

- 详细历史方法与负结果 `D:\CodeXworkspace\LogLocal\FengWu六平台推理优化与正式部署总览_20261016.md`
- 10月26日重部署及推理验收 `D:\CodeXworkspace\TempFile\fengwu_ai4s_redeploy_20261026_v1\summary.json`
- 10月28日完整成绩及估算 `D:\CodeXworkspace\TempFile\fengwu_ai4s_long_results_20261028_v1\results.json`
- 完整loss及checkpoint核验 `D:\CodeXworkspace\TempFile\fengwu_ai4s_long_results_20261028_v1\loss_validation.json` 和 `terminal_validation.json`
- 发行源分组 `D:\项目_国产气象AI大模型\GitFengwu\models\ai4s\fengwu\docs\source-inventory.json`
- 本次文件比较 `D:\CodeXworkspace\TempFile\fengwu_optimization_catalog_20261028_v1\source_comparison.json` 和 `shared_source_diff.patch`

固定H100预报参考文件SHA256为 `ef40446ff1b1f78b36c94db70cc40eeb6a44c85564e42c1becec7aeb3cb8917c`，原预报诊断脚本SHA256为 `59a50c7e497be6791362c3d748e5792e1c5f2fbcf48c42b394685b7278a47ec0`。固定400轮loss参考SHA256为 `9b19afb9d98212cf0231c356827228403b4ac99b50110b0681bc6017403bfdcb`，原loss诊断脚本SHA256为 `de80ff218bdd916463a417b23c3fa2bc7ed578407d015d6b11e1c5485a7882a9`。

合同JSON及研究helper中部分“尚未长训”“unvalidated”等文本保留了文件初建时的历史状态，不能仅凭这些旧注释推翻后续验收，也不能把它们改写为当时已验收。当前资格应结合精确source SHA、平台准入、后续部署及10月28日终态证据读取。

### 文件差异汇总

| 项目 | 数量 |
| --- | --- |
| 原始文件 不含pycache | 53 |
| 当前受控文件 | 378 |
| 同路径字节不变 | 32 |
| 同路径改变 | 15 |
| 当前新增 | 331 |
| 原始仅有 | 6 |

### 当前源码的分组范围

| 分组 | 文件数 |
| --- | --- |
| 文档 测试 工具与控制 | 40 |
| 模型 配置 兼容入口 | 57 |
| model_adapters/inference/ascend_infer_opt | 10 |
| model_adapters/inference/h100_infer_opt | 1 |
| model_adapters/inference/hcu_infer_opt | 6 |
| model_adapters/inference/metax_infer_opt | 9 |
| model_adapters/inference/mthreads_infer_opt | 18 |
| model_adapters/inference/thead_infer_opt | 7 |
| model_adapters/training/ascend_train_opt | 5 |
| model_adapters/training/hcu_train_opt | 2 |
| model_adapters/training/metax_train_opt | 4 |
| model_adapters/training/mthreads_train_opt | 6 |
| model_adapters/training/thead_train_opt | 8 |
| FG整合与覆盖 | 7 |
| flag_gems_overlay/ascend | 34 |
| flag_gems_overlay/hcu | 41 |
| flag_gems_overlay/metax | 27 |
| flag_gems_overlay/mthreads | 27 |
| flag_gems_overlay/thead | 30 |
| project_math/inference/hcu | 9 |
| project_math/training/hcu | 9 |
| 公共运行层 | 21 |

### 十五个同路径改变文件

| 文件 | 改变范围 |
| --- | --- |
| FengWu/networks/__init__.py | 仅空白换行，无性能意义 |
| FengWu/networks/applepen.sh | 转共同站点宿主启动器 |
| FengWu/networks/run_fengwu.py | 平台优化生命周期 准备 D2H 双口径汇总 |
| FengWu/networks/utils/accelerator.py | 兼容转发共用运行层 |
| FengWu/networks/utils/flaggems_runtime.py | 兼容转发共用FG层 |
| FengWu_train/README.md | 统一工程和数据说明导航 |
| FengWu_train/applepen.sh | 转共同站点宿主启动器 |
| FengWu_train/models/MTS2d_model.py | PreparedBatch旁路原逐批H2D及完整计算窗口 |
| FengWu_train/models/model.py | 周期刷新 末轮checkpoint 全批次计算累计 |
| FengWu_train/requirements.txt | 转发根依赖说明 |
| FengWu_train/run_train.sh | 补启动时间来源 |
| FengWu_train/scripts/convert_71chn_h5_to_fengwu_npy.py | 源和目标路径改显式参数 |
| FengWu_train/train.py | 发行校验 配置 overlay 生命周期 输出及计时 |
| FengWu_train/utils/accelerator.py | 兼容转发共用运行层 |
| FengWu_train/utils/flaggems_runtime.py | 兼容转发共用FG层 |

### 字节不变的科学核心

32项完整路径与SHA见Markdown全量附录；其中包括两份LGUnet、Attention及Blocks、位置编码、Dataset及均值标准差、checkpoint wrapper、训练基本YAML、sampler及logger。优化安装在模型之外，因此“源字节不变”和“执行策略有优化”可以同时成立。

### 优化条目的源码定位

| 条目 | 当前相对路径和行号 | 符号 |
| --- | --- | --- |
| C1 | fengwu_runtime/output_transfer.py:10 | PreparedD2H |
| C2 | FengWu/networks/run_fengwu.py:45 | prepare_inference |
| C3 | fengwu_runtime/checkpoint_output.py:7 | write_epoch_checkpoint |
| C4 | fengwu_runtime/resident_data.py:51 | ResidentData |
| I1 | FengWu/networks/utils/h100_infer_opt.py:23 | configure |
| I2 | FengWu/networks/utils/ascend_infer_opt/__init__.py:16 | configure |
| I3 | FengWu/networks/utils/metax_infer_opt/__init__.py:18 | configure |
| I4 | FengWu/networks/utils/mthreads_infer_opt/round2/__init__.py:2 | install |
| I5 | FengWu/networks/utils/mthreads_infer_opt/precision.py:58 | install |
| I6 | FengWu/networks/utils/thead_infer_opt/__init__.py:24 | configure |
| I7 | FengWu/networks/utils/hcu_infer_opt/gfx938.py:35 | configure |
| T2 | FengWu_train/utils/ascend_train_opt/__init__.py:108 | maybe_enable |
| T3 | FengWu_train/utils/metax_train_opt/__init__.py:81 | Session |
| T4 | FengWu_train/utils/mthreads_train_opt/__init__.py:57 | Session |
| T5 | FengWu_train/utils/thead_train_opt/__init__.py:58 | Session |
| T6 | fengwu_gems/training/hcu/__init__.py:4 | install |
| F1 | fengwu_gems/loader.py:47 | activate |
| F3 | fengwu_runtime/flaggems.py:38 | configure_flag_gems |
| E2 | scripts/site_launch.py:35 | runtime_environment |
| E4 | fengwu_gems/coverage.py:6 | calculate |

行号以本次受控源为准。完整Python符号及行号、378个当前文件SHA和53个原始文件SHA保存在配套source comparison JSON。Markdown附录内提供逐文件清单；Word保留机制说明与关键定位，避免把数百文件的机器清单挤入正文。



## 附录 全量受控文件和原始对应


状态仅表示与指定原始目录同相对路径的字节关系。新增模块中的函数可能来自已接受的历史研究或厂商移植，新增状态不代表所有代码均为本阶段原创。完整SHA及符号范围见同目录配套JSON。


### documentation_tests_tools_or_control

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| .gitattributes | 新增 | b48edc38d9e48a2355007e98d1adf795ec09a48a8de54ad2751a8844d684c30d |
| .gitignore | 新增 | 2873926a47e50bc7edfbc3448e6042d41e28b5e7080ad0163ed36da2745db2d1 |
| NOTICE.md | 新增 | c41ce0a7140b008d233a79c4cff4ec1444a494bd5ca4f29f7da328ccfec5dc8c |
| README.md | 新增 | ee115f6cbd8be18eb3d47a938d30034d7a5f14ac4277a40cbd790a5f917e042e |
| README_zh-CN.md | 新增 | 5661d50f6dd32804ca15b9fa317f3843b65e92222d354560f0b5b98d5a1f283c |
| docs/acceptance-baseline.json | 新增 | 5ccd801534399be14068c1669e54b152d8b81452bf153af50f978abbf833cd6d |
| docs/control-migrations-1.0.10.json | 新增 | 2258a8cb0d90a3ab2282b059ffa58153ca930cb933ae22ddf6b06fda2fcfb852 |
| docs/data-and-checkpoints.md | 新增 | b269619111419b72c8e81c97aabee2711e305979367f20765056968b4a35bf7a |
| docs/deploy-from-git.md | 新增 | 4515f12c150cc4595fda24e3c8e17c31b715b30ffa033eb96b7d8ca246b8b75a |
| docs/flaggems-supplement.md | 新增 | 15e6f0c4899235b8887952350102328bf6c364ec8a60df169e0da039665a5d0b |
| docs/hcu-gfx938-inference.md | 新增 | 0a6b605508cf3326e1b97c126ae2d59eb192dcdcf7d3f24c5fbc93548995536e |
| docs/platforms.md | 新增 | 70e17e58f93998e3f9a921b9b10fb632eee40cc4927fbcc5118a862208961070 |
| docs/release-1.0.10.md | 新增 | 573a8196626eeb5c2afc0addad0c8197ffdb69b5a32c667a19345ef41dde8792 |
| docs/resident-training-data.md | 新增 | 8b57c7c6973acc89bd68455346ce775e4cfe4d04aa5cb4f15ce8d2e70381aaae |
| docs/source-inventory.json | 新增 | 1eee526376cd8ed2c3d08f4ae51191333453b5146fd68f838e7386822d003216 |
| docs/timing-and-coverage.md | 新增 | 35759a670f7bed987733528573744b3fc75792331c6804d78874cc8077ba63f2 |
| docs/unified-design.md | 新增 | fd2ce54412d2baf6a2446b2a208eb4f0de5b2a1e15827d8e7b46bd29a020482d |
| docs/validation.md | 新增 | fc7f5d54d58488e16f234f86ea3f189eaa79351450f6127700c30b3e7362e5bd |
| fengwu_version.py | 新增 | b7de441825836f9b35dcb19158b60caf17ac4fc846deb948cbf5320060dd33be |
| guard_migrations.json | 新增 | 3ad9d447723bdff1688e3d95a832d040dd6e71b32e22b669b96608c8270a0b6e |
| integration_20261020.json | 新增 | bd81c92f3782fdacaefdd46a6d0eb7c77a74cf27f32563bfaf2a2b7ec6f22f4d |
| integration_contract_changes.json | 新增 | bdffb2baae8ad931a8f2fda3c8e4eb58840f804f70174281d852d4e7289c1bc1 |
| provenance.json | 新增 | d5e8712308ca95311bd9ed4a94b64bad750a148538c7e2d972141039c6e6aab0 |
| requirements.txt | 新增 | 9daa0b2c7e6f0cd2fe4772e5df339ea091b5fa493d5dc30a0d6c61e13d7a357f |
| scripts/build_release.py | 新增 | d041db5518508602b5f82760604ca17f087680bd5881f31b84270d5a2826890b |
| scripts/infer.sh | 新增 | e24d919b58139024c59a0c24ca8687dd8bfc9a6374a7658246ecd4ca52f6ac9e |
| scripts/launch_defaults.py | 新增 | 608f5b8682df165fd39bac6d526bcba5f40ea32e99b172035987e656c9fcb7e9 |
| scripts/runtime_env.sh | 新增 | f08fe2e9128fd9558ddd427732d633c48ce571729618dc40f27cc668f860ad13 |
| scripts/site_adapter.py | 新增 | ba93ca061ec5c1e16f47085e66b0bc12adde347d886cbf9378d33a80e959e682 |
| scripts/site_launch.py | 新增 | f9e8f226a75e9fe037a35de8750f97c182e912455699fa39654c5a5db09b70e7 |
| scripts/train.sh | 新增 | 1118bb6418c824d6df218d2c994cd9f4a373bc6d2606dff043539a01f0892a56 |
| scripts/verify_release.py | 新增 | 1866f5d447af5a44ef7ca71967fe63530ce14e57d28797d91dbbb8e7c9758b62 |
| tests/test_checkpoint_output.py | 新增 | 250e08101595ac144c456e6f5f41ad5d7d3d3736349cc152af8f0cf77518705e |
| tests/test_h100_inference.py | 新增 | 0ec9e6e77cf9cc4c4933f14fbd7f2ba73939d76f1578dcedc20793ccfb07f2f2 |
| tests/test_hcu_inference.py | 新增 | 11e821617fe001095657f964542d34ba365c775b345ce5eaebc4d6a8de7e42fb |
| tests/test_hcu_training.py | 新增 | 0b5c05769dfa44451f5b4e1746e45dd7c433882f005065d9f1feac467bc36b64 |
| tests/test_integration.py | 新增 | 9326e08e52a3e864206c3728e75a9f53c42e98c19018f1acfe312bfeebfdd703 |
| tests/test_launch_defaults.py | 新增 | b343a7e30bb3b825d7c29c706a0cc4c3671cb33303754b71ecc02232cede1f91 |
| tests/test_mthreads_precision.py | 新增 | 6994cea503d5e396b95d878151ecde927e2d75fc2cf0a6f7970c2363a5b184fa |
| tests/test_resident_data.py | 新增 | f19a888e15f18bbfddcf338baf9eb145de0d745d853924e55996adf7c48b4f46 |

### models_and_configs

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu/networks/LGUnet_all.py | 不变 | 2918a2ad02006f7117b336444ec01c0d54f04d476808f52848b102e0aecd67c7 |
| FengWu/networks/__init__.py | 改变 | 01ba4719c80b6fe911b091a7c05124b64eeece964e09c058ef8f9805daca546b |
| FengWu/networks/applepen.sh | 改变 | 4e47f60fcc48ca5b5f7af94db440305e75ae86174c7699728205afca152b2cb8 |
| FengWu/networks/run_fengwu.py | 改变 | 5e1020d57ef4c6c7445d66310dce1952543a4e517e65b4284eae4df8a496397d |
| FengWu/networks/utils/Attention.py | 不变 | b5df946b903ba92889ee105389645154d0c39afd97d5903d28210c0ff90cc643 |
| FengWu/networks/utils/Blocks.py | 不变 | d9c20c5595491b8d4c5a8a6a32b5757a72ba0e368754d7a6349cce2b402908b2 |
| FengWu/networks/utils/__init__.py | 不变 | 0f79809015ade566893ff307fddabbac91f49039f1c3652a677b34c1bf5dd446 |
| FengWu/networks/utils/accelerator.py | 改变 | de36c78baa4cdbdab832f2d0b75b1ea6efee65141a35840728cbacec3c6870f5 |
| FengWu/networks/utils/flaggems_runtime.py | 改变 | 0bbe8c447256bf74266765403019b7348e446bc0c19aaa148847ebee4c241779 |
| FengWu/networks/utils/positional_encodings.py | 不变 | 2b405b4509d8382119221efba5d5d3deeba5e300057a7092c2450010f2e1ac1c |
| FengWu/networks/utils/runtime_guard.py | 新增 | bf87dadfc9677d05f0bf5d02914f0152e2ae1ff88db91aca140036fd88812245 |
| FengWu/networks/utils/utils.py | 不变 | 17962231fae460493f6443bfb336f981d046f311cd71f8b0ccf6b9c8ebbb8446 |
| FengWu_train/README.md | 改变 | d29236d05253eb03931d5c712c789bf8de26499ae34655b3d8eeacbbeb8a4ba7 |
| FengWu_train/applepen.sh | 改变 | b21614d81a4f1914948529a18a81c59f7fa42be9f6f742dba7d9e10cf9c8db57 |
| FengWu_train/config/fengwu_single_sample.yaml | 不变 | d32746c8043faa943f7dfc3d801b645a02e008c2e22f3e85f4556311b68051dd |
| FengWu_train/config/infer_lgunet.yaml | 不变 | 1fcd720d1aeac20af72eaebde50655c0bd35a44d2ee5c7ef494586d9c94a5970 |
| FengWu_train/config/platforms/ascend.yaml | 新增 | 474cd5324e237f121f07ce7648c621468d5b6ae2be5763bce3820059decf39ea |
| FengWu_train/config/platforms/hcu.yaml | 新增 | 474cd5324e237f121f07ce7648c621468d5b6ae2be5763bce3820059decf39ea |
| FengWu_train/config/platforms/metax.yaml | 新增 | 474cd5324e237f121f07ce7648c621468d5b6ae2be5763bce3820059decf39ea |
| FengWu_train/config/platforms/mthreads.yaml | 新增 | cce5a67b3aa489336a9d3cd92785bbace9d14f2af695edca8c37c888f92ef88d |
| FengWu_train/config/platforms/thead.yaml | 新增 | 9f7f7ccfc09f81e0740d2a203e0928d7eafb2e274d93c1e63b1d3a9efb003fb1 |
| FengWu_train/continuous_inference.py | 不变 | f59d618b3921b91b07ee9734d4e73b17d521eeb830908183098ac0ac42356e07 |
| FengWu_train/datasets/__init__.py | 不变 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| FengWu_train/datasets/era5_finetune_f32.py | 不变 | 5d0205441368e69668b6782a0e1a2e1db5de2647e209bdae78c105ddf23d08d0 |
| FengWu_train/datasets/era5_npy_f32.py | 不变 | 74dcb61c9d2b859cae6dc290fd2b76c8c30e460f3eac8d2022d1f2f685f141a0 |
| FengWu_train/datasets/mean_std.json | 不变 | 55665a29ac07d5973d2af3365442e28826a309417ee82be4a7ec3360539cc859 |
| FengWu_train/datasets/mean_std_single.json | 不变 | 726859653c85513f3158dea19a3efa683e3d3696ca2e43e2bfdb756f330199fe |
| FengWu_train/models/MTS2d_finetune.py | 不变 | 4dcca18d639e53c478443f4d02d1a264d23d8afc7c6645620ff2c492369f6474 |
| FengWu_train/models/MTS2d_model.py | 改变 | 83b11642114336a7a5347a90289fb175becc10683234ef1977d315b74733d61d |
| FengWu_train/models/__init__.py | 不变 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| FengWu_train/models/infer_lgunet.py | 不变 | 9c07e7dcd96ef509356134c8b1b8253757eb64e03816b4f30ab957ebd1d6ca33 |
| FengWu_train/models/model.py | 改变 | f070ebfe7d20c1e3b91bd02a5ec5e74365e07d1e9a657dfe5a9801fb8877aca8 |
| FengWu_train/networks/LGUnet_all.py | 不变 | 5ed4ec0bbf0a3deb784e0127ad059b28b5f53ff40557f1eb2ce7be4fdf885f26 |
| FengWu_train/networks/__init__.py | 不变 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| FengWu_train/networks/infer_lgunet.py | 不变 | fa64a40e005686c703093755c14b533615aaf964bcfd659c075decd06917feef |
| FengWu_train/networks/utils/Attention.py | 不变 | 013206e54812ec2252059bba1f6e4754a0de1a16118b294109d872f47bde6d63 |
| FengWu_train/networks/utils/Blocks.py | 不变 | 44d9ae481f5d2a2eb92a92ee8667033000e8baa0d5e274045a25413cd4cd41aa |
| FengWu_train/networks/utils/checkpoint_wrapper.py | 不变 | fedde22c5fba7f461314920a7a880b5bd33767d240e61fe35a7daca3fbc6f309 |
| FengWu_train/networks/utils/positional_encodings.py | 不变 | 2b405b4509d8382119221efba5d5d3deeba5e300057a7092c2450010f2e1ac1c |
| FengWu_train/networks/utils/swinblock.py | 不变 | d196c75121af2f582fd527856b87e28d3668415ef71a475fedf35faf03d4733b |
| FengWu_train/networks/utils/utils.py | 不变 | 17962231fae460493f6443bfb336f981d046f311cd71f8b0ccf6b9c8ebbb8446 |
| FengWu_train/replay/replay_buff.py | 不变 | f1b636d8ba4a5a52d320f1d1eee8e08a8d506300d2f6938b1a2a69fcd51e496e |
| FengWu_train/requirements.txt | 改变 | 1b346d8f086ab63047fbd99a227d3ef1c4709cc4b54246148178b8cd86522c72 |
| FengWu_train/run_train.sh | 改变 | 1c864f3305e99c17e7eb954bc923a4aa5d30810a20860c4a664cda38ae194c9a |
| FengWu_train/scripts/convert_71chn_h5_to_fengwu_npy.py | 改变 | b118fbc047ef2dc29b79e477127bfbd7b7861701cfc8116105c907f26316ea58 |
| FengWu_train/train.py | 改变 | 6b160ca21fa1156ffef4ea50678b33ea1570d1d1b1860048ebbf29dfa49102c0 |
| FengWu_train/utils/__init__.py | 不变 | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 |
| FengWu_train/utils/accelerator.py | 改变 | de36c78baa4cdbdab832f2d0b75b1ea6efee65141a35840728cbacec3c6870f5 |
| FengWu_train/utils/builder.py | 不变 | 50f419d2ccfa8bec2ef49bb3e18d10f81048e8d344d787d07aa86c7e3f9c81b7 |
| FengWu_train/utils/compute_time.py | 新增 | ec27fd94a6d8540653a59b120f614266977339ef9d170622d828b5a505d52941 |
| FengWu_train/utils/container_source_sync.sh | 新增 | da960eb0acc106f5dc8b1c00b1d74be197656d62745b88f14458147d24bfe830 |
| FengWu_train/utils/distributedsample.py | 不变 | ec85260bd63d90a99abf3a35d02489fef3f364fd43f09eb65ede177e8f811b78 |
| FengWu_train/utils/flaggems_runtime.py | 改变 | 0bbe8c447256bf74266765403019b7348e446bc0c19aaa148847ebee4c241779 |
| FengWu_train/utils/logger.py | 不变 | fb18f77c40a8c79b3a1f935da52bcd81a55fe41b38a99bdd3d19f803d9f22d5a |
| FengWu_train/utils/loss_log_path.py | 新增 | 2018531cc3b39e2d4ce54265720b2284c14a1081c1002db81d3b78e683361aca |
| FengWu_train/utils/misc.py | 不变 | 2617d7bbe9da5e8144328c3c9847d97fb48fa049467503a6251672251cda9116 |
| FengWu_train/utils/runtime_guard.py | 新增 | bf87dadfc9677d05f0bf5d02914f0152e2ae1ff88db91aca140036fd88812245 |

### model_adapters inference ascend_infer_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu/networks/utils/ascend_infer_opt/__init__.py | 新增 | ebcb002471bdb4bdbfff6712d3d45e700ba5cdab54e77db55ecdd5cc220fd3c8 |
| FengWu/networks/utils/ascend_infer_opt/attention_fused.py | 新增 | 42ca70437777b02758f2bcf77e86842950135d09f726359faa2ddcb1fdcc2d15 |
| FengWu/networks/utils/ascend_infer_opt/bundle_manifest.json | 新增 | 11861c45f36d292d000510a7068a821289cc285b434e4db89440b3af097fc3f1 |
| FengWu/networks/utils/ascend_infer_opt/host_denorm.cpp | 新增 | 54ca182119469da490ef4957389c541e4e5640fbb175b0651060e14d6070ba59 |
| FengWu/networks/utils/ascend_infer_opt/host_denorm.so | 新增 | 1df467c7345a534a99f07368824f0b6033198e85cd80433d526d87c13716588e |
| FengWu/networks/utils/ascend_infer_opt/linear_expanded.py | 新增 | 8776f304a09cfdbc2ad551c54619d983b28c136bfafded88e4081700c0d21a33 |
| FengWu/networks/utils/ascend_infer_opt/linear_selected.py | 新增 | cdda459c5b1811d7e1231afbc810b141b72283d99334eaaaf32ac1983338192f |
| FengWu/networks/utils/ascend_infer_opt/policy.json | 新增 | d6d7a4f5c09e66858b5730692bee8ad57c0793b6ba13505db2c098a12969b10d |
| FengWu/networks/utils/ascend_infer_opt/rope_qk.py | 新增 | 97538cb557e87a506d24a128951c3bf0d8140e3773ac0ec7744c7f5634c536f0 |
| FengWu/networks/utils/ascend_infer_opt/rope_tiled.py | 新增 | 7ab530e12303a7bb49e35a214e6138b34705757b1b596dbd2aba024b17b6952a |

### model_adapters inference h100_infer_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu/networks/utils/h100_infer_opt.py | 新增 | a12ba86f7396a0c656d77bfe574ed59a1d8ffdcc0f001a6667625c9b9dfec4a3 |

### model_adapters inference hcu_infer_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu/networks/utils/hcu_infer_opt/__init__.py | 新增 | 51f94b47ddf1cd22a09a9bc1643f6a7998a8aebe927888c291eeab472a1a604c |
| FengWu/networks/utils/hcu_infer_opt/gfx938.py | 新增 | cf55be6c49218f781293ce3214070c119c4171c0a4ce3b010ab03e5e90f8d901 |
| FengWu/networks/utils/hcu_infer_opt/gfx938_contract.json | 新增 | 6796db8aee366f7e78406b915dfe09a40f553e8fb530cce0aa189c3ded5e1609 |
| FengWu/networks/utils/hcu_infer_opt/legacy.py | 新增 | 4d8b8e340a9f98bc3b23f40ba9cca57ec21187d8050177275648ba02a0247796 |
| FengWu/networks/utils/hcu_infer_opt/out_adapter.py | 新增 | 9b0c92986f6428e197f3c521edf5f8bc9ea561f28c458e8b07ae9493c140c28c |
| FengWu/networks/utils/hcu_infer_opt/tiles.json | 新增 | 0385acb26d6c0657dc57df94db2911f5b5dc064e2f6d4aaa10045ef6ff843b47 |

### model_adapters inference metax_infer_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu/networks/utils/metax_infer_opt/__init__.py | 新增 | a8d0bba6ed9e24a601284bb1fdc24ee4a8a529c9a122107d1f4c5c8b573d7551 |
| FengWu/networks/utils/metax_infer_opt/cat.py | 新增 | 852644bb499be73c3ad8a1b2d78b48ff592306e8d5c822ed611e852dbe95bc25 |
| FengWu/networks/utils/metax_infer_opt/denorm.py | 新增 | 313cb77c1d72a23e24127a1d337263d6b21e73563b1a61eb265e67307b8ccf5f |
| FengWu/networks/utils/metax_infer_opt/global_softmax.py | 新增 | cb2ba74c28ad525ee8a3788ed5131aa897b70d5aeb815f0f8488a3d78e3e17e9 |
| FengWu/networks/utils/metax_infer_opt/mask_cache.py | 新增 | 079b49cb886c119ec98f2dec44eddcabaeb58fc115642abe7057984c6e146c05 |
| FengWu/networks/utils/metax_infer_opt/native_matrix.cpp | 新增 | 4c14c752d0609689d6976f408d035018c66bde8c7d5c8d88aa8447c0912d1390 |
| FengWu/networks/utils/metax_infer_opt/native_matrix.py | 新增 | ebde7c608961dffcdef1275b7fd4aeb19e767d45827f4ba3d356290912e0ad01 |
| FengWu/networks/utils/metax_infer_opt/policy.json | 新增 | f4c010cff6454badc1a26dbde05a3459bb806f63aa8cc1cdec0bb96d1671c049 |
| FengWu/networks/utils/metax_infer_opt/rope.py | 新增 | 97edd4ab008b4cdbf1e06e2b0ac4a27ee7fe52cd2275333e080ec4ec9f8cb6de |

### model_adapters inference mthreads_infer_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu/networks/utils/mthreads_infer_opt/__init__.py | 新增 | b0f37acdd3d9251dc9c1eb296fb00707e8b1fba76aa8a01fe78d9aa2223532f3 |
| FengWu/networks/utils/mthreads_infer_opt/contract.json | 新增 | 8abd6989a84fd1040b8f08be6748784694eca7644e06ccf263895ba4ed61c443 |
| FengWu/networks/utils/mthreads_infer_opt/denorm_candidate.py | 新增 | 313cb77c1d72a23e24127a1d337263d6b21e73563b1a61eb265e67307b8ccf5f |
| FengWu/networks/utils/mthreads_infer_opt/mask_cache.py | 新增 | 079b49cb886c119ec98f2dec44eddcabaeb58fc115642abe7057984c6e146c05 |
| FengWu/networks/utils/mthreads_infer_opt/masked_softmax.py | 新增 | d4d500239df4261e19936961b41cd071d05307c5db0d611e3c6432df9da84101 |
| FengWu/networks/utils/mthreads_infer_opt/precision.py | 新增 | dae8b0772a57cd9063c437e1695af40c27ed8978e2f4724f686ade52401732b2 |
| FengWu/networks/utils/mthreads_infer_opt/rope_pair.py | 新增 | c15c70aaf3a0d3df675fec6da5f4d43699834f2bf8023434a48f980fde240bb8 |
| FengWu/networks/utils/mthreads_infer_opt/round2/__init__.py | 新增 | 3a45c56be5a5428f00dcd992dbd9f18f0362bd8dd6d2f86f9c6e4848fa90dc04 |
| FengWu/networks/utils/mthreads_infer_opt/round2/conv_layout.py | 新增 | b455942c7281bb9b022c161c65c757f8e4d7f8d93403bd95ec75b47e6c295de0 |
| FengWu/networks/utils/mthreads_infer_opt/round2/decoder_cat.py | 新增 | 42f3dddf617ed23c2be3209ee1070f37ba4f99a66432492651c58132a010f43b |
| FengWu/networks/utils/mthreads_infer_opt/round2/head_layout.py | 新增 | 58d3185182883a23e74f00c08e3256bd0ebc234fb7852792346b094365afc67a |
| FengWu/networks/utils/mthreads_infer_opt/round2/layout_opt.py | 新增 | bd0f834040b77f823b21afd085c5ed1141b5a72d1c74e832b94880174d55fd7d |
| FengWu/networks/utils/mthreads_infer_opt/round2/norm_chain.py | 新增 | 8b531cf2e76332e1e4e98b6e3870423840a547cb711388b70767ae573785f1ac |
| FengWu/networks/utils/mthreads_infer_opt/round2/rope_scale.py | 新增 | ebfe29e295a35999b2bb94ce3a7c407a121ac66b46413f6037feed1a8f813604 |
| FengWu/networks/utils/mthreads_infer_opt/round2/selected_norm.py | 新增 | 7184abce4db7c2167d9bdccf04c9e788551adbf4c8862e09016c11ee5bae741f |
| FengWu/networks/utils/mthreads_infer_opt/round2/surface_layout.py | 新增 | 0b1a25eee755fdf380605645ccd129ce3a6af46848b7d02480b6003b60f8acce |
| FengWu/networks/utils/mthreads_infer_opt/round2/unused_mean.py | 新增 | ccfb31acc5d982a9f27d229d671e37be1cfb7262e214498b84e0ffef81773b02 |
| FengWu/networks/utils/mthreads_infer_opt/window_fused.py | 新增 | 61f24db8d7e4dbf6b6a8570239ad1e07365d4e8542747f752206cc8bba48b7a2 |

### model_adapters inference thead_infer_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu/networks/utils/thead_infer_opt/__init__.py | 新增 | 20160f0737813232bf2a5748e0878d49c73026d484112c86c5ebb7ec2f0aec66 |
| FengWu/networks/utils/thead_infer_opt/contract.json | 新增 | f2d55ab81d0da73ac19439b97d77aa5fe85bcf63624a1efcb683704d97b3c8e3 |
| FengWu/networks/utils/thead_infer_opt/denorm_candidate.py | 新增 | 313cb77c1d72a23e24127a1d337263d6b21e73563b1a61eb265e67307b8ccf5f |
| FengWu/networks/utils/thead_infer_opt/mask_cache.py | 新增 | 079b49cb886c119ec98f2dec44eddcabaeb58fc115642abe7057984c6e146c05 |
| FengWu/networks/utils/thead_infer_opt/masked_softmax.py | 新增 | d4d500239df4261e19936961b41cd071d05307c5db0d611e3c6432df9da84101 |
| FengWu/networks/utils/thead_infer_opt/rope_pair.py | 新增 | ae43158376869118d0310201a591466043fdd278a2be57b2c7dd2be4de9bf828 |
| FengWu/networks/utils/thead_infer_opt/window_fused.py | 新增 | 565e477c8025bc46fcc99517dfe2bb2ba9939057275b10352b5e7fe939a72b68 |

### model_adapters training ascend_train_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu_train/utils/ascend_train_opt/__init__.py | 新增 | 6424891de81d04871111c467cc94179cb8f813493b65fff9cb7f7679d6e2fa9f |
| FengWu_train/utils/ascend_train_opt/ascend_rope_complete.py | 新增 | f0c1b89771657d1b4bb1b0824dc2dacb5a2f04fe562ebe98b1ea28d56f6d670e |
| FengWu_train/utils/ascend_train_opt/ascend_static.py | 新增 | 597750c161ce6284b3017c1d334a5a203bf7b1ff4cf78f8333d24f6e22611d66 |
| FengWu_train/utils/ascend_train_opt/ascend_static_rope_complete.py | 新增 | 157042caea41e19595645d49e95f79b6049e66f5c48dc3fe9718fa9957d0dbeb |
| FengWu_train/utils/ascend_train_opt/contract.json | 新增 | 5a9008c0a9bebab9007cd962764ce51dafd71e9a2fb4e2a5c66d80d500766fdf |

### model_adapters training hcu_train_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu_train/utils/hcu_train_opt/__init__.py | 新增 | 3d39d76b0249f712a6bfe5b371fdfd4228f2c657331e37b629748f4305da121c |
| FengWu_train/utils/hcu_train_opt/contract.json | 新增 | 4ad394f21e30c485c34192ca2a9e83e954d3f02797ab78614d529e65d9b7b48f |

### model_adapters training metax_train_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu_train/utils/metax_train_opt/__init__.py | 新增 | 2b3ae8758ad446b55a3a93bfb23549dbaa876f2f015b16e32983ed8d08f5dbf1 |
| FengWu_train/utils/metax_train_opt/contract.json | 新增 | cc110db81bdea9ffb319594686b6fa23de7d7d03bf8a00a870c0f0b1d79e5554 |
| FengWu_train/utils/metax_train_opt/flat_loss.py | 新增 | e93f9c21fe85c2c99ba7461c8d7ba61ce0dbb539cd46bd59c2fcb37ba22d211b |
| FengWu_train/utils/metax_train_opt/rope.py | 新增 | 6810c683c53d4f37a6d1129499ace009773f64af2e7442cad4bc22a2353031ab |

### model_adapters training mthreads_train_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu_train/utils/mthreads_train_opt/__init__.py | 新增 | eebdd7cb2eeac8ba9c73a744b5aa8de7c0788427793af9e914a1969b584b56e1 |
| FengWu_train/utils/mthreads_train_opt/contract.json | 新增 | 358a95f9c2621065ceeb4ce60f23c555bbdcd770c245c0dec2e7383de1fb022f |
| FengWu_train/utils/mthreads_train_opt/train_pyramid_layout.py | 新增 | 0ba261d138676f5469a9bb0e425713f33ee16a69998c0b7297eb933b1206d156 |
| FengWu_train/utils/mthreads_train_opt/train_rope.py | 新增 | 887d646cc57a85ab4fe30b55b2e919cfa671ac689f9ec2c4e0cec0a00f2eb3f1 |
| FengWu_train/utils/mthreads_train_opt/train_static_masks.py | 新增 | ad7a2b79e3c87098447c4e6e176750fe74bce8902708b8e4e6c00919cb3b6396 |
| FengWu_train/utils/mthreads_train_opt/train_window.py | 新增 | d139bd6982ae343db1fb18008c8b8fc391ff555e0de6d981a414598a217ba2e5 |

### model_adapters training thead_train_opt

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| FengWu_train/utils/thead_train_opt/__init__.py | 新增 | 7b99867cfd737ccd9c9bb21cc2385755363d8a45bedf8855fdeeba6bece877eb |
| FengWu_train/utils/thead_train_opt/cold_start.py | 新增 | 5a99527c669e00de2540c74410ff0b07e8e6a6aa9ab6a5702166ddf15e169074 |
| FengWu_train/utils/thead_train_opt/contract.json | 新增 | 94cec4b0d912cb0462360ac58fc014c550ce5486e781281aa8eb541d6842f569 |
| FengWu_train/utils/thead_train_opt/state.py | 新增 | 215bcc70cb50cb08538a27401bd4194c6eee2e585373b11e6eeca9abbac549f2 |
| FengWu_train/utils/thead_train_opt/train_pyramid_layout.py | 新增 | 0783aa277258f75527c440ae183ff14f98acde71eab8343ab81b116d92e80780 |
| FengWu_train/utils/thead_train_opt/train_rope_rn.py | 新增 | 440f4bbab86ce1a841614979b7d9db6521bf784b118ef1a2eb827dac860d17b5 |
| FengWu_train/utils/thead_train_opt/train_static_rope.py | 新增 | bbf2a72abfb574c43411e9e4fcc5421cdfdd5ccab40c24742476a4154f9ccf72 |
| FengWu_train/utils/thead_train_opt/train_window.py | 新增 | 42edfc75eb7dc75dbb95455ce1e832140c3735892735f03adab725936ccec5f0 |

### flag_gems_common

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| fengwu_gems/LICENSE.FlagGems | 新增 | eb3d7b5485466acbd81f2b496f595ab637d2792e268206b27d99e793bdb67549 |
| fengwu_gems/__init__.py | 新增 | 23c8ba60e637a647b2f174da5e01cc77e54896031313d4ad0c03146492d4a35d |
| fengwu_gems/catalog.json | 新增 | e39e6f623cc639960108bab149f31760e687c4338eda318f8a628f4f7b21b021 |
| fengwu_gems/coverage.py | 新增 | ab75a620b84072cf8818ba5b14c4516ffe10bfc72a01297ad2f5b58025f59942 |
| fengwu_gems/inference/__init__.py | 新增 | a81f6f33b3f3d29626f4320e923b9a66f0fa5c32a643456230629b9f87f11bfc |
| fengwu_gems/loader.py | 新增 | b2c146dfe1362a0fbe1b561637c76db099eaf5782310a37553e8dac71aea3134 |
| fengwu_gems/training/__init__.py | 新增 | ea95f0d12c3d65c2af18d8b0966535f98530a64c570e3f89475753644cd9d769 |

### flag_gems_overlay ascend

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| fengwu_gems/backends/ascend/fengwu_dispatch.py | 新增 | 06e8e9e6a3a465a3d95dcd3bcd45670f205860233fcbf699e0cfb329662c5255 |
| fengwu_gems/backends/ascend/fengwu_missing_ops/__init__.py | 新增 | f186891907ae398495f0b3ec9628756e6c3cbb1311e319c9105c50328e901010 |
| fengwu_gems/backends/ascend/fengwu_missing_ops/foreach_candidate.py | 新增 | 6e0d547c500659b782adebcdf3c8efb5829e35c22c379f82b9ce0716edcfe139 |
| fengwu_gems/backends/ascend/fengwu_missing_ops/foreach_ops.py | 新增 | 2ede8c50ae5595adee555da0cb676cd1a7efaff5fe377d8b66cd292a2a65ec57 |
| fengwu_gems/backends/ascend/fengwu_missing_ops/official_addcdiv.py | 新增 | 05193b183a137856c9998767f3b1b2d31928c8bbd7164001adf4adf0ed8dea26 |
| fengwu_gems/backends/ascend/fengwu_missing_ops/official_softplus.py | 新增 | c6afa48e5cacc0a432e90025e9b1b315ec33a2d69c57232ef29e1f8c60502a6b |
| fengwu_gems/backends/ascend/fengwu_missing_ops/policy.json | 新增 | fb0f86905333382f22e2d8ac1df7e6c063fd688772bcf9aa3b10b795e01be47c |
| fengwu_gems/backends/ascend/fengwu_operators.py | 新增 | fdd51850242ec1b8517cd44e19ac34d20d3c503b84d1ce2b381d8c2c1e906121 |
| fengwu_gems/backends/ascend/ops/add.py | 新增 | 8b9d5009843d53539236fb98fb298d0026142ddf678b40eba8fa05d0e1b2cf3a |
| fengwu_gems/backends/ascend/ops/fengwu_mul/__init__.py | 新增 | 55e4d6ab3cfa7a3eae1b63a7fe27bbcf7acc9fe283303e1ab6b64618f3e7df46 |
| fengwu_gems/backends/ascend/ops/fengwu_mul/stage2_block4_variants.py | 新增 | ab9b0612e3bbd8a1b83c76224418e862c25d6eb090ac7f0abf8ccf7367c3f9ce |
| fengwu_gems/backends/ascend/ops/fengwu_mul/stage2_row_variants.py | 新增 | 5be6efd0c2fe38e7198d2768ed12b6c90571d5a1b3c488e6c74e7d2ff3d0923f |
| fengwu_gems/backends/ascend/ops/fengwu_mul/stage2_vector_variants.py | 新增 | e7662813b7eee6dbecef7d22e3349c1cbc08b244cfe7f8d15b737f2d9d917457 |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top10_stride_aware.py | 新增 | 5804f1fda60e407ed4159c8c4857e9f6e3c8c7221d99f8b24dfa04cd01e2ef44 |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top11_stride_aware.py | 新增 | 6903452e6cebb7d7df4746e700fba68adfa9141a842a825a78f5b6335f5809b7 |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top1_stride_aware.py | 新增 | eb6da3fcfe015da5e6bd6d571eaf744e4cda9d8e2c73cd7a00074a9ba41b90e5 |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top2_stride_aware.py | 新增 | 2a6d96510e6df66a9f0342693e6f340afaf79e385115fde33be4923973be27b5 |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top3_stride_aware.py | 新增 | 072427222530af25fa576f5e0cd96f92df8a1743d8edb8275fb591c973cf8b6a |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top4_stride_aware.py | 新增 | adb3b1d418efdf3c10fc841a337cc7a55f237b3c9d44cb68fdb5ab99605064b5 |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top5_stride_aware.py | 新增 | a5705e0e7a2f6bb35a4935704bac6c58457e9332edcba8f30b022b503b432b0b |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top6_stride_aware.py | 新增 | a39430f6cc57e46af4f658721e1c195fc6a6d92e213e9942186250bf21915db7 |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top7_stride_aware.py | 新增 | 8a5a76c5691af8a3d8ceaf544c705f6082d3da4cdba96a771c3890bb22de18da |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top8_stride_aware.py | 新增 | 03a96012111214bf0dbbe538f94a8b1888122e580620698d32c78eafec457b4a |
| fengwu_gems/backends/ascend/ops/fengwu_mul/top9_stride_aware.py | 新增 | 23ebfa565f24d9138501dfbe67b7f6c7bb0f5ee2a529b31592f6ff6d36a3a61c |
| fengwu_gems/backends/ascend/ops/gelu.py | 新增 | 84c4871c196fe24ac211971801d1bd7a1235652008d21f8d09182d0731bf3294 |
| fengwu_gems/backends/ascend/ops/layernorm.py | 新增 | 604959bf0d108fdb5b7f6b789ba5e01ed732add57c10998cc1639fd9c649f289 |
| fengwu_gems/backends/ascend/ops/mul.py | 新增 | e793ff95c6638344050dd37d69b2258820178e4bfc100aaf6d62441f2b50af3c |
| fengwu_gems/backends/ascend/ops/neg.py | 新增 | 0f8ab6404c6a5ae3ac5d13fb5bcba8e0eec7cb0582ab7d941378d942f52529c6 |
| fengwu_gems/backends/ascend/ops/sub.py | 新增 | 687ff9e33685cf57a8b2fc2c4bbb87a74e1ff65f7f3dc7e66dc5592cca1aa295 |
| fengwu_gems/backends/ascend/runtime/backend/_ascend/ops/addmm.py | 新增 | d327f483c8c76932beff9d55d218e4c03654b488e197f27b9e2b9d9da2d4d4c8 |
| fengwu_gems/backends/ascend/runtime/backend/_ascend/ops/mean.py | 新增 | 1ae24712fc7b32fff7b58eccbfcac5b8cbad418ec8ef71e33920d2fc28fc7043 |
| fengwu_gems/backends/ascend/runtime/backend/_ascend/ops/mm.py | 新增 | 6d7f3dcafd9ee24c70f61e778bf5fb018e9269415842417ae002a2e03f951c0f |
| fengwu_gems/backends/ascend/runtime/backend/_ascend/ops/softmax.py | 新增 | fa3ef47c3e0145f12a958e84681ca64b62e730be9297d1e7b8410f3c534c61f4 |
| fengwu_gems/backends/ascend/runtime/backend/_ascend/ops/stack.py | 新增 | b2a8308d8f83935bb3f93775dda45c91c68459fcbe85920e6b03d408820024ec |

### flag_gems_overlay hcu

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| fengwu_gems/backends/hcu/fengwu_dispatch.py | 新增 | e761b8a11e8e4fba8060a094379b59ab79e22c43932a3af60dc8ed3ff25969e6 |
| fengwu_gems/backends/hcu/fengwu_hcu_tf32.py | 新增 | 6175066cae05344099ee05d94989b99279b1e1ff4d1bb5997c39d21aa4089054 |
| fengwu_gems/backends/hcu/fengwu_hcu_tf32_policy.json | 新增 | e14f5259feb89686dc02ca2f37765cf2cbbdbb9946f7566f1f61f168ff5c4d3c |
| fengwu_gems/backends/hcu/fengwu_kernelgen_deep.py | 新增 | 955a9df61edb88e21643479a98f4666753d79c298695d4c4d46eba2ebc4db9ef |
| fengwu_gems/backends/hcu/fengwu_kernelgen_deep_policy.json | 新增 | 7172f4212c1764161dc728d8389a9b5357175514b6eb965527f2a4a3c8d08d7d |
| fengwu_gems/backends/hcu/fengwu_kernelgen_extra.py | 新增 | 03f74fe204e639f135764d69533ce44e1f5d03b19227e045d087b9e0ea4f36f0 |
| fengwu_gems/backends/hcu/fengwu_kernelgen_extra_policy.json | 新增 | e82f2a8a306385aa6fb10cfbf17fe01b4cc2b982ebf1c4e1c531d9b420858a7f |
| fengwu_gems/backends/hcu/fengwu_kernelgen_policy.json | 新增 | e5ec6660f304260105a832b55091b70376660ccfb0bfdbe76433222df63636c0 |
| fengwu_gems/backends/hcu/fengwu_missing_ops/__init__.py | 新增 | cdd96812621d940d5fa08686ace2a44e75434280a5f725c0895d5cf428bc5bcf |
| fengwu_gems/backends/hcu/fengwu_missing_ops/conv_candidate.py | 新增 | 7090e166bf1b5b901344c7525caffeac7f3b298a9dccc5d6d14c586a2ee510e3 |
| fengwu_gems/backends/hcu/fengwu_missing_ops/conv_ops.py | 新增 | b5bace9ac1c039372168b3e45b6206b725782b67223327e1d08099560a284d6c |
| fengwu_gems/backends/hcu/fengwu_missing_ops/foreach_candidate.py | 新增 | 92beb9b4e483c01ed9f7902eb46df5d391f153c73d98be3abf8093fd485097ac |
| fengwu_gems/backends/hcu/fengwu_missing_ops/foreach_ops.py | 新增 | 2ede8c50ae5595adee555da0cb676cd1a7efaff5fe377d8b66cd292a2a65ec57 |
| fengwu_gems/backends/hcu/fengwu_missing_ops/official_addcdiv.py | 新增 | 05193b183a137856c9998767f3b1b2d31928c8bbd7164001adf4adf0ed8dea26 |
| fengwu_gems/backends/hcu/fengwu_missing_ops/official_softplus.py | 新增 | c6afa48e5cacc0a432e90025e9b1b315ec33a2d69c57232ef29e1f8c60502a6b |
| fengwu_gems/backends/hcu/fengwu_missing_ops/pointwise_candidate.py | 新增 | 0575711cf8b4572e038b50aa742289cc0db084ce81a2e20fbf46b163d7861faa |
| fengwu_gems/backends/hcu/fengwu_missing_ops/policy.json | 新增 | e6e07e16986a221244600b2880e4d268e4c0fb5c13eddcedbe6a140ba856c902 |
| fengwu_gems/backends/hcu/fengwu_operators.py | 新增 | f47d0d7dc08bea1333afafed20e37d9da0a3be113d5cda517d5bbd3061c95e33 |
| fengwu_gems/backends/hcu/fengwu_port_policy.json | 新增 | 7fc9785c4c34736ad1632bb9f3de6425bc2ad465ce39f842e8e1ee017590fcc3 |
| fengwu_gems/backends/hcu/ops/add.py | 新增 | 665ed9805be649fa49238a296f8ef253313d324a90728848ffc555083634a7f4 |
| fengwu_gems/backends/hcu/ops/addmm.py | 新增 | efd61e3f0ea9851e292c07e2ef137e0dce19d97b0edc1c347b1b62dadcdad750 |
| fengwu_gems/backends/hcu/ops/bmm.py | 新增 | 458ff9001fd2626364daf379f6dc354f6633fc3c4d5b74f210844872b10d5c40 |
| fengwu_gems/backends/hcu/ops/cat.py | 新增 | a7cb48475c3474111d6f77ef44db5a95bc76ee9ffa4f97efc59cad8a866bc121 |
| fengwu_gems/backends/hcu/ops/copy.py | 新增 | 06b2e986a1a7d906e720df9659d7956f5e3cf1026800cda17b56dfb77c015f77 |
| fengwu_gems/backends/hcu/ops/gelu.py | 新增 | 0f861df41708624e1978ffa360adabb9494859f001b8f69757ec2649d583a175 |
| fengwu_gems/backends/hcu/ops/layernorm.py | 新增 | be36f56e8a0d68fe630aeb51d6256dbb73a8c4e8d55eea1144fbb525d0fced21 |
| fengwu_gems/backends/hcu/ops/mean.py | 新增 | 335cc3ed4689a4933f0be296fb5259047c3514aea12617bdb616f836c862f8df |
| fengwu_gems/backends/hcu/ops/mm.py | 新增 | 51d2d111c17909ea7cbafbdd37cb46caa16ab916b160e07fd83ee526baee80b9 |
| fengwu_gems/backends/hcu/ops/mul.py | 新增 | 09e63dc7ce356d0dad683bfaf356e1aed0b0999a642955303c15f6800c0d78a2 |
| fengwu_gems/backends/hcu/ops/neg.py | 新增 | 7ea51e9888aae6287eb500a2bdb1b39321adc8b939c059041a8ae108db9d2bc8 |
| fengwu_gems/backends/hcu/ops/softmax.py | 新增 | 4a125d483f69dbe631aa3dfae5860ca1da7f74dba4471418690377e26c619405 |
| fengwu_gems/backends/hcu/ops/sub.py | 新增 | fa7526b41d37c3d2adc72b9a0dafc18cfc8409effabf22668ebe286554e6ec7d |
| fengwu_gems/backends/hcu/ops/to.py | 新增 | cda6ea85d1591e85726af666e71c82f8578fe8acb53e64af0870a23af5578607 |
| fengwu_gems/backends/hcu/runtime/backend/_ascend/ops/addmm.py | 新增 | 35174abfc9bd94a8267a1c3f0de26293d87a580368c0df4b5c1b3626ac615040 |
| fengwu_gems/backends/hcu/runtime/backend/_ascend/ops/mean.py | 新增 | 6f2b670afba778edd8b0320ff3a1525cf5535aacfb94f359687782c3b41fd7d7 |
| fengwu_gems/backends/hcu/runtime/backend/_ascend/ops/mm.py | 新增 | c3d365bdc6b418cfbfc3863e1969faa285d0260887b4f2a9a146e5f946c8d32b |
| fengwu_gems/backends/hcu/runtime/backend/_ascend/ops/softmax.py | 新增 | 084dd6c35d04113caba5872d63a7ac23db33d6d6ea40e226e0dd59d9f485fda1 |
| fengwu_gems/backends/hcu/runtime/backend/_ascend/ops/stack.py | 新增 | 6e355e4cf31859cc13c1cd04a3987ddcd7606e926a65a78e27bafbc7cdd2b26b |
| fengwu_gems/backends/hcu/runtime/backend/_mthreads/ops/addmm.py | 新增 | c38866e0227ed219c6f4e7dd048efd50aaf7fa2d4399c69a9e7d5c735f7e9083 |
| fengwu_gems/backends/hcu/runtime/backend/_mthreads/ops/bmm.py | 新增 | 76363bf57d21694205ca402a3c04bed6100fd931dbe402eb60b04db91c81bd84 |
| fengwu_gems/backends/hcu/runtime/backend/_mthreads/ops/gelu.py | 新增 | 2b694a5048899cb7561fee01c728d9cac742098021a0c95a3421b469636fc069 |

### flag_gems_overlay metax

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| fengwu_gems/backends/metax/fengwu_dispatch.py | 新增 | 11fe09386fb3605cc236290e7e7f7510ab5b2156c77ee98593d56799bd017511 |
| fengwu_gems/backends/metax/fengwu_kernelgen_deep.py | 新增 | 4f3a9f406101a7f941adb05ba594c53d821c77aab0c3c51823bc0113fdffcc0d |
| fengwu_gems/backends/metax/fengwu_kernelgen_deep_policy.json | 新增 | 0482f9798951d7fbd068c1fabb4c24d77177ce7a64966c7ed0525729f66b83d3 |
| fengwu_gems/backends/metax/fengwu_kernelgen_extra.py | 新增 | e6051eba1108474c02798d04f042f1ecd0085c460d1adb5e020afce4cabb7917 |
| fengwu_gems/backends/metax/fengwu_kernelgen_extra_policy.json | 新增 | ab7097ed7b93e58d178a6c2d39bf7b3c1b932721afb580f7e5c643ee1e9f3ebc |
| fengwu_gems/backends/metax/fengwu_kernelgen_policy.json | 新增 | f6ac5d1c4516c2e0bc30c4ac39322060b5c568691278f2198fc49b4c535d5705 |
| fengwu_gems/backends/metax/fengwu_missing_ops/__init__.py | 新增 | 008ba7e29b3d3c01bd31903b73828b3dafa2018e66014dd3dbb6310d0e9d61e1 |
| fengwu_gems/backends/metax/fengwu_missing_ops/conv_candidate.py | 新增 | 7090e166bf1b5b901344c7525caffeac7f3b298a9dccc5d6d14c586a2ee510e3 |
| fengwu_gems/backends/metax/fengwu_missing_ops/conv_ops.py | 新增 | b5bace9ac1c039372168b3e45b6206b725782b67223327e1d08099560a284d6c |
| fengwu_gems/backends/metax/fengwu_missing_ops/foreach_candidate.py | 新增 | d9a31505eb2003bf66e953f532cc1eb3910abbcfa99322ee9aa7e74f085ffb8e |
| fengwu_gems/backends/metax/fengwu_missing_ops/foreach_ops.py | 新增 | 2ede8c50ae5595adee555da0cb676cd1a7efaff5fe377d8b66cd292a2a65ec57 |
| fengwu_gems/backends/metax/fengwu_missing_ops/official_addcdiv.py | 新增 | 05193b183a137856c9998767f3b1b2d31928c8bbd7164001adf4adf0ed8dea26 |
| fengwu_gems/backends/metax/fengwu_missing_ops/official_softplus.py | 新增 | c6afa48e5cacc0a432e90025e9b1b315ec33a2d69c57232ef29e1f8c60502a6b |
| fengwu_gems/backends/metax/fengwu_missing_ops/policy.json | 新增 | fb0f86905333382f22e2d8ac1df7e6c063fd688772bcf9aa3b10b795e01be47c |
| fengwu_gems/backends/metax/fengwu_operators.py | 新增 | 07acdd356b6c1c4b65e91100131040a2a42d26cd51453867344e7936f67316e6 |
| fengwu_gems/backends/metax/fengwu_port_policy.json | 新增 | 1c589fadb8164f11238601824e4d07858cf8d05a9630053af286164e1bcc3109 |
| fengwu_gems/backends/metax/ops/add.py | 新增 | 35a13d0242e812eb2ce6a9ea567310f5bf449b249148b283311689626d8fae25 |
| fengwu_gems/backends/metax/ops/addmm.py | 新增 | 155737347fcc9aeb46ab9b9184b561f0f9c7c4f16a9278fccf901910ffdc3dbd |
| fengwu_gems/backends/metax/ops/cat.py | 新增 | b851718d01e2dc5bf5f4232fdcdedbbae0ffeb298b6c317b1ee2bed97adecf60 |
| fengwu_gems/backends/metax/ops/gelu.py | 新增 | fbeb28e69dd20892997101ec1524d3ac7a8bd2d04c0f4968534090c9474cd8ae |
| fengwu_gems/backends/metax/ops/layernorm.py | 新增 | 50a069f28e08cece9b7b8f6ac8c85dea7732c6d95802e653aa83508a702c294f |
| fengwu_gems/backends/metax/ops/mean.py | 新增 | ffe8082d041cf5a24fe5133f3b703847ef536dcfe0c2f3e6a8d52b415e400f9a |
| fengwu_gems/backends/metax/ops/mul.py | 新增 | 09e63dc7ce356d0dad683bfaf356e1aed0b0999a642955303c15f6800c0d78a2 |
| fengwu_gems/backends/metax/ops/neg.py | 新增 | 7ea51e9888aae6287eb500a2bdb1b39321adc8b939c059041a8ae108db9d2bc8 |
| fengwu_gems/backends/metax/ops/softmax.py | 新增 | cd8e2808ae544db2e6dcea365dc41d9b1f6c868a30380e6c8e701e32a6235b8a |
| fengwu_gems/backends/metax/ops/sub.py | 新增 | fa7526b41d37c3d2adc72b9a0dafc18cfc8409effabf22668ebe286554e6ec7d |
| fengwu_gems/backends/metax/ops/to.py | 新增 | b4b70198d789bea61b436dd163f61efc77266102b32556c3ca850252ec801945 |

### flag_gems_overlay mthreads

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| fengwu_gems/backends/mthreads/fengwu_dispatch.py | 新增 | d023c7507bec785fee107bd428e359e248b159434c2e7616401b8ecd808097b8 |
| fengwu_gems/backends/mthreads/fengwu_inference_precision.py | 新增 | aecc5d0a7f34abeacbf2279c281f7ef3872c31d822be81f29cfda65a95b602e0 |
| fengwu_gems/backends/mthreads/fengwu_kernelgen_deep.py | 新增 | c36a700e29a11f88fb6368b68f9c102bfeb0e817ae7d9486f58b18cc87e72a06 |
| fengwu_gems/backends/mthreads/fengwu_kernelgen_deep_policy.json | 新增 | ab8042b2efc58668b1d14dc654cad6423bc184d4df555602a056d7a6b4263093 |
| fengwu_gems/backends/mthreads/fengwu_kernelgen_extra.py | 新增 | bc37e1c5f42d501aa2d7810bcff2c47a4b066362c50e9af8f35578bb17cbbe7f |
| fengwu_gems/backends/mthreads/fengwu_kernelgen_extra_policy.json | 新增 | 5d9ee6c1b7754c01e3255aec2c8a340fd37cfadc046c2c38acc6e97dc4d51d3e |
| fengwu_gems/backends/mthreads/fengwu_kernelgen_policy.json | 新增 | 301e9852cb20fee448cb27027ba15ed29e5d251b3ee3271c250aa5f955094467 |
| fengwu_gems/backends/mthreads/fengwu_missing_ops/__init__.py | 新增 | cdd96812621d940d5fa08686ace2a44e75434280a5f725c0895d5cf428bc5bcf |
| fengwu_gems/backends/mthreads/fengwu_missing_ops/conv_candidate.py | 新增 | 7090e166bf1b5b901344c7525caffeac7f3b298a9dccc5d6d14c586a2ee510e3 |
| fengwu_gems/backends/mthreads/fengwu_missing_ops/conv_ops.py | 新增 | b5bace9ac1c039372168b3e45b6206b725782b67223327e1d08099560a284d6c |
| fengwu_gems/backends/mthreads/fengwu_missing_ops/foreach_candidate.py | 新增 | 92beb9b4e483c01ed9f7902eb46df5d391f153c73d98be3abf8093fd485097ac |
| fengwu_gems/backends/mthreads/fengwu_missing_ops/foreach_ops.py | 新增 | 2ede8c50ae5595adee555da0cb676cd1a7efaff5fe377d8b66cd292a2a65ec57 |
| fengwu_gems/backends/mthreads/fengwu_missing_ops/official_addcdiv.py | 新增 | 05193b183a137856c9998767f3b1b2d31928c8bbd7164001adf4adf0ed8dea26 |
| fengwu_gems/backends/mthreads/fengwu_missing_ops/official_softplus.py | 新增 | c6afa48e5cacc0a432e90025e9b1b315ec33a2d69c57232ef29e1f8c60502a6b |
| fengwu_gems/backends/mthreads/fengwu_missing_ops/pointwise_candidate.py | 新增 | 27ee6226aa8389ef3d41d07339df08862e628e80c4bcbd59837df7b45c515674 |
| fengwu_gems/backends/mthreads/fengwu_missing_ops/policy.json | 新增 | bac7c6de5a2203560b6a602e0b6a875a49b186b074f1dbdab9bf0e8426e41069 |
| fengwu_gems/backends/mthreads/fengwu_operators.py | 新增 | a884ad7ced77334593aa52083dfd1d3549be39d9692b26a72281793fd57588be |
| fengwu_gems/backends/mthreads/fengwu_port_policy.json | 新增 | 95d71fba5bc42f78873871484e9ec2fa8d7a6b1389093e48141689673dc50854 |
| fengwu_gems/backends/mthreads/ops/add.py | 新增 | 665ed9805be649fa49238a296f8ef253313d324a90728848ffc555083634a7f4 |
| fengwu_gems/backends/mthreads/ops/copy.py | 新增 | 8218348b786a19633867d9aa7a71e09c96c4e85640aee4d49cd2211674aea1bb |
| fengwu_gems/backends/mthreads/ops/gelu.py | 新增 | 3f5eb88f493272398745d708b2a1e1b3c6c90e0c634aa87f6ae5ce95c5b2e2c3 |
| fengwu_gems/backends/mthreads/ops/mean.py | 新增 | 5b021e5d778d05aa61cb1c8a483bdcfb6951e95ec408b75f77cde6803eddfce6 |
| fengwu_gems/backends/mthreads/ops/mul.py | 新增 | 125a5f8173ac3893b387f4b9cfeae9df6441c5152a16abecd10b48fe2c836a0c |
| fengwu_gems/backends/mthreads/ops/sub.py | 新增 | fa7526b41d37c3d2adc72b9a0dafc18cfc8409effabf22668ebe286554e6ec7d |
| fengwu_gems/backends/mthreads/runtime/backend/_mthreads/ops/addmm.py | 新增 | 69e108e4205ff5da51a5b54e65660b0faac227a7139f169c6c4b09c22cd07d91 |
| fengwu_gems/backends/mthreads/runtime/backend/_mthreads/ops/bmm.py | 新增 | 843d18f220b62aeeb1421d44f02393f67dcae65ed35f4e845a4c3a80a9c1b144 |
| fengwu_gems/backends/mthreads/runtime/backend/_mthreads/ops/gelu.py | 新增 | b1baa941eebd9c65154d470d3169486bc5bfce0c90aecbfe5ff7164eaf2d138f |

### flag_gems_overlay thead

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| fengwu_gems/backends/thead/fengwu_dispatch.py | 新增 | 5cfa030c1ffbecc8e8ffb261fc481b0a671d2386f1c7c731a6cc2dc66d8cb81a |
| fengwu_gems/backends/thead/fengwu_kernelgen_deep.py | 新增 | 34c03a5f6b95e85089b9419ccfca4dd5a931811b4397ce7455ecbc4f2532cbdb |
| fengwu_gems/backends/thead/fengwu_kernelgen_deep_followup.py | 新增 | 70422ef4d57172afd3d29ac54e0bebd94e66beb582b77e726d3817413d9b8eb4 |
| fengwu_gems/backends/thead/fengwu_kernelgen_deep_followup_policy.json | 新增 | 11a309019edea6a9dfc96be3e5f988b8e9ac99cb1b0997535eee8ca6ce80764b |
| fengwu_gems/backends/thead/fengwu_kernelgen_deep_policy.json | 新增 | dcff948dd1bf5735f2997e9cf7552c25626503e6fdb1789bcba0890abdb7e043 |
| fengwu_gems/backends/thead/fengwu_kernelgen_extra.py | 新增 | 033b8bf306b5048da2a47323c148f6a216fdde0cbe34df5b03534cc2ca51cf8a |
| fengwu_gems/backends/thead/fengwu_kernelgen_extra_policy.json | 新增 | f11df02a952e83e4514b340785ab0648d538b6f7802fab53ce5f9afb1ed6733d |
| fengwu_gems/backends/thead/fengwu_kernelgen_policy.json | 新增 | 62f4179e28743b24db101cbe74e0828edbd78fcc31718a841600673a22573700 |
| fengwu_gems/backends/thead/fengwu_missing_ops/__init__.py | 新增 | cdd96812621d940d5fa08686ace2a44e75434280a5f725c0895d5cf428bc5bcf |
| fengwu_gems/backends/thead/fengwu_missing_ops/conv_candidate.py | 新增 | 7090e166bf1b5b901344c7525caffeac7f3b298a9dccc5d6d14c586a2ee510e3 |
| fengwu_gems/backends/thead/fengwu_missing_ops/conv_ops.py | 新增 | b5bace9ac1c039372168b3e45b6206b725782b67223327e1d08099560a284d6c |
| fengwu_gems/backends/thead/fengwu_missing_ops/foreach_candidate.py | 新增 | 92beb9b4e483c01ed9f7902eb46df5d391f153c73d98be3abf8093fd485097ac |
| fengwu_gems/backends/thead/fengwu_missing_ops/foreach_ops.py | 新增 | 2ede8c50ae5595adee555da0cb676cd1a7efaff5fe377d8b66cd292a2a65ec57 |
| fengwu_gems/backends/thead/fengwu_missing_ops/official_addcdiv.py | 新增 | 05193b183a137856c9998767f3b1b2d31928c8bbd7164001adf4adf0ed8dea26 |
| fengwu_gems/backends/thead/fengwu_missing_ops/official_softplus.py | 新增 | c6afa48e5cacc0a432e90025e9b1b315ec33a2d69c57232ef29e1f8c60502a6b |
| fengwu_gems/backends/thead/fengwu_missing_ops/pointwise_candidate.py | 新增 | 8c3c798cee6e1133baae13bcfa770730c9530e8fe2340fb437fed4587baed477 |
| fengwu_gems/backends/thead/fengwu_missing_ops/policy.json | 新增 | df174d81f06f76a67ff6a707a4611de1b38c41fe7689f8c13507b6f366b645e8 |
| fengwu_gems/backends/thead/fengwu_operators.py | 新增 | 784a0bf719b25412e0d8bd31a05b894c4de19ec5ff2ac41aebc0ba4654e66d10 |
| fengwu_gems/backends/thead/fengwu_port_policy.json | 新增 | c792ee56f78ce3885083a36cd05c1159610a4b3db5fc6da0e4f013ccd01438de |
| fengwu_gems/backends/thead/ops/add.py | 新增 | 665ed9805be649fa49238a296f8ef253313d324a90728848ffc555083634a7f4 |
| fengwu_gems/backends/thead/ops/addmm.py | 新增 | e83954bcb3628ef937d7cb0abdcb1c7bc113d4f78bbb6e0779e254585ddb104d |
| fengwu_gems/backends/thead/ops/bmm.py | 新增 | 7c4d51079b462b870a40766e2524aed785e26579cf808fd282a011658ec976ac |
| fengwu_gems/backends/thead/ops/gelu.py | 新增 | d72eecb104c03d79236793942c046d4ea63f0d6565ed94a2e46f76091a1b73a4 |
| fengwu_gems/backends/thead/ops/layernorm.py | 新增 | 50a069f28e08cece9b7b8f6ac8c85dea7732c6d95802e653aa83508a702c294f |
| fengwu_gems/backends/thead/ops/mean.py | 新增 | ffe8082d041cf5a24fe5133f3b703847ef536dcfe0c2f3e6a8d52b415e400f9a |
| fengwu_gems/backends/thead/ops/mm.py | 新增 | 187f07bb0e8e905308a8cb5cc5d5cbd790be997eb958daaa967b10c4596d343d |
| fengwu_gems/backends/thead/ops/mul.py | 新增 | 09e63dc7ce356d0dad683bfaf356e1aed0b0999a642955303c15f6800c0d78a2 |
| fengwu_gems/backends/thead/ops/neg.py | 新增 | 7ea51e9888aae6287eb500a2bdb1b39321adc8b939c059041a8ae108db9d2bc8 |
| fengwu_gems/backends/thead/ops/softmax.py | 新增 | cd8e2808ae544db2e6dcea365dc41d9b1f6c868a30380e6c8e701e32a6235b8a |
| fengwu_gems/backends/thead/ops/sub.py | 新增 | fa7526b41d37c3d2adc72b9a0dafc18cfc8409effabf22668ebe286554e6ec7d |

### project_math inference hcu

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| fengwu_gems/inference/hcu/__init__.py | 新增 | 045bca97181c0ddc32f51111f7ec4c69a095310d45e7bc9282137425ded6397e |
| fengwu_gems/inference/hcu/branch_streams.py | 新增 | b583e03c450335525c5dccf51895423b288b6acca971884946563b748a8e63e0 |
| fengwu_gems/inference/hcu/layouts.py | 新增 | bb815dd41ef715b214f80c8948fba5f79c9ad7913969ef450edb3b710490c974 |
| fengwu_gems/inference/hcu/private_blas.py | 新增 | e63e08c691a28c4b3c3692017ba60f9f643ececb3990c488b9b7857074b57eaa |
| fengwu_gems/inference/hcu/private_xf32.py | 新增 | e39513c06891784aa907d3c60f1407b742f6073eff60cf64098876f2d088cded |
| fengwu_gems/inference/hcu/qualified_shapes.json | 新增 | 374908e770676cc0c9113d0470e4609dce90b737a5aa905bbc3168dd1582f333 |
| fengwu_gems/inference/hcu/residual_norm.py | 新增 | cb929969776c5489228ce04129d4b0950eec9d40e59fa97b7d0a524a4ed3adea |
| fengwu_gems/inference/hcu/routing.py | 新增 | 35694c66354a906c5006051b9d4d1442402901bbe5829b83a0117434326ea766 |
| fengwu_gems/inference/hcu/scaled_rne.py | 新增 | 303879b442237dab2efcad9c3ddf3c4d1593de5a81ad631839026e102f8302cb |

### project_math training hcu

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| fengwu_gems/training/hcu/__init__.py | 新增 | 16c37480a7f5d6232f26fc99446dd379ee13d74b740e8e971f667e79219f2ca9 |
| fengwu_gems/training/hcu/attention_layout.py | 新增 | 7c88ccf3e622d00a1c00cf98aa9f2b4ba0da0037ebcf8afb1a459e33c46dbd2c |
| fengwu_gems/training/hcu/bmm_shapes.json | 新增 | 7a960cc30253e978a65824909c2ec89b610e495e8a4c561df3d15e720858b071 |
| fengwu_gems/training/hcu/fp32_bmm.py | 新增 | 533c6b1568ff53831ff6f7a87871de396a19c0d72c2b8fefce2a4a36b8932df4 |
| fengwu_gems/training/hcu/loss_views.py | 新增 | c9da1abf020559081ac581c3a118324dffa509208ffe1bf9259158102aff6fcf |
| fengwu_gems/training/hcu/mask.py | 新增 | a1787cb056b524a2c7f5fc6639c8d5e4d31a691ed5eb09de140be3d32f8d4a77 |
| fengwu_gems/training/hcu/pyramid.py | 新增 | cbdb78dda27ee9a6375c9363cf5ca24dccfb7ff63124f7f4e23f3b4542828c75 |
| fengwu_gems/training/hcu/rope.py | 新增 | a35a5aa2d8ce16ad52828c15cc70ac865defff021bec803e9a9d95872de39a6b |
| fengwu_gems/training/hcu/window.py | 新增 | bf3e35a24180b76b9aba59d6728f6f2ba555c2ceb9c304b9af0c0b7ccfc0db0b |

### runtime

| 相对路径 | 对照状态 | 当前SHA256 |
| --- | --- | --- |
| fengwu_runtime/__init__.py | 新增 | 1b7a9e963a5c93df316d0665557d8ebf017da24a31d317642ff54c1b34c76e8e |
| fengwu_runtime/accelerator.py | 新增 | e0f3c93669829e4b493abd8fbde857c79b9223c04089cc5f9a832e414406de72 |
| fengwu_runtime/accounting.py | 新增 | 1311af1b7db554ecaf86626e15c48a991d0f93953187db53f334094b31c3730d |
| fengwu_runtime/checkpoint_output.py | 新增 | 2722c691817117dc914818fd702b9c6b9483fc37292b494c20c83ada7c3e93b0 |
| fengwu_runtime/compute_time.py | 新增 | f48e9def51d6c61d7ada9721f519a282c0ec7cf06e51e6aa38682b45687b591a |
| fengwu_runtime/configuration.py | 新增 | 9c86b0382c7e7c89fb80ca6b57b9ebeba3c7ebcd64612696519766ce434009ed |
| fengwu_runtime/flaggems.py | 新增 | 4e87130900e85f0a06cb3ad7c2151388c29f3315adb92c11eafd219c63528e0b |
| fengwu_runtime/identity.py | 新增 | 154352b4ed5e7c6945baca9fec2fe8c24be5d31b8a9a71c39b1a8a7b94f32a37 |
| fengwu_runtime/loss_log_path.py | 新增 | 2018531cc3b39e2d4ce54265720b2284c14a1081c1002db81d3b78e683361aca |
| fengwu_runtime/metrics.py | 新增 | 31d106860871fffcd2f0556b082a387dba7f86cace395b5ff2b69bf5ec017803 |
| fengwu_runtime/optimization.py | 新增 | a31acbed7c78da7f9e864abf8d94057e1e312e848f9712d900fa20063b832087 |
| fengwu_runtime/output_transfer.py | 新增 | 3e46b09543594eaf132837e31e2745d4fcfcd5495743ef1602e77df280189790 |
| fengwu_runtime/profilers/__init__.py | 新增 | 64cb9bbe986f1984f0411b932a1f29be9ab89ea9ef8b3c5a8473d766e2b08ac1 |
| fengwu_runtime/profilers/ascend.py | 新增 | 883431b985dba53265e194b9a3095b5dbbf4fd5f5053c17fb4defa0a77c41724 |
| fengwu_runtime/profilers/musa.py | 新增 | fd32866f9baa1eedc97fbb1b3d231f760dfc46a4568234a1614fdfe45c3f39d7 |
| fengwu_runtime/profilers/musa_activity.cpp | 新增 | 4dd8be99af637efed51f970b6eeaf3ee1895207e36d1eeaa22b600f047d8bf69 |
| fengwu_runtime/profilers/musa_analyzer.py | 新增 | ebb154036a66f18b7f80ed79f7517eb1951109457b5e3af6e27eb7df5cebcaf0 |
| fengwu_runtime/resident_data.py | 新增 | 320c6fb8ded9186d099a24146851b9efa391e0fab345ed40df5df3738bc72e25 |
| fengwu_runtime/run_clock.py | 新增 | 2a6a7a1918a0aad7248f95c9c528155f56143c90ed01c5256da8936abfa63d9c |
| fengwu_runtime/runtime_guard.py | 新增 | 5d4c98b0219482da59e6feeb42027102cacdd7609e3368a8850b2c16e71b61b6 |
| fengwu_runtime/timing.py | 新增 | a92949f66c01fb33485aac632bc2a51e8e379b36cdee87b4f0521b7b8c61b58e |

### 原始仅有文件

| 相对路径 | 原始SHA256 |
| --- | --- |
| FengWu/.gitignore | 0532fd69fb169dd360e3f38ec024695e12ffbbff4fa1aa18bcb9f1026d911346 |
| FengWu/PLATFORM_RUNTIME.md | fa1e9a2ea89aea945621b9dafd32c1a77d65097d985966735ffae3bef3fe1ed8 |
| FengWu/networks/cmp_yc.sh | e3aa26adb92f1c0be0f21fcb27b1b3cb4aa49d4a6403ec6e351775c682cc38f8 |
| FengWu/networks/npy_to_grads.py | 71279d80af26dc64cdf7380ee6cf97627e95093486d61634c8d89f8d18f1e821 |
| FengWu_train/PLATFORM_RUNTIME.md | f802f9ea924886ed9f20888a2efbcd72706bab27f5e47c34e6ffa1f13c9950d0 |
| FengWu_train/scripts/plot_possloss_cpu_gpu_svg.py | fa2e3a89c8269afd0af01332794b83e2e2dabca6bc4cfc6c43eccf0460cd7c7c |
