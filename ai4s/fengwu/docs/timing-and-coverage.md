# 计时、MFU与覆盖口径（2026-10-20统一整理）

## 首要：普通运行的分段纯计算

用户2026-10-19最新确认：推理直接使用原`Inference loop total`中的`accelerator compute`；华为加入CPU数学反归一化。训练剔除IO、CPU处理、H2D/D2H，保留卡内部完成的工作。普通入口已经删除硬件活动采样计时，不启用profiler。

- 推理复用原同步计算段：model、cat、设备反归一化及enqueue/wait。原编译准备结束后，再用克隆输入完成一个额外空跑step；不修改正式输入、不写结果、不计入40步或TFLOP分子，恢复RNG。D2H单独计时。华为主字段为accelerator compute＋CPU反归一化，其他平台主字段严格等于accelerator compute，不加普通CPU分支开销。
- 训练每个有效train/validation batch在CPU预处理/H2D完成后至loss标量D2H前计时。使用设备流Event跨度；不支持Event时退到有完成同步的计算段墙钟，并记录方法。包含zero_grad的设备工作、前向、loss、反向、checkpoint重算、优化器；不含取数、scheduler/CPU预处理、传输、日志与磁盘checkpoint。
- 全程累计所有train和validation批次，分别列秒数和batch数，不只保存头12/4步。**短测从主统计剔除首个有效训练batch及首个有效验证batch的冷启动，同时扣除对应固定计算量；完整400epoch长测保留首批。**原始全量秒数、批次数、首批及剔除项另存，不改变训练更新、loss行数或RNG。按本轮实际执行epoch（max_epoch减begin_epoch）自动区分；`FENGWU_TRAIN_RUN_KIND=short/long`可显式声明，默认auto。只有冷批而没有稳态批时不伪造0秒/MFU。平头哥已回滚的原冷步不是有效更新，不重复累计。

这是逻辑计算段计时，保留段内CPU提交/stream等待空隙，不声称是剔除所有空洞的kernel忙碌时间。训练只在输入完成、输出前等待边界，不逐算子同步、不增加数学计算或改变RNG。`FENGWU_TIMING=0`关闭旧详细日志，仍保留结束累计。主字段`gpu_pure_compute.gpu_pure_compute_s`状态为`segmented_complete`，`timing_contract=user_compute_v3`。缺失段/未执行有效负载不伪造0秒。

## 普通入口删除活动采样

训推不再创建StepProfile/SampledTrainingProfile，不注册单步采样hook、不启动profiler，也不计算或打印kernel活动并集。旧`FENGWU_PROFILE_STEP`不再由启动器透传或由普通计时模块读取。历史trace及离线分析工具保留作证据，绝不从普通入口导入；不删除历史日志。

H100与四平台共用同源计时核心。训推完成后的78字符分隔线最终摘要依次显示：

1. **GPU上纯计算时间（主指标）**：训练分train/validation及统计batch数，明确冷批是否剔除；推理原accelerator compute，华为加入CPU数学。
2. **端到端时间（次指标）**：训练从启动到结束；推理是Inference loop total，不含空跑。
3. Python入口至最终计时点的程序总墙钟；推理此时已完成NC写盘。

训练摘要同时进入run内`iter.log`和原宿主后台日志；推理摘要进入原`FENGWU_LOG`。`timing.json`保留旧字段并追加`program_total_s`、`workload`、`completed`、`final_summary_lines`。未完成/仅init_only不得打印成成功完成的有效负载。

## 次要：端到端时间

训练主端到端为启动入口到最终结束摘要前的墙钟，包含导入、配置、建模、取数、训练、验证、所有传输和日志/checkpoint写盘。宿主适配器传递本次启动时间戳；直接run_train.sh有脚本入口回退，直接train.py有Python入口回退，JSON标明clock source。原trainer调用仅保留`trainer_call_s`分项，不再当端到端。推理端到端严格为正式40步Inference loop total，不含空跑、初始化、拼接和NC写盘；另列程序总墙钟，不能与推理端到端混称。

华为CPU FP64反归一化单列并加入主纯计算值，不能隐藏。MFU标明分母版本、窗口及计时方法，历史单步诊断不外推整个长训。

## 固定计算量

训练每个有效 train batch 固定 65.16 TFLOP，包含 checkpoint 重算。消除冗余工作算优化收益，不减少比较分子。400epoch 历史总估计 169416 TFLOP 包含 2400 train 和 800 validation，不能除以仅训练时间。

推理每步固定16.29 TFLOP、40步651.6 TFLOP；训练验证每batch固定16.29 TFLOP。比较分母按用户最新约定：H100494.5T、华为188T、沐曦160T、摩尔215T、**平头哥65T**。MFU为`固定有效TFLOP/(峰值分母TFLOPS×GPU纯计算秒数)`；相对H100是同任务MFU之比，不是墙钟速度比。记录分母来源为项目比较约定，不把平头哥旧65.16T实测结果混入。**新海光BW1101按用户最新约定170T**；这是项目比较分母，不是硬件峰值检测值。历史240T原始记录不改写。可显式指定经确认的`FENGWU_PEAK_TFLOPS`。

## FlagGems＋项目算子

`fengwu_gems.coverage.calculate`对冻结分母和实际执行证据取去重交集。项目数学算子计入 FG 补充，但必须有来源 SHA、实际成功发射、硬件回链和原语义映射；注册、导入和 CPU 控制代码不算。种类覆盖率、时间占比、FLOPs 比例分别报告。分母不因融合变少，不能通过无效算子刷覆盖。
