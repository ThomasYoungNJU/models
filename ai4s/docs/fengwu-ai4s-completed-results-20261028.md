# FengWu 1.0.10 六平台训推终态与训练正确性

更新日期：2026-10-30。汇总同一1.0.10版本的六平台40步推理及完整400轮训练结果：五国产为10月26日提交、10月28日收集验收；H100采用新从41（10.8.1.41）10月30日实际完成的暖推理和400轮训练。六平台训练均完成，完整loss及最终checkpoint检查均通过。所有相对MFU统一以本报告H100实测值为分母。

## 首先检验400轮训练结果

固定科学训练基准SHA256：`9b19afb9d98212cf0231c356827228403b4ac99b50110b0681bc6017403bfdcb`。原diagnose_training_loss.py SHA256：`de80ff218bdd916463a417b23c3fa2bc7ed578407d015d6b11e1c5485a7882a9`。参考、脚本及5%阈值均未修改。每个平台先确认连续400行、step严格1～400、无重复且两列均有限，再分别运行原脚本。

整体门槛：`Σ|candidate−reference| / Σ|reference| ×100 ≤ 5%`，覆盖全部400轮。单轮偏差另列，不把整体通过表述成每轮通过。

| 平台 | epoch400 train loss | epoch400 val loss | 全程train误差 | 全程val误差 | 单轮>5%数 train/val | 原整体门槛 |
|---|---|---|---|---|---|---|
| H100 | -5.176869 | -5.188860 | 0.7529% | 0.9911% | 0 / 8 | 通过 |
| 华为910C | -5.159179 | -5.172884 | 0.5910% | 0.8747% | 0 / 7 | 通过 |
| 沐曦C550 | -5.183113 | -5.195853 | 0.8072% | 1.1022% | 1 / 7 | 通过 |
| 摩尔S5000 | -5.153117 | -5.165032 | 0.6428% | 0.8660% | 0 / 3 | 通过 |
| 平头哥PPU | -5.148317 | -5.160482 | 0.6884% | 0.9425% | 1 / 7 | 通过 |
| 海光BW1101 | -5.144984 | -5.158368 | 0.6290% | 0.9279% | 0 / 4 | 通过 |

全部六平台均通过；训练整体误差0.591%～0.807%，验证整体误差0.866%～1.102%。H100的train/val整体相对差为0.752925% / 0.991078%；验证单轮超过5%的轮次为37、49、62、82、120、122、141、157，最大单轮偏差为第120轮9.831617%。原始逐轮诊断、超线轮次、MAE和RMSE见各平台证据，整体通过不表示逐轮全部通过。

每份末轮checkpoint均实际读取，采用CPU映射及mmap扫描全部模型和优化器浮点张量，并计算整个文件SHA256；保存文件读前后的inode、大小和mtime一致。六份checkpoint的epoch均为400，包含完整model、optimizer、lr_scheduler、metric_best；1177个模型状态Tensor、3531个优化器Tensor全部有限，Adam step全部为2400，metric_best与完整val轨迹最小值一致。

| 平台 | checkpoint字节 | epoch | 模型/优化器Tensor | Adam step | 数值及结构 |
|---|---|---|---|---|---|
| H100 | 6850173899 | 400 | 1177 / 3531 | 2400 | 通过 |
| 华为910C | 6850131659 | 400 | 1177 / 3531 | 2400 | 通过 |
| 沐曦C550 | 6850173899 | 400 | 1177 / 3531 | 2400 | 通过 |
| 摩尔S5000 | 6850171898 | 400 | 1177 / 3531 | 2400 | 通过 |
| 平头哥PPU | 6850173899 | 400 | 1177 / 3531 | 2400 | 通过 |
| 海光BW1101 | 6850173899 | 400 | 1177 / 3531 | 2400 | 通过 |

华为旧式NPU序列化需要其官方RE_MAP_CPU标志，普通map_location只约束storage而不能阻止其自定义Tensor恢复到NPU。首次通用读取未纳入CPU验收；最终检查使用RE_MAP_CPU=True，并在检查进程内禁止Tensor.npu设备迁移，确认所有Tensor实际位于CPU。该处理只作用于独立检查进程，checkpoint及模型源码保持原字节。

以上为完整工程loss一致性及最终训练产物检查。下文预报误差来自固定预训练权重的40步验收（五国产10月26日、H10010月30日），与400轮训练后权重的气象技能测试范围不同。

## 统一计时与MFU定义

- 推理：正式40步循环包含计算、实际D2H及必要CPU数学，排除初始化、空跑、锁页内存申请、最终concat和NC写盘；完整Python墙钟另列。华为计算主指标含CPU FP64反归一化。
- 训练：完整400轮的2400训练及800验证batch，首个有效batch也计入；纯计算含forward/loss/backward、activation checkpoint重算、优化器、清零等既有卡内计算分段。完整端到端从宿主启动至最终完成点，含初始化、数据读取、CPU处理、H2D/D2H、验证、GC/控制、日志及末轮文件输出。
- 固定工作量：推理651.6 TFLOP；训练169416 TFLOP。项目峰值分母：H100494.5、华为188、沐曦160、摩尔215、平头哥65、海光170 TFLOPS。
- MFU＝固定工作量／时间／项目峰值×100%；相对MFU＝平台MFU／同口径H100 MFU×100%。端到端MFU是吞吐折算值；分段计时及MFU不等于硬件kernel忙碌率，相对MFU不等于墙钟速度比。

## 同版本40步推理复测

五国产使用10月26日新Ai4s部署、通过宿主applepen提交的完整40步复测，零新增二进制算子缓存文件。H100使用10月30日新从41的完整40步暖测，FlagGems off、Inductor，正式循环内零新增编译图；完整冷/暖记录均保留。以下均为同版实测，本次整理未重新运行推理。

| 平台 | 纯计算(s) | 计算MFU | 相对H100计算MFU | 端到端(s) | 端到端MFU | 相对H100端到端MFU |
|---|---|---|---|---|---|---|
| H100 | 7.477 | 17.622% | 100.00% | 8.003 | 16.465% | 100.00% |
| 华为910C | 21.652 | 16.007% | 90.84% | 21.937 | 15.800% | 95.96% |
| 沐曦C550 | 22.538 | 18.070% | 102.54% | 23.245 | 17.520% | 106.41% |
| 摩尔S5000 | 19.939 | 15.199% | 86.25% | 20.365 | 14.882% | 90.39% |
| 平头哥PPU | 20.695 | 48.440% | 274.88% | 21.499 | 46.629% | 283.20% |
| 海光BW1101 | 25.422 | 15.077% | 85.56% | 26.025 | 14.728% | 89.45% |

| 平台 | Python完整程序墙钟(s) | 240h均值误差 | 最差字段误差 | 原34字段门槛 | 40个NC时次/网格/有限值 |
|---|---|---|---|---|---|
| H100 | 142.586 | 0.061378% | 0.198806% | 34/34通过 | 40/40通过 |
| 华为910C | 78.720 | 0.402038% | 1.300307% | 34/34通过 | 40/40通过 |
| 沐曦C550 | 118.867 | 0.158203% | 0.491050% | 34/34通过 | 40/40通过 |
| 摩尔S5000 | 187.986 | 0.369691% | 1.211676% | 34/34通过 | 40/40通过 |
| 平头哥PPU | 175.612 | 0.165125% | 0.507216% | 34/34通过 | 40/40通过 |
| 海光BW1101 | 111.449 | 0.439237% | 1.425326% | 34/34通过 | 40/40通过 |

预报使用固定H100科学NC的240小时末时次、原34字段和5%阈值；经纬度/时次/全网格有限值已对全部40文件核对。数值比较保留NC中的原单位，没有重复转换。五国产详细部署、冷/热记录和NC SHA见10月26日报告；H100见[从41部署验收](fengwu-h100-pair-deployment-results-20261030.md)。

## 本轮400轮训练终态

| 平台 | 纯计算(s) | 计算MFU | 相对H100计算MFU | 端到端(s) | 端到端MFU | 相对H100端到端MFU |
|---|---|---|---|---|---|---|
| H100 | 3379.035 | 10.139% | 100.00% | 3454.921 | 9.916% | 100.00% |
| 华为910C | 10875.885 | 8.286% | 81.72% | 11086.641 | 8.128% | 81.97% |
| 沐曦C550 | 10825.373 | 9.781% | 96.47% | 10946.675 | 9.673% | 97.54% |
| 摩尔S5000 | 7164.433 | 10.999% | 108.48% | 7298.884 | 10.796% | 108.87% |
| 平头哥PPU | 5814.578 | 44.825% | 442.11% | 5937.998 | 43.894% | 442.64% |
| 海光BW1101 | 10613.727 | 9.389% | 92.61% | 10759.158 | 9.262% | 93.41% |

六项均对应原提交tag的完成产物；均无该tag残留进程，timing.completed=true，全部2400/800计算段完整，无缺段或被扣除的长测首批。未把后台提交成功当作训练退出成功，也未以trainer_call替代端到端。

| 平台 | epoch与训练/验证batch | 实际刷新轮 | 两次刷新总耗时(s) | checkpoint输出 | 末轮checkpoint(s) |
|---|---|---|---|---|---|
| H100 | 400；2400 / 800 | 1、201 | 5.548 | 仅400轮，1份latest | 14.151 |
| 华为910C | 400；2400 / 800 | 1、201 | 5.191 | 仅400轮，1份latest | 12.268 |
| 沐曦C550 | 400；2400 / 800 | 1、201 | 7.443 | 仅400轮，1份latest | 11.834 |
| 摩尔S5000 | 400；2400 / 800 | 1、201 | 5.106 | 仅400轮，1份latest | 7.256 |
| 平头哥PPU | 400；2400 / 800 | 1、201 | 4.797 | 仅400轮，1份latest | 5.243 |
| 海光BW1101 | 400；2400 / 800 | 1、201 | 14.633 | 仅400轮，1份latest | 11.212 |

每次集中H2D上传5,157,976,320字节，两次合计10,315,952,640字节（约9.607GiB）。这是应用层驻留输入/标签上传量，不能当作实测物理硬盘流量。所有结果位于宿主Ai4s/results，日志位于Ai4s/logs；checkpoint及其他输出路径、源文件SHA和各文件稳定性随采集归档。

## 端到端与纯计算之间的差额

| 平台 | 完整E2E－纯计算(s) | GC/barrier累计(s) | checkpoint累计(s) | checkpoint占完整E2E | 刷新总计(s) |
|---|---|---|---|---|---|
| H100 | 75.886 | 27.705 | 14.159 | 0.410% | 5.548 |
| 华为910C | 210.755 | 133.919 | 12.286 | 0.111% | 5.191 |
| 沐曦C550 | 121.302 | 67.741 | 11.844 | 0.108% | 7.443 |
| 摩尔S5000 | 134.451 | 91.635 | 7.268 | 0.100% | 5.106 |
| 平头哥PPU | 123.421 | 50.695 | 5.252 | 0.088% | 4.797 |
| 海光BW1101 | 145.432 | 81.773 | 11.225 | 0.104% | 14.633 |

差额还包括启动、主机调度、事件分段之外的控制/同步、日志等。GC/barrier与checkpoint使用原trainer分项日志；刷新是独立记录的主机数据路径，部分成本已处于train墙钟范围，因此此表不把各列直接相加制造精确拆分。六平台checkpoint占完整端到端约0.088%～0.410%。

## 部署、运行标识和证据

两项工作均为1.0.10，manifest SHA256：`92c347649b98ad370d7cc21b2dcdc2c63d01c7fd40c057a4a92d23dc7c2b0ec8`。五国产10月28日、H10010月30日采集时，六平台各378项受控源文件均与该manifest一致。H100采用新从41的实测结果；本次只整合已有验收数据，模型、配置和阈值保持。

### H100 h10041（从41，10.8.1.41）

- hostname：`p-ef-ch-su02-gpu41-h1-aq-2f-2-cm-284-7-8u-1-41`；物理1卡，FlagGems off。
- 推理暖测tag：`h10041_infer_warm_20261030_v1`；纯计算7.477354秒，循环端到端8.003137秒，完整Python墙钟142.586152秒。
- 训练400轮tag：`h10041_long_20261030_v1`；2026-10-30 11:40:43 +0800正常完成，exit0。
- 宿主训练结果：`/public-mixed/yanglei/Ai4s/results/train/h100/world_size1-h10041_long_20261030_v1`。
- 宿主训练日志：`/public-mixed/yanglei/Ai4s/logs/h10041_long_20261030_v1.log`。
- 训练完整Python墙钟3454.263268秒；完整端到端3454.920679秒（约57分35秒），包含启动、两次刷新和末轮写盘。
- 末轮checkpoint SHA256：`1464a82367c987c13a1bff30331a969c834445abc70e9506aaa60dbcb064c3db`。
- [完整400轮一致性和checkpoint验收](fengwu-h100-long-completed-results-20261030.md)；[完整收集证据](fengwu-h100-long-evidence-20261030/terminal_validation.json)。

### 华为910C ascend110

- 推理复测tag：`ascend_infer_bm-jn-zs-zone1-910C-64G-10-110_20261026_173355_843030_4137784_60456405`。
- 训练400轮tag：`ascend_train_bm-jn-zs-zone1-910C-64G-10-110_20261026_175601_520220_609434_992e6381`。
- 宿主训练结果：`/public-flash/yanglei/Ai4s/results/train/ascend/world_size1-ascend_train_bm-jn-zs-zone1-910C-64G-10-110_20261026_175601_520220_609434_992e6381`。
- 宿主训练日志：`/public-flash/yanglei/Ai4s/logs/ascend_train_bm-jn-zs-zone1-910C-64G-10-110_20261026_175601_520220_609434_992e6381.log`。
- 末轮checkpoint SHA256：`caa958852bc70c2fa7f85daf37404b682eda91d836bcba9efd722f51aee9e7ac`。

### 沐曦C550 metax122

- 推理复测tag：`metax_infer_bm-zksg-wx-zone1-d-mc550-64g-2-122_20261026_173255_681876_959625_0028f573`。
- 训练400轮tag：`metax_train_bm-zksg-wx-zone1-d-mc550-64g-2-122_20261026_175416_468884_985307_8d74d7ba`。
- 宿主训练结果：`/public-flash/yanglei/Ai4s/results/train/metax/world_size1-metax_train_bm-zksg-wx-zone1-d-mc550-64g-2-122_20261026_175416_468884_985307_8d74d7ba`。
- 宿主训练日志：`/public-flash/yanglei/Ai4s/logs/metax_train_bm-zksg-wx-zone1-d-mc550-64g-2-122_20261026_175416_468884_985307_8d74d7ba.log`。
- 末轮checkpoint SHA256：`d17d03a1515b50d1787680b7cf4de6ca7c0b366ded6f6d747f3f54791f610f0d`。

### 摩尔S5000 mthreads16

- 推理复测tag：`mthreads_infer_bm-mthreads-bjsjq-zone1-moer-s5000-80g-38-16_20261026_173220_156884_3169175_6c2ea6ea`。
- 训练400轮tag：`mthreads_train_bm-mthreads-bjsjq-zone1-moer-s5000-80g-38-16_20261026_174811_044151_3224967_12bb8eaf`。
- 宿主训练结果：`/datapool/yanglei/Ai4s/results/train/mthreads/world_size1-mthreads_train_bm-mthreads-bjsjq-zone1-moer-s5000-80g-38-16_20261026_174811_044151_3224967_12bb8eaf`。
- 宿主训练日志：`/datapool/yanglei/Ai4s/logs/mthreads_train_bm-mthreads-bjsjq-zone1-moer-s5000-80g-38-16_20261026_174811_044151_3224967_12bb8eaf.log`。
- 末轮checkpoint SHA256：`e96bb246178eed0da253eef8c5a56dfbaa9322de786e4867b29224c82c981d4e`。

### 平头哥PPU thead229

- 推理复测tag：`thead_infer_dsw-766246-9578bd86-vmm4s_20261026_102631_088153_527780_5f675206`。
- 训练400轮tag：`thead_train_dsw-766246-9578bd86-vmm4s_20261026_103607_095390_541692_5fe2e90b`。
- 宿主训练结果：`/mnt/cpfs/yanglei/Ai4s/results/train/thead/world_size1-thead_train_dsw-766246-9578bd86-vmm4s_20261026_103607_095390_541692_5fe2e90b`。
- 宿主训练日志：`/mnt/cpfs/yanglei/Ai4s/logs/thead_train_dsw-766246-9578bd86-vmm4s_20261026_103607_095390_541692_5fe2e90b.log`。
- 末轮checkpoint SHA256：`533d06e39060cbb760dafcee6fc8bcb9332576ed6554c716d3a95e8bda28517c`。

### 海光BW1101 hygon1_2

- 推理复测tag：`hcu_infer_bm-srwl-sh-zone9-d-bw1100-144g-1-2_20261026_173544_924797_1079629_85df612f`。
- 训练400轮tag：`hcu_train_bm-srwl-sh-zone9-d-bw1100-144g-1-2_20261026_175422_564528_1133124_c53e54ef`。
- 宿主训练结果：`/public-flash/yanglei/Ai4s/results/train/hcu/world_size1-hcu_train_bm-srwl-sh-zone9-d-bw1100-144g-1-2_20261026_175422_564528_1133124_c53e54ef`。
- 宿主训练日志：`/public-flash/yanglei/Ai4s/logs/hcu_train_bm-srwl-sh-zone9-d-bw1100-144g-1-2_20261026_175422_564528_1133124_c53e54ef.log`。
- 末轮checkpoint SHA256：`fd7da6fc38a829badbfa7a9a39abbb41dbebd2a94432f88d62c8be820198b13d`。

完整逐轮loss诊断、最终checkpoint CPU扫描回执、trainer分项和所有原始小文件，见以下资料。检查过程只读取原始产物；未重新提交模型训推或修改权重。

- [六平台结构化完整结果](fengwu-ai4s-completed-results-20261028.json)
- [五国产完整400轮loss验收](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/loss_validation.json)
- [H100完整400轮loss验收](fengwu-h100-long-evidence-20261030/loss_validation.json)
- [400轮终态与刷新/输出策略核验](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/terminal_validation.json)
- [10月26日部署与推理原报告](/D:/项目_国产气象AI大模型/GitFengwu/models/ai4s/docs/fengwu-ai4s-redeployment-20261026.md)

- H100：[采集回执](fengwu-h100-long-evidence-20261030/terminal.json)、[checkpoint CPU扫描](fengwu-h100-long-evidence-20261030/h10041_checkpoint_CPU_verified.json)、[原始loss](fengwu-h100-long-evidence-20261030/evidence/run/training_loss.jsonl)。
- 华为910C：[采集回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/ascend110_terminal.json)、[checkpoint CPU扫描](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/ascend110_checkpoint_CPU_verified.json)、[原始loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/evidence/ascend110/run/training_loss.jsonl)。
- 沐曦C550：[采集回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/metax122_terminal.json)、[checkpoint CPU扫描](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/metax122_checkpoint_CPU_verified.json)、[原始loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/evidence/metax122/run/training_loss.jsonl)。
- 摩尔S5000：[采集回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/mthreads16_terminal.json)、[checkpoint CPU扫描](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/mthreads16_checkpoint_CPU_verified.json)、[原始loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/evidence/mthreads16/run/training_loss.jsonl)。
- 平头哥PPU：[采集回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/thead229_terminal.json)、[checkpoint CPU扫描](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/thead229_checkpoint_CPU_verified.json)、[原始loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/evidence/thead229/run/training_loss.jsonl)。
- 海光BW1101：[采集回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/hygon1_2_terminal.json)、[checkpoint CPU扫描](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/hygon1_2_checkpoint_CPU_verified.json)、[原始loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_long_results_20261028_v1/evidence/hygon1_2/run/training_loss.jsonl)。
