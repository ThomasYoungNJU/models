# FengWu 1.0.10 五国产Ai4s重新部署及训推验证

记录时间：2026-10-26T18:44:34.724946+08:00。本轮实际从本地统一源码重新部署，五个平台均完成40步推理及复测、原预报科学门槛、3轮训练短测及复测，随后从宿主机手动形式入口提交400轮长测并确认第一轮loss有限，未等待长测结束。

## 同一版本与部署位置

统一源码378个受控文件逐SHA核对，五个平台均为1.0.10。manifest SHA256：`92c347649b98ad370d7cc21b2dcdc2c63d01c7fd40c057a4a92d23dc7c2b0ec8`；同一模型归档SHA256：`965efd54eb8e1a1b689db9b4c496486ec2d1d409bedf6118221bf358490fc826`。指定本地Git工作树与工作区镜像仍保持相同源码；没有stage、commit、push或切换分支。

部署来源是指定本地Git工作树中的1.0.10内容，运行身份由manifest和归档SHA固定。当前FengwuInit的HEAD仍为bc7059bc87a4b86ff10b7227244af4135f64952d；源码及新增部署资料保留为工作树改动，待用户审阅提交。

| 平台 | 节点 | 提交设备号 | 宿主Ai4s根 | 新活动容器 |
|---|---|---|---|---|
| 华为910C | ascend110 | 4 | `/public-flash/yanglei/Ai4s` | `yl-fengwu-910c` |
| 沐曦C550 | metax122 | 0 | `/public-flash/yanglei/Ai4s` | `yl-fengwu-metax` |
| 摩尔线程S5000 | mthreads16 | 7 | `/datapool/yanglei/Ai4s` | `yl-fengwu-moore-data-musa7` |
| 平头哥PPU | thead229 | 0 | `/mnt/cpfs/yanglei/Ai4s` | `yl-fengwu-pingtou-shared` |
| 海光BW1101 | hygon1_2 | 0 | `/public-flash/yanglei/Ai4s` | `yl-fengwu-hygon` |

沐曦、摩尔因原主节点存在其他任务，分别采用122、16备用节点。海光在主节点1-2的0号卡部署；备用1-17容器中其他任务保持运行。这里只切换上述新Ai4s站点，没有把历史其他站点也标成已更新。五个新容器分别通过全部73项CPU检查及FG来源核验。

## 未修改原始FG到统一版本

| 平台 | 未修改原始身份 | 原始文件数 | 基础修改或新增 | 明确删除 | 合格基础文件数 |
|---|---|---|---|---|---|
| 华为910C | 98fae44cdf2898f39c7f24f080d7c88b83d7c593 | 1697 | 35 | 0 | 1720 |
| 沐曦C550 | bc598906b9e495907bc0efbf20e24302b339f2fe | 1744 | 30 | 0 | 1760 |
| 摩尔线程S5000 | flag_gems-5.0.2-py3-none-any.whl | 1396 | 27 | 0 | 1413 |
| 平头哥PPU | 6d8afe3d04d5280a4ed0a971583031f3fe3abe48 | 1658 | 31 | 0 | 1677 |
| 海光BW1101 | 6d8afe3d04d5280a4ed0a971583031f3fe3abe48 | 1658 | 66 | 15 | 1663 |

本地ai4s/deployment/fengwu-1.0.10-20261026包含204个文件及独立bundle清单。字节保护.gitattributes和五个自动修复钩子的精准排除已补齐；在临时Git仓库中启用core.autocrlf=true和父级CRLF属性，全部204个文件检出后仍逐SHA一致，只读预提交检查保留。

各Ai4s/sources保留原始归档及独立未修改解包，活动FlagGems由原始输入加固定补丁重建并逐文件SHA核对；项目FG补充由同一个fengwu_gems包加载。海光以未修改5.0.2 upstream归档为起点应用其完整基础差异，未虚构旧目录的Git commit。厂商Torch/Triton/SDK二进制保持对应已验收环境。

旧自用FG已先备份，再从新活动导入路径退出。华为、沐曦、摩尔数据容器及海光保留before镜像和改名旧容器；摩尔原独立训练容器也归档停止。平头哥整镜像commit超时，因此保留完整停止的旧容器作为回滚副本，复用其原不可变厂商镜像并把新增CPU依赖逐字节复制到宿主Ai4s。海光旧宿主FG已完整打包后原子迁入Ai4s/backups，原路径指向新树；备用节点活动容器绑定的旧目录inode及全部FG源在迁移前后相同，其他作业未被中断。

原始FG和基础差异已整理为独立源码重建资料；本地五平台重建得到与现场完全相同的原始及合格文件集合，已有输出目录会被拒绝覆盖。

## 推理复测成绩

每次都由宿主机Ai4s/infer中的`./applepen.sh <物理卡号>`提交，原始命令、tag和实际Docker命令逐次留存。先完成完整首轮，再执行完整复测；下表固定采用复测，不选最快值。复测均未观察到新增二进制算子缓存文件。

| 平台 | 纯计算秒 | 40步端到端秒 | Python程序总墙钟秒 | 计算MFU | 40步端到端MFU | NC文件 |
|---|---|---|---|---|---|---|
| 华为910C | 21.652 | 21.937 | 78.720 | 16.007% | 15.800% | 40/40 |
| 沐曦C550 | 22.538 | 23.245 | 118.867 | 18.070% | 17.520% | 40/40 |
| 摩尔线程S5000 | 19.939 | 20.365 | 187.986 | 15.199% | 14.882% | 40/40 |
| 平头哥PPU | 20.695 | 21.499 | 175.612 | 48.440% | 46.629% | 40/40 |
| 海光BW1101 | 25.422 | 26.025 | 111.449 | 15.077% | 14.728% | 40/40 |

沿用项目user_compute_v3：推理端到端指正式40步自回归循环，包含实际D2H及CPU反归一化，排除初始化、空跑与NC写盘；完整Python程序墙钟另列。华为纯计算包含其CPU数学反归一化。固定40步651.6 TFLOP，峰值分母沿用华为188、沐曦160、摩尔215、平头哥65、海光170 TFLOPS。MFU是固定工作量除以对应时间和项目峰值分母，不是相对运行时比值。本轮没有新增H100测试或估算。

五平台实际output_transfer回执均为enabled/preallocated_pinned_host_output，锁页内存在空跑阶段申请，空跑全张量对照逐值一致，正式循环40次拷贝及完成等待均未移出计时。华为复用1个286,554,240字节槽；其余平台各40个槽、合计22,924,339,200字节，保留原逐时次独立输出语义。

## 预报正确性

全部40个文件逐一核对6至240小时时次、721×1440网格、经纬度顺序、原34字段和全网格有限值；科学数值对比使用固定H100的240小时NC及原diagnose_fengwu.py，保持34字段和5%阈值，NC中的单位不重复转换。

| 平台 | 34字段均值误差 | 最差字段 | 最差字段误差 | Z500误差 | 原5%门槛 |
|---|---|---|---|---|---|
| 华为910C | 0.402038% | v500 | 1.300307% | 0.009567% | 34/34通过 |
| 沐曦C550 | 0.158203% | v500 | 0.491050% | 0.003866% | 34/34通过 |
| 摩尔线程S5000 | 0.369691% | v500 | 1.211676% | 0.009790% | 34/34通过 |
| 平头哥PPU | 0.165125% | v500 | 0.507216% | 0.003508% | 34/34通过 |
| 海光BW1101 | 0.439237% | v500 | 1.425326% | 0.009891% | 34/34通过 |

固定H100 NC SHA256：`ef40446ff1b1f78b36c94db70cc40eeb6a44c85564e42c1becec7aeb3cb8917c`。新远端NC以本次tag、inode、mtime、完整SHA及逐1MiB块SHA固定；若与本地已归档候选逐字节匹配，则以这些相同字节重新运行原诊断，避免无谓重复传输。所有性能时间均来自本次新作业。

## 训练短测及长测提交

| 平台 | 短测纯计算秒 | 短测完整端到端秒 | 计算MFU | 完整端到端MFU | train / val loss偏差 |
|---|---|---|---|---|---|
| 华为910C | 77.148 | 142.663 | 8.199% | 4.737% | 0.001521% / 0.003816% |
| 沐曦C550 | 75.642 | 158.548 | 9.826% | 5.009% | 0.003203% / 0.009267% |
| 摩尔线程S5000 | 50.312 | 109.784 | 10.993% | 5.383% | 0.048445% / 0.101938% |
| 平头哥PPU | 40.901 | 104.901 | 44.730% | 18.635% | 0.000320% / 0.001999% |
| 海光BW1101 | 74.031 | 139.651 | 9.449% | 5.352% | 0.001842% / 0.004906% |

短测执行3epoch、18训练及6验证batch。纯计算按原短测规则同时扣除各阶段首个有效batch的时间和工作量，剩17训练、5验证，1189.17 TFLOP；完整端到端仍包含启动、全部18/6 batch、两次刷新及最后checkpoint，端到端MFU使用完整1270.62 TFLOP，避免分子分母范围混用。短测loss比较固定H100科学训练参考的前3轮，train/val均按原Σ|差|/Σ|参考|、5%阈值；不代表本轮400轮收敛已验收。

每个平台两轮短测均验证：N=2只在第1、3轮读取、CPU处理和集中H2D；有效输入/标签按原样本及shuffle语义复用；仅第3轮写checkpoint_latest.pth一次。长测改回400轮、N=200，预计第1、201轮刷新，仅第400轮输出checkpoint，scheduler仍锚定400轮。长测第一轮loss及末轮结果分开记录，未提前宣称后者通过。

| 平台 | 长测初始train_loss | 长测初始val_loss | 提交及运行状态 |
|---|---|---|---|
| 华为910C | 0.994031 | 0.314696 | 已提交，第一轮正常；未等终态 |
| 沐曦C550 | 0.994047 | 0.314706 | 已提交，第一轮正常；未等终态 |
| 摩尔线程S5000 | 0.993749 | 0.314827 | 已提交，第一轮正常；未等终态 |
| 平头哥PPU | 0.994043 | 0.314692 | 已提交，第一轮正常；未等终态 |
| 海光BW1101 | 0.994029 | 0.314691 | 已提交，第一轮正常；未等终态 |

## 宿主机入口和输出

所有提交均从以下宿主目录执行，没有临时export，也未直接拼Docker长命令作为人工提交。每个站点入口只接受本次核验的物理卡；换卡需重新核对空闲状态及绑定。

### 华为910C ascend110

```bash
cd /public-flash/yanglei/Ai4s/infer
./applepen.sh 4
cd /public-flash/yanglei/Ai4s/tests/train-short
./applepen.sh 4
cd /public-flash/yanglei/Ai4s/train
./applepen.sh 4
```

长测tag：`ascend_train_bm-jn-zs-zone1-910C-64G-10-110_20261026_175601_520220_609434_992e6381`。

宿主长测日志：`/public-flash/yanglei/Ai4s/logs/ascend_train_bm-jn-zs-zone1-910C-64G-10-110_20261026_175601_520220_609434_992e6381.log`。

宿主长测结果和trainloss：`/public-flash/yanglei/Ai4s/results/train/ascend/world_size1-ascend_train_bm-jn-zs-zone1-910C-64G-10-110_20261026_175601_520220_609434_992e6381`。

### 沐曦C550 metax122

```bash
cd /public-flash/yanglei/Ai4s/infer
./applepen.sh 0
cd /public-flash/yanglei/Ai4s/tests/train-short
./applepen.sh 0
cd /public-flash/yanglei/Ai4s/train
./applepen.sh 0
```

长测tag：`metax_train_bm-zksg-wx-zone1-d-mc550-64g-2-122_20261026_175416_468884_985307_8d74d7ba`。

宿主长测日志：`/public-flash/yanglei/Ai4s/logs/metax_train_bm-zksg-wx-zone1-d-mc550-64g-2-122_20261026_175416_468884_985307_8d74d7ba.log`。

宿主长测结果和trainloss：`/public-flash/yanglei/Ai4s/results/train/metax/world_size1-metax_train_bm-zksg-wx-zone1-d-mc550-64g-2-122_20261026_175416_468884_985307_8d74d7ba`。

### 摩尔线程S5000 mthreads16

```bash
cd /datapool/yanglei/Ai4s/infer
./applepen.sh 7
cd /datapool/yanglei/Ai4s/tests/train-short
./applepen.sh 7
cd /datapool/yanglei/Ai4s/train
./applepen.sh 7
```

长测tag：`mthreads_train_bm-mthreads-bjsjq-zone1-moer-s5000-80g-38-16_20261026_174811_044151_3224967_12bb8eaf`。

宿主长测日志：`/datapool/yanglei/Ai4s/logs/mthreads_train_bm-mthreads-bjsjq-zone1-moer-s5000-80g-38-16_20261026_174811_044151_3224967_12bb8eaf.log`。

宿主长测结果和trainloss：`/datapool/yanglei/Ai4s/results/train/mthreads/world_size1-mthreads_train_bm-mthreads-bjsjq-zone1-moer-s5000-80g-38-16_20261026_174811_044151_3224967_12bb8eaf`。

### 平头哥PPU thead229

```bash
cd /mnt/cpfs/yanglei/Ai4s/infer
./applepen.sh 0
cd /mnt/cpfs/yanglei/Ai4s/tests/train-short
./applepen.sh 0
cd /mnt/cpfs/yanglei/Ai4s/train
./applepen.sh 0
```

长测tag：`thead_train_dsw-766246-9578bd86-vmm4s_20261026_103607_095390_541692_5fe2e90b`。

宿主长测日志：`/mnt/cpfs/yanglei/Ai4s/logs/thead_train_dsw-766246-9578bd86-vmm4s_20261026_103607_095390_541692_5fe2e90b.log`。

宿主长测结果和trainloss：`/mnt/cpfs/yanglei/Ai4s/results/train/thead/world_size1-thead_train_dsw-766246-9578bd86-vmm4s_20261026_103607_095390_541692_5fe2e90b`。

### 海光BW1101 hygon1_2

```bash
cd /public-flash/yanglei/Ai4s/infer
./applepen.sh 0
cd /public-flash/yanglei/Ai4s/tests/train-short
./applepen.sh 0
cd /public-flash/yanglei/Ai4s/train
./applepen.sh 0
```

长测tag：`hcu_train_bm-srwl-sh-zone9-d-bw1100-144g-1-2_20261026_175422_564528_1133124_c53e54ef`。

宿主长测日志：`/public-flash/yanglei/Ai4s/logs/hcu_train_bm-srwl-sh-zone9-d-bw1100-144g-1-2_20261026_175422_564528_1133124_c53e54ef.log`。

宿主长测结果和trainloss：`/public-flash/yanglei/Ai4s/results/train/hcu/world_size1-hcu_train_bm-srwl-sh-zone9-d-bw1100-144g-1-2_20261026_175422_564528_1133124_c53e54ef`。

每个Ai4s下，logs保存捕获stdout/stderr，results/infer保存全部NC及推理timing，results/train保存训练loss、iter.log、TensorBoard、timing、resident_data及末轮checkpoint，deploy保存提交和校验回执，backups保存回滚资料。训练N可在train/site.json中的FENGWU_DATA_REFRESH_EPOCHS修改；短测N独立为2。

五平台逐一核对Docker bind为Ai4s读写、FG只读；宿主与容器中的实际日志、NC、短测checkpoint、trainloss及计时文件具有相同设备号、inode和内容前缀SHA，完成文件大小也一致；docker diff未发现NC/checkpoint/trainloss写入容器层。编译缓存落在各平台自己的宿主scratch，并挂载到运行时固定缓存路径。

## 本轮修正和证据

部署修正包括：安装型FG的overlayfs目录跨层移动改为备份后的shutil.move；Docker commit输出中的弃用提示与image ID分开解析；海光CPU检查加载与正式环境一致的DTK库；华为推理接入原外置xarray依赖；平头哥保留整旧容器并恢复新增CPU依赖。数学代码、模型参数、FP32/AMP策略及科学阈值均未因此修改。

平头哥首次长时间编译期间，采集窗口接续脚本遗漏controls变量触发了只清理本任务的保护，首轮没有有效成绩；日志和缓存保留，修正采集代码后重新通过手动入口提交。后续采集使用有限的90分钟编译保护窗口。来自同节点原环境的编译缓存仅按原键补充缺失项，厂商镜像身份相同，不改源码、不伪造缓存键，后续完整复测及科学门槛仍须通过。失败记录未计入性能表。

主机输出与完整源码审计、原始提交和冷/热计时、全40文件检查、每字段科学诊断、短测loss及长测初始记录，均在本次证据目录。

- [完整结构化汇总](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/summary.json)
- [基础FG源码重建资料](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/deployment_package/README.md)
- [五平台本地重建验证](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/deployment_package_verified.json)
- [本地统一源码与Git状态核对](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/local_source_verified.json)

- 华为910C：[原始阶段回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/ascend110_status.json)、[宿主落盘核验](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/ascend110_host_output_audit.json)、[预报正确性](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/ascend110_inference_correctness.json)、[短测loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/ascend110_short_warm_loss_correctness.json)。
- 沐曦C550：[原始阶段回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/metax122_status.json)、[宿主落盘核验](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/metax122_host_output_audit.json)、[预报正确性](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/metax122_inference_correctness.json)、[短测loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/metax122_short_warm_loss_correctness.json)。
- 摩尔线程S5000：[原始阶段回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/mthreads16_status.json)、[宿主落盘核验](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/mthreads16_host_output_audit.json)、[预报正确性](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/mthreads16_inference_correctness.json)、[短测loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/mthreads16_short_warm_loss_correctness.json)。
- 平头哥PPU：[原始阶段回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/thead229_status.json)、[宿主落盘核验](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/thead229_host_output_audit.json)、[预报正确性](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/thead229_inference_correctness.json)、[短测loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/thead229_short_warm_loss_correctness.json)。
- 海光BW1101：[原始阶段回执](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/hygon1_2_status.json)、[宿主落盘核验](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/hygon1_2_host_output_audit.json)、[预报正确性](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/hygon1_2_inference_correctness.json)、[短测loss](/D:/CodeXworkspace/TempFile/fengwu_ai4s_redeploy_20261026_v1/hygon1_2_short_warm_loss_correctness.json)。
