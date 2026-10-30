# 新H100 FengWu 1.0.10部署记录（2026-10-28）

最新统一版模型、数据、独立运行容器和宿主手动入口已经部署，CPU与数据检查通过。**新机GPU训推尚未验收**：23:26–23:29复核时，8张卡均有既有vLLM进程，各占73915–73951MiB；没有空闲卡。本轮未提交GPU作业，没有新推理正确性、训练loss、耗时或MFU成绩。旧H100已关闭，既有历史成绩和端到端估算继续保留原日期与性质，不能视为新机结果。

## 机器与代码位置

| 项目 | 当前部署 |
|---|---|
| 资产 | `p-ef-ch-su03-gpu45-h1-aq-2f-2-cm-265-1-8u-1-152`，`10.8.1.152` |
| 资产UUID | `fd6fb2f2-1ea7-4d26-921a-87a5c74479af` |
| 堡垒机 | `bastion.aiops.baai.ac.cn:2224`，沿用现有SSH密钥与主机信任 |
| 个人部署根 | `/public-mixed/yanglei/Ai4s` |
| 模型源码 | `/public-mixed/yanglei/Ai4s/fengwu` |
| FlagGems | **关闭，不部署厂商FG基础库，不导入flag_gems**；统一源码保留未启用的国产补充模块 |
| 推理入口 | `/public-mixed/yanglei/Ai4s/infer/applepen.sh` |
| 训练入口 | `/public-mixed/yanglei/Ai4s/train/applepen.sh` |
| 3轮训练短测 | `/public-mixed/yanglei/Ai4s/tests/train-short/applepen.sh` |
| 数据/权重 | `/public-mixed/yanglei/Ai4s/assets/era5`、`/public-mixed/yanglei/Ai4s/assets/model` |
| 个人容器 | `yl-fengwu-h100-ai4s` |
| 宿主日志 | `/public-mixed/yanglei/Ai4s/logs/<tag>.log` |
| 宿主推理结果 | `/public-mixed/yanglei/Ai4s/results/infer/<tag>`，NC与timing等均在此树下 |
| 宿主训练结果 | `/public-mixed/yanglei/Ai4s/results/train`，各run的loss、iter.log、timing、末轮checkpoint均在此树下 |
| 身份记录 | `/public-mixed/yanglei/Ai4s/results/identities/<tag>.json` |
| 提交/结束凭据 | `/public-mixed/yanglei/Ai4s/deploy/submissions/<tag>/{intent,completion}.json` |
| 编译临时空间 | 宿主`/root/yanglei/TempFile/fengwu_h100_ai4s_20261028_v1`，bind至容器`/root/yanglei_fengwu_h100_cache` |

`Ai4s`整体按相同绝对路径bind到容器。已由容器实际写入小文件、宿主读取并核对device/inode，确认结果落在宿主。源码包1.0.10的378项受控文件与五国产同版；H100的Docker宿主适配器、站点配置和离线依赖放在源码树之外的`deploy/`、`configs/`等目录，没有修改模型manifest。

## 已部署默认行为与手动命令

推理默认40步、Inductor、FlagGems off、原生FP32设置auto。锁页CPU输出缓冲区在空跑阶段预分配，空跑不计正式loop，实际D2H仍计入loop。训练采用原生Torch eager、AMP off、原activation checkpoint和AdamW；正式400轮，数据读取、CPU处理与集中H2D每200轮执行一次，即第1/201轮，N可改；磁盘checkpoint只在末轮输出。短测为3轮、N=2以覆盖第1/3轮刷新，scheduler仍按400轮。

**以下0只示范卡号，当前0–7均有占用。必须先确认目标物理卡空闲，入口不会停止他人进程。**

```bash
# 完整40步推理
cd /public-mixed/yanglei/Ai4s/infer
./applepen.sh 0

# 3轮训练短测（第1、3轮刷新）
cd /public-mixed/yanglei/Ai4s/tests/train-short
./applepen.sh 0

# 正式400轮训练（本轮尚未提交）
cd /public-mixed/yanglei/Ai4s/train
./applepen.sh 0

# 修改刷新周期的例子；不改变epoch数及学习率调度
FENGWU_DATA_REFRESH_EPOCHS=100 ./applepen.sh 0

# 只解析参数，不启动GPU工作
FENGWU_DRY_RUN=1 ./applepen.sh 0
```

正常运行默认后台、独立tag/日志；需要前台时可设`FENGWU_BACKGROUND=0`。卡号按宿主物理号输入，适配器通过GPU UUID映射至容器逻辑0。入口拒绝FlagGems on，拒绝有计算进程/显存占用/活动的目标卡。已从真实`./applepen.sh 0`入口实测拒绝占用，未创建submission、未启动GPU负载。三个dry-run成功只代表参数与源码检查，不代表设备推理/训练成功。

## 同国产平台的统计口径

- 推理纯计算采用正式40步原`accelerator compute`段；端到端采用`Inference loop total`，含D2H，不含初始化、空跑、最终拼接与NC写盘。另列包含写盘的程序总墙钟，不能混作推理loop端到端。
- 训练纯计算累计所有有效train与validation计算段，排除源数据读取、独立CPU处理、H2D/D2H、日志及磁盘checkpoint；端到端从宿主启动入口到结束，包含启动、刷新、传输和末轮写盘。
- 3轮短测主纯计算统计剔除首个有效train/validation冷batch及对应固定计算量；400轮长测保留首批。保留原始全量与分项。
- 固定计算量：推理每步16.29TFLOP，40步651.6TFLOP；train每batch65.16TFLOP、validation每batch16.29TFLOP。400轮2400/800批合计169416TFLOP。H100峰值分母沿用项目约定494.5TFLOPS，MFU分别用对应纯计算/端到端秒数计算，相对MFU按同任务MFU之比计算。

统一计时核心为`user_compute_v3`，未加入普通profiler。新H100本轮没有有效GPU时间及MFU，报告JSON中的新测量字段均为null，不把缺测写成0。

## 环境与资产复核

宿主为8×H100 80GB HBM3，驱动580.126.20。复用本机既有不可变镜像`gencast-h100-selfcontained:7c32a64`，ID `sha256:71f70ba9183bccdd17d633ae494507d7656be2392d4c9c5185a0f6a9afcb507a`。Torch精确版本`2.10.0a0+b558c986e8.nv25.11`、torchvision `0.25.0a0+7a13ad0f`、CUDA构建13.0，与历史H100 Torch版本匹配。原生matmul/cudnn TF32 true、precision high，未改为混合精度。

镜像缺失的8个依赖使用官方PyPI SHA校验的离线wheel，仅装入我方`deploy/python_deps`：Triton3.5.0、xarray2025.10.1、netCDF4 1.7.3、cftime1.6.5、h5py3.15.1、timm1.0.22、huggingface-hub0.36.0、safetensors0.6.2。原Torch和全局包未覆盖。Inductor CPU导入已通过，Triton/真实GPU编译仍待设备验收，不能仅凭Torch版本相同宣称完整GPU环境已合格。具体wheel URL/版本/SHA见恢复资料`deploy/wheel_manifest.json`。

新个人容器采用`--gpus all`、16GiB共享内存、非privileged、只对自身设`seccomp=unconfined`及memlock/stack限制。原因是该宿主默认Docker seccomp阻止普通Python线程，导致CPU导入失败；仅重建我方新容器解决，原失败个人容器已停止并以`yl-fengwu-h100-ai4s-before-thread-fix`留存。没有改公共Docker daemon、宿主驱动、公共镜像、DNS或既有vLLM服务。公共官方镜像拉取因DNS失败，故采用上述已固定镜像与个人依赖层。

新机原无所需数据。先以沐曦122当前已验收部署生成权威556文件manifest，再在本地旧备份中提取并逐文件匹配全部SHA后上传：模型4文件及ERA5 552文件，共4,575,753,671字节。不是使用未经核验的旧数据。资产包3,308,547,950字节，经现有SSH/SFTP通道上传后再次校验包SHA与全部556文件SHA。训练目录`fengwu_era5`链接至新宿主assets目录。跨区直连不可用，未改公共网络；临时源传输服务已停止、私钥及目标临时私密配置已清理。

| 检查项 | 结果 |
|---|---|
| 378项模型源码+manifest | 全部一致，版本1.0.10 |
| 556项数据/权重SHA256 | 全部一致，共4,575,753,671B |
| 555份NPY | 全部可读、有限；553份float32，均值/标准差2份float64 |
| 权重Tensor | 1175个，全部CPU有限 |
| 完整推理模型构建+默认torch.load+strict加载 | 通过，427437066参数，无缺失/多余key |
| 训练入口CPU导入 | 通过 |
| CPU单元测试 | 73/73通过，无跳过 |
| 推理/正式训练/短测三个宿主入口dry-run | 全部通过 |
| 容器输出落宿主 | 写入、读取及inode核对通过 |
| 占用卡启动保护 | 实际手动入口拒绝，未产生GPU任务 |
| GPU完整40步推理、正确性、冷编译复测 | 待空闲卡 |
| GPU训练短测与loss验证 | 待空闲卡 |
| 400轮正式长测 | 未提交 |

初次展开脚本在文件全部落盘与校验后，写最终receipt时出现`.st_size()`元数据错误。保留原失败日志，已修正辅助脚本，并独立重读全部556文件重新校验，正式有效资产凭据为`deploy/asset_validation.json`；没有隐去失败或重复覆盖数据。

## 指纹、恢复资料与后续验收

- 模型manifest：`92c347649b98ad370d7cc21b2dcdc2c63d01c7fd40c057a4a92d23dc7c2b0ec8`。
- 模型包：`965efd54eb8e1a1b689db9b4c496486ec2d1d409bedf6118221bf358490fc826`。
- 资产manifest：`3b639c08c61cb9bc0cbc479ba2eb52f16877b99a89785974bbbefec93d6b693f`。
- 资产包：`963a8f83a5fb7d0fc91bbef729900bf3bc1c28b3ec05f12cbdbf9304624eb3a6`。
- 本地恢复资料：`ai4s/deployment/h100-ai4s-20261028/`，包含实际宿主适配器、站点配置、正式/短测YAML、依赖与资产manifest、CPU准备脚本及验收快照。不含密码、临时Token、wheel和大权重数据；大包保留在远端`sources/`以及本轮工作区。
- 本轮完整工作区：`D:\CodeXworkspace\TempFile\fengwu_h100_new_deploy_20261028_v1`。本地报告：`ai4s/docs/fengwu-h100-ai4s-deployment-20261028.{md,json}`。远端：`Ai4s/README_H100.md`、`Ai4s/deploy/deployment_report.json`。

取得已确认空闲卡后，从上述宿主入口运行40步推理；如涉及冷编译，保留冷测记录并再做暖测。检查40份NC结构、全部字段有限性，以及固定历史H100的34变量240h末时次5%门槛。再完成3轮N=2短测，核对loss、1/3轮刷新、仅第3轮checkpoint和双口径计时。完成设备验收后再按用户安排启动400轮长训。本轮没有自动轮询、定时任务或等待显卡释放后自动提交的后台程序。
