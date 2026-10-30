# 从本地Git开始多平台重部署

本版1.0.10为下一轮的统一源码起点。本次只整理本地代码，不启动远端训练/推理或切换站点。
历史验收见[release-1.0.10.md](release-1.0.10.md)，本版现场资格须逐平台重新验证。
H100原Inductor适配器已按历史SHA收录，并接入共同入口；仍严格要求原Torch/H100/FP32环境。

## 1. 固定源码身份

本地Git根目录是`models`，模型路径`ai4s/fengwu`。
先人工审阅现有改动并在需要时提交；本次整理不自动stage、commit、push或更换分支。
后续部署记录选定commit、模型版本/revision、release manifest SHA和归档SHA。

```bash
cd <models-checkout>/ai4s/fengwu
python -B scripts/verify_release.py
python -B -m unittest discover -s tests -v
python -B scripts/build_release.py --archive /personal/output/fengwu-1.0.10.tar.gz
```

把同一个归档分发到所有平台的个人隔离release根，或从同一个commit检出并核对manifest。
不要仅复制某个平台子目录、在不同节点修改模型源码或用重建SHA掩盖未知源差异。
源码中的`.gitattributes`禁止换行、filter、ident和编码转换；release及准入按原字节工作。
仓库预提交配置对`ai4s/fengwu/`跳过自动格式化/修复，保留只读JSON/YAML等检查。
任何有意改变受准入源的工作都需要新版本及对应回归，不运行通用formatter后沿用旧资格。

## 2. 准备实际环境和外部资产

在已有个人厂商容器中核对版本、FG基础SHA、设备架构/绑定、驱动和实际空闲资源。
不要修改共享安装环境，不因容器名称存在就启动旧容器或断言空闲。
把release根作为bind mount可见路径；同包中不写死新节点的绝对路径。
链接训练NPY至`FengWu_train/fengwu_era5`，推理资产使用`--model-dir`。
资产格式见[data-and-checkpoints.md](data-and-checkpoints.md)。
华为CPU反归一化附带已验收`host_denorm.so`及原CPP，ABI/CPU架构不同需单独重建/准入，不能静默替换。

## 3. 入口检查与设备短测

容器内按[platforms.md](platforms.md)使用同一`train.sh`/`infer.sh`；先`--dry-run`检查解析命令。
国产需复现当前驻留方案时显式设`FENGWU_DATA_REFRESH_EPOCHS=200`，
并确认原FG/优化状态、FP32策略、模型输入/标签、采样顺序及更新数。
短测仅缩执行epoch，保持400轮scheduler锚点；测试N=2的第1、3轮刷新和N=0对照。
驻留缓存预算与生产数据限制须先检查，不自动丢样本来满足显存。
本地无Torch时CPU tensor测试跳过不算执行通过，须在已有Torch环境补验。

## 4. 完整验收后切换

1. 比较原合格版本与候选的原输入/标签、前向/梯度/一次更新及适用的完整状态，保留既有容差。
2. 正式40步输出检查全部NC时次/坐标/有限性，并用固定H100科学NC做原34字段末时次诊断。
3. 按需要执行400轮；检查全部train/val loss、2400/800计算段、刷新[1,201]、仅末轮checkpoint。
4. 使用原loss诊断及固定科学参考，原5%整体门槛不改；多步非确定性边界单列。
5. 核对来源/覆盖、纯计算和完整端到端，然后逐节点切换宿主入口并保留旧包回滚。

原宿主`applepen`不因源码上传而自动切换。
五国产现有适配器支持已知个人容器；H100同源码容器内入口为`--platform nvidia`，
其Docker宿主适配与优化后性能需另验。H100估算时间不算新设备成绩。

每个站点应留存commit、manifest SHA、归档SHA、容器/挂载/设备、命令、tag、loss/timing、
NC比较及FG来源/覆盖。站点差异留在部署记录，不改整包源码。
