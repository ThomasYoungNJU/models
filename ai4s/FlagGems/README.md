# FengWu FlagGems多平台源码交付包1.0.10

本目录收录**现有五国产部署实际使用的完整FlagGems基础运行源码、统一项目补充及原始输入/补丁锁**，供同一项目发行包按平台部署。统一项目补充版本为1.0.10；各厂商基础库使用下表各自固定的上游输入，**当前不是同一upstream commit**。原来的上游版本字段保留原值，没有把不同基础库改名为相同版本。

|平台|基础上游版本|固定原始输入|完整基础包文件|catalog内补充文件|
|---|---|---|---|---|
|ascend|5.3.0rc2|`98fae44cdf2898f39c7f24f080d7c88b83d7c593`|1720|34|
|metax|5.0.2|`bc598906b9e495907bc0efbf20e24302b339f2fe`|1760|27|
|mthreads|5.0.2|`flag_gems-5.0.2-py3-none-any.whl`|1413|27|
|thead|5.0.2|`6d8afe3d04d5280a4ed0a971583031f3fe3abe48`|1677|30|
|hcu|5.0.2|`6d8afe3d04d5280a4ed0a971583031f3fe3abe48`|1663|41|

H100采用原生Torch/Inductor，**FlagGems off**，不借用国产库或其设备资格。

## 内容

- `bases/<platform>/src/flag_gems`：该平台完整已验收基础包，逐文件与原重部署完整SHA集合及项目loader准入双重一致。Git来源的平台另保留构建文件、测试和上游说明；摩尔来自原厂wheel，原wheel元数据独立留档。
- `supplement/fengwu_gems`、`supplement/fengwu_version.py`：从同一FengWu1.0.10受控源码逐字节复制，五平台catalog共159项补充文件，并包括现行海光gfx938推理/训练补充与公共loader。184个fengwu_gems受控文件加1份版本文件共同交付；文件数不是算子数或覆盖率。
- `platforms.lock.json`：基础版本/原始输入SHA、完整基础文件数、补充数及平台策略。
- `reproduction/`：现行原始归档SHA锁、全部补丁/明确删除项、许可、基础重建脚本与`receipts/`中的五份重建回执。大原始归档不重复放入Git，重建时必须取得匹配SHA的原始输入，禁止随意拉取最新版替代。
- `release.json`和`manifests/`：整个交付包分组件的完整文件集合与SHA。`scripts/verify_bundle.py`只用Python标准库检查，不加载Torch/厂商FG、不占GPU。

保留了全部已验收flag_gems运行文件。原始仓库文档站点的第三方Hugo主题未复制，其准确路径在lock中列出，不影响运行包或模型准入。模型相关的形状/精度适配器仍保留在`../fengwu/FengWu*/.../utils/*_opt`，运行时与模型同版；这些不自动归类为FG库。

## 核验与按平台导出

在本目录执行：

```bash
python3 -B scripts/verify_bundle.py
python3 -B scripts/export_platform.py --platform ascend --output /personal/new-FG-stage
```

平台可选ascend、metax、mthreads、thead、hcu。导出必须使用不存在的新个人目录：`FlagGems/`为选定基础树，`project_sources/`为同一完整补充包；输出export_receipt.json。脚本不覆盖现有部署、不执行pip、不自动切换站点或启动GPU任务。原始基础重建仍可使用`reproduction/build_base.py --platform ... --original ... --output ...`。

现行FengWu运行时继续从模型发行根加载fengwu_gems；本目录是其字节一致的可复现独立交付副本。重新部署时使用匹配的原厂Torch/Triton/FlagTree/SDK环境，基础树按站点记录只读绑定为`/root/FlagGems`；完整补充必须与模型保持同版，先激活补充再import flag_gems。不要仅把五个base目录同时加入PYTHONPATH，也不要用不带依赖约束的pip升级已验收环境。

源码复制/导出校验不能代替设备验收。现有设备成绩和完整400轮loss门槛见[统一结果](../docs/fengwu-ai4s-completed-results-20261028.md)，来源和差异见[模型补充说明](../fengwu/docs/flaggems-supplement.md)。本次整理不改变模型manifest或现有远端部署。
