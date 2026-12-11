# FengWu FlagGems 多平台源码包 1.0.10

本目录提供五种厂商基础源码及同一版本的 FengWu 项目补充。各厂商基础的上游提交、上游版本和校验值见 [`platforms.lock.json`](platforms.lock.json)。H100 使用其原生 Torch 环境，FlagGems 关闭。

| 内容 | 位置 |
| --- | --- |
| 平台基础源码及上游许可 | `bases/<platform>/` |
| 同版本项目补充 | `supplement/` |
| 基础重建工具、补丁和固定输入标识 | [`reproduction/`](reproduction/README.md) |
| 文件校验清单 | `release.json` 和 `manifests/` |

在本目录执行以下命令。输出路径使用新的可写目录。

```bash
python -B scripts/verify_bundle.py
python -B scripts/export_platform.py --platform ascend --output /path/to/new-stage
```

可选平台为 `ascend`、`hcu`、`metax`、`mthreads` 和 `thead`。导出得到平台基础 `FlagGems/` 和项目补充 `project_sources/`。部署时使用匹配的厂商 Torch、Triton、SDK 和驱动。项目补充应与模型版本匹配，用模型入口初始化。许可和来源见[声明](NOTICE.md)。

导出工具会核对仓库内的清单，并按重建清单中的 `export_whitespace` 还原厂商文件的换行和空白，再核对原始厂商摘要。运行时请使用导出的 `FlagGems/src` 或已通过同一校验的厂商安装。`bases/` 用作重建输入，不直接加入 `PYTHONPATH`。导出不安装软件包，环境还需提供对应发行包的版本元数据和依赖。若存在 editable 安装，以实际导入路径和源码校验结果为准。
