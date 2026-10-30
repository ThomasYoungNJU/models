# FengWu 1.0.10 基础FlagGems重建资料

本目录是2026-10-26五国产Ai4s实际重部署使用的基础FG补丁及完整文件清单。统一项目包仍为1.0.10，manifest SHA256为`92c347649b98ad370d7cc21b2dcdc2c63d01c7fd40c057a4a92d23dc7c2b0ec8`。这些资料补齐厂商基础FG的复现输入，项目新增算子仍由同一`fengwu/fengwu_gems`发行包加载。厂商Torch、Triton、SDK及驱动继续使用已验证的对应二进制环境。

每个平台先从未修改的Git archive或原始wheel解包并核对全部基础文件，保留一份未修改的`FlagGems-pristine`，再应用清单中的修改及明确删除项，最终逐文件SHA核对完整合格集合。基础源差异和项目补充源分开记录；没有从旧环境复制整个修改后目录来冒充未修改原版。

## 固定原始输入

| 平台 | 原始Git commit或wheel身份 | 原始归档SHA256 | 修改或新增文件 / 删除文件 |
|---|---|---|---:|
| ascend | `98fae44cdf2898f39c7f24f080d7c88b83d7c593` | `b41904476f9b71d259a9f9641ec3f36ea1a9326f00d914b588cccf672e7aa204` | 35 / 0 |
| metax | `bc598906b9e495907bc0efbf20e24302b339f2fe` | `68943436fc8f6fba32b539f9b6ac4aef59d4dadc3cc4b43828ace203094c3fea` | 30 / 0 |
| mthreads | `flag_gems-5.0.2-py3-none-any.whl` | `d7c5a6121bf2d3f7daddde43bfa7cae739de6cb5b294dcfe7ae6173045c35552` | 27 / 0 |
| thead | `6d8afe3d04d5280a4ed0a971583031f3fe3abe48` | `cf1ef2a71f9b814b76131a319c5d52c17abab3b0ba32ecdcd473f117d9d8ec91` | 31 / 0 |
| hcu | `6d8afe3d04d5280a4ed0a971583031f3fe3abe48` | `cf1ef2a71f9b814b76131a319c5d52c17abab3b0ba32ecdcd473f117d9d8ec91` | 66 / 15 |

Git原始库为 https://github.com/flagos-ai/FlagGems 。摩尔使用原厂5.0.2 wheel；海光以同一未修改5.0.2 upstream archive为起点，再完整应用其基础源差异，没有虚构海光原目录的Git commit。原始归档未放入本源码目录；本次已分别保存在各Ai4s的`sources/original.tar.gz`或`original.whl`，本地完整备份在本次测试证据的`source_assets/<platform>/`。取得原始文件后必须匹配表中SHA，不能仅凭版本号替换。上游许可原文保存在`upstream_licenses`，补丁保留其原代码声明。

## Git字节保护

本目录的`.gitattributes`关闭文本换行、filter、ident和工作树编码转换，以保留原始补丁SHA。仓库中五个会修改文件的预提交钩子对本目录沿用模型的排除策略，只读检查保留。不要对固定补丁运行格式化或自动修复后继续沿用原manifest。

## 重建

在新建的个人暂存根运行，不覆盖任何已存在目录：

```bash
python3 -B build_base.py --platform ascend --original /personal/original.tar.gz --output /personal/Ai4s
```

`--platform`支持ascend、metax、mthreads、thead、hcu。成功输出包括未修改的`sources/FlagGems-pristine`、重建后的`FlagGems/src/flag_gems`及完整校验回执。然后把同一个FengWu1.0.10模型归档解包到`Ai4s/fengwu`，按现场部署记录绑定数据、权重、只读FG和宿主机输出目录。不要在构建目录中运行pip升级厂商Torch或Triton。

最终项目运行时将重建的`FlagGems`只读挂载到容器`/root/FlagGems`，安装型FG或原可编辑路径用兼容链接指向该树。保留匹配厂商环境中的原wheel元数据。宿主手动入口、选卡、环境加载及所有日志/NC/checkpoint输出路径属于站点部署层，不写入模型受控源码。

此脚本只重建源码，不启动Docker或占用GPU。设备资格仍需73项CPU检查、完整40步推理及原34字段5%科学门槛、训练短测后逐平台确认。重建校验成功本身不是设备或算子覆盖验收。
