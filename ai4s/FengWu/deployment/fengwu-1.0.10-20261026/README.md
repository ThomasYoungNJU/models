# FlagGems 基础源码重建

按平台使用表中指定的原始归档和校验值。海光与平头哥使用相同的上游归档，并分别应用各自的补丁。摩尔线程使用厂商 wheel。

| 平台 | 原始Git commit或wheel身份 | 原始归档SHA256 | 修改或新增文件 / 删除文件 |
|---|---|---|---:|
| ascend | `98fae44cdf2898f39c7f24f080d7c88b83d7c593` | `b41904476f9b71d259a9f9641ec3f36ea1a9326f00d914b588cccf672e7aa204` | 35 / 0 |
| metax | `bc598906b9e495907bc0efbf20e24302b339f2fe` | `68943436fc8f6fba32b539f9b6ac4aef59d4dadc3cc4b43828ace203094c3fea` | 30 / 0 |
| mthreads | `flag_gems-5.0.2-py3-none-any.whl` | `d7c5a6121bf2d3f7daddde43bfa7cae739de6cb5b294dcfe7ae6173045c35552` | 27 / 0 |
| thead | `6d8afe3d04d5280a4ed0a971583031f3fe3abe48` | `cf1ef2a71f9b814b76131a319c5d52c17abab3b0ba32ecdcd473f117d9d8ec91` | 31 / 0 |
| hcu | `6d8afe3d04d5280a4ed0a971583031f3fe3abe48` | `cf1ef2a71f9b814b76131a319c5d52c17abab3b0ba32ecdcd473f117d9d8ec91` | 66 / 15 |

从本目录运行以下命令，将归档及输出路径换成实际值。

```bash
python -B build_base.py --platform ascend --original /path/to/original.tar.gz --output /path/to/new-stage
```

可选平台为 `ascend`、`hcu`、`metax`、`mthreads` 和 `thead`。脚本验证原始归档，应用指定补丁，再逐文件校验结果。完成后使用对应的厂商运行时与项目补充。上游许可在 `upstream_licenses/` 中。
