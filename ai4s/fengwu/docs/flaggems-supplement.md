# 项目新增FlagGems代码

模型、`fengwu_runtime`与`fengwu_gems`共用`fengwu_version.VERSION=1.0.10`。
本版保留1.0.9的全部项目算子、数值及环境准入条件；六项版本元数据指纹随1.0.10迁移。
不统一或升级厂商FG基础二进制。

## 源码位置

| 部分 | 位置 | 内容 |
|---|---|---|
| 五套FG补充 | `fengwu_gems/backends/{ascend,metax,mthreads,thead,hcu}` | 项目dispatch、operators、缺失算子、派生/回移核及策略 |
| gfx938推理新增 | `fengwu_gems/inference/hcu` | 路由、布局、私有BLAS/xf32、残差归一化等 |
| gfx938训练新增 | `fengwu_gems/training/hcu` | FP32 bmm、RoPE、window、pyramid、attention布局、mask/loss视图 |
| 模型侧补充 | 两个模型入口的`utils/*_opt` | 与模型形状/精度绑定的核、生命周期、源准入与策略 |
| 整合层 | `fengwu_gems/loader.py`、`catalog.json`、`coverage.py` | 惰性加载、基础/补充源SHA、覆盖映射 |

具体文件、分类和SHA见[source-inventory.json](source-inventory.json)。
不把所有带Triton/原生BLAS的模型核自动算成FG；覆盖仍须原有执行/硬件证据。

`catalog.json`包含五国产159个补充源文件：华为34、沐曦27、摩尔27、平头哥30、海光41。
其中包含策略JSON，不代表159个算子或覆盖率。
基于既有厂商环境派生/复制的代码保留原许可证、注释与源指纹。
gfx938新核与模型适配还包括在前述159个文件之外，清单分组列出。

## 环境边界

各平台FG基础的全部`.py/.json/.yaml/.yml/.cpp`须严格匹配catalog，
包括已有注册glue。校验成功才将项目模块映射到原`flag_gems.*`命名空间。
安装目录不会被写入；同一进程禁止后端切换及重复注册。
H100保持原生Torch/Inductor、FG off，不借用国产FG资格。

此包不是任意纯净upstream FlagGems的通用安装器。后续重部署优先复用已验收个人容器/镜像；
基础不匹配时保留差异证据，另行适配验证，不能删除校验或仅重算SHA。
完整厂商FG、Torch/Triton、SDK/驱动是外部环境，不纳入项目源码发行。

## 来源与核验

`provenance.json`记录原模型/共享源及当前对应，`guard_migrations.json`记录已批准的控制源迁移。
原两处RoPE源指纹常量迁移不能称为文件字节未变。
本次1.0.10整理对模型/FG数学核与1.0.9逐SHA确认不变；H100适配器按历史归档SHA确认原字节。
共同推理入口仅增加NVIDIA编译控制，原正式循环和函数/类AST不变。
许可证见`fengwu_gems/LICENSE.FlagGems`和根`NOTICE.md`。

重新部署检查补充来源/实际launch/硬件回链/语义映射，再按固定原生API集合D计算覆盖。
导入成功、注册数和文件数不构成覆盖证据；融合不缩小D。
