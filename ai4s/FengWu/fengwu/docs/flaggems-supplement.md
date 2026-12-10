# FengWu 项目算子补充

`fengwu_gems/` 随模型以 1.0.10 版本提供。`backends/` 包含华为、海光、沐曦、摩尔线程和平头哥的补充算子与策略。`inference/hcu/` 及 `training/hcu/` 提供海光 gfx938 相关实现。与模型形状或精度绑定的适配位于训练和预报各自的 `utils/*_opt`。

`catalog.json` 声明各厂商基础源码的准入指纹。运行时核对匹配的基础后，将项目补充加载到相应命名空间。每个进程使用对应的设备和平台配置。H100 使用原生 Torch 与 Inductor 路径，FlagGems 关闭。

源文件与指纹见[源码清单](source-inventory.json)，软件栈见[平台配置](platforms.md)，许可见[来源声明](../NOTICE.md)。
