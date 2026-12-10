# FengWu 1.0.10 发布说明

FengWu 1.0.10 提供共用的训练、推理与运行环境接口，以及按设备架构选择的平台适配。训练和预报分别使用对应的模型和权重格式。平台、软件栈和启动参数见[平台配置](platforms.md)。

单卡 400 轮训练与完整 40 步推理已在六类设备上完成验证。模型权重及输入数据由部署环境提供。数值验收范围见[验收步骤](validation.md)，已验证平台和指标见[验收摘要](acceptance-baseline.json)。

`release.json` 供源码完整性校验。运行 `python -B scripts/verify_release.py` 核对文件。需重新打包时，在独立暂存目录中运行 `scripts/build_release.py`。第三方代码及授权见[来源声明](../NOTICE.md)。
