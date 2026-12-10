# 多平台部署

从[运行指南](fengwu-ai4s-usage-20261210.md)开始，按[平台配置表](../fengwu/docs/platforms.md)选择平台参数、设备接口和匹配的厂商软件栈。

1. 准备对应平台的驱动、SDK 和 PyTorch 环境。H100 使用原生 Torch。五种国产平台使用各自匹配的 [FlagGems 基础及项目补充](../FlagGems/README.md)。
2. 配置[数据、权重与统计量](../fengwu/docs/data-and-checkpoints.md)，为运行分配已授权的空闲设备及可写输出目录。
3. 使用 `fengwu/scripts/train.sh` 和 `fengwu/scripts/infer.sh` 启动。完成后按[验收步骤](../fengwu/docs/validation.md)核对产物。

统一版本及 6 种硬件的验证结果见[验收报告](fengwu-ai4s-completed-results-20261028.md)。
