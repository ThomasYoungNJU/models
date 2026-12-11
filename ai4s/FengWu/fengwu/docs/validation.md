# FengWu 验收步骤

1. 在 `fengwu/` 运行 `python -B scripts/verify_release.py`，仅核对发行清单中的文件。平台环境、输入与固定参考、产物分别按[运行指南](../../docs/fengwu-ai4s-usage-20261210.md)执行 `tools/validate.py` 对应子命令。需要 CPU 回归时，运行 `python -B -m unittest discover -s tests -v`。
2. 推理使用已准备的样例资产执行 40 步。确认 6 至 240 小时的 40 个 NetCDF 文件齐全，时次、经纬网格和字段正确，数值有限。用固定参考核对第 240 小时的 34 个字段，每字段相对误差门槛为 5%。
3. 完整单卡训练执行 400 轮。检查 `training_loss.jsonl` 的 `step` 从 1 连续到 400，训练及验证 loss 均有限。各自按绝对差之和除以对应基准绝对值之和计算整体相对误差，门槛为 5%。确认末轮 checkpoint 可读取，浮点张量有限。
4. 记录实际运行环境、退出结果和关键产物。性能比较沿用[计时与 MFU 定义](timing-and-coverage.md)。

已验证平台和结果见[验收摘要](acceptance-baseline.json)。
