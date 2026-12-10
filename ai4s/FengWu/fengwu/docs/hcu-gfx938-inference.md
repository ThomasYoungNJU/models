# 海光 BW1101 推理配置

在支持 gfx938 的厂商 Torch、DTK 和匹配 FlagGems 环境中使用 `hcu` 平台。准备[推理资产](data-and-checkpoints.md)，然后从模型目录运行。

```bash
bash scripts/infer.sh --platform hcu --device 0 \
  --model-dir /path/to/inference-assets --output-dir /path/to/forecast-results
```

`--device` 取部署环境中可用的设备编号。`FENGWU_HCU_INFER_OPT` 控制模型侧推理适配，FlagGems 由 `FENGWU_FLAGGEMS` 独立控制。硬件和软件条件见[平台配置](platforms.md)，结果检查见[验收步骤](validation.md)。
