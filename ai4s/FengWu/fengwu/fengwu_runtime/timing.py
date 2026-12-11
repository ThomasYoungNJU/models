"""User timing contract: warmed inference loop and full-launch training wall time.

There are deliberately no profiler imports, sampled-step wrappers or hardware
activity measurements in this runtime module.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path


def final_summary(
    result,
    program_total_s,
    emit=print,
    *,
    workload,
    completed=True,
    output=None,
    launch_elapsed_s=None,
    launch_clock_source="python_entry",
):
    """Persist the final authoritative times only after useful work finishes."""
    result = copy.deepcopy(result) if result is not None else {}
    if workload == "train":
        result["end_to_end_s"] = (
            (program_total_s if launch_elapsed_s is None else launch_elapsed_s)
            if completed
            else None
        )
        result["end_to_end_scope"] = (
            "training launch through final completion point, including startup, CPU, IO, H2D/D2H, validation and checkpoint writing"
        )
        result["end_to_end_clock_source"] = launch_clock_source
    gpu = result.get("gpu_pure_compute") or {"state": "not_captured", "gpu_pure_compute_s": None}
    value = gpu.get("gpu_pure_compute_s")
    labels = {"train": "训练", "infer": "推理"}
    label = labels[workload]
    lines = [
        "=" * 78,
        "FengWu {}结束：最终计时摘要 [{}]".format(
            label, "完成" if completed else "未完成/未执行有效负载"
        ),
    ]
    if gpu.get("state") == "segmented_complete" and value is not None:
        suffix = "；华为含CPU反归一化" if gpu.get("CPU_math_in_primary") else ""
        lines += [f"【主指标】GPU上纯计算时间：{value:.6f} 秒{suffix}"]
        if workload == "train":
            phases = gpu.get("phases", {})
            for name, label_cn in (("train", "训练"), ("validation", "验证")):
                part = phases.get(name, {})
                included = part.get("first_step_included", True)
                lines += [
                    "  {}计算：{:.6f} 秒；{}个统计batch；首有效batch {:.6f} 秒（{}）".format(
                        label_cn,
                        part.get("seconds", 0.0),
                        part.get("steps", 0),
                        part.get("first_step_s", 0.0),
                        "长测已计入" if included else "短测已剔除，计算量同步扣除",
                    )
                ]
            if gpu.get("cold_excluded"):
                lines += [
                    "  原始全部有效批次计算：{:.6f} 秒；仅统计剔除冷批，训练更新和loss记录不删减。".format(
                        gpu["raw_compute_s"]
                    )
                ]
        else:
            lines += [
                "  统计范围：空跑之后正式{}步；不含空跑、D2H和写盘。".format(gpu.get("steps", "?")),
                "  accelerator compute：{:.6f} 秒；CPU反归一化：{:.6f} 秒".format(
                    gpu.get("accelerator_compute_s", value), gpu.get("CPU_math_s", 0.0)
                ),
            ]
    else:
        lines += [
            "【主指标】GPU上纯计算时间：无完整计算段（未完成、未执行有效负载或无稳态批次，不记为0秒）"
        ]
    if workload == "train":
        lines += ["  口径：剔除IO、独立CPU处理和H2D/D2H；保留卡内计算、重算、优化器、D2D和清零。"]
    e2e = result.get("end_to_end_s")
    scope = (
        "训练从启动到结束，含初始化/取数/训练/验证/传输/日志/checkpoint写盘"
        if workload == "train"
        else "Inference loop total：正式40步，不含空跑/初始化/NC写盘"
    )
    lines += [
        "【次指标】端到端时间：{}；{}".format(
            f"{e2e:.6f} 秒" if e2e is not None else "未完成/不可用", scope
        ),
        f"程序总墙钟（Python入口至最终计时点）：{program_total_s:.6f} 秒",
    ]
    if workload == "train" and result.get("trainer_call_s") is not None:
        lines += ["  trainer调用分项：{:.6f} 秒（不是训练端到端）".format(result["trainer_call_s"])]
    from .accounting import mfu_record

    accounting = mfu_record(gpu)
    if accounting["MFU_percent"] is not None:
        lines += [
            "  计算MFU：{:.6f}%；固定计算量 {:.6f} TFLOP；峰值分母 {:.6f} TFLOPS。".format(
                accounting["MFU_percent"], accounting["effective_TFLOP"], accounting["peak_TFLOPS"]
            )
        ]
    elif accounting["peak_TFLOPS"] is None:
        lines += ["  计算MFU：未计算（该设备峰值分母尚未确定，不沿用旧型号）。"]
    lines += ["=" * 78]
    for line in lines:
        emit(line)
    result.update(
        gpu_pure_compute=gpu,
        program_total_s=program_total_s,
        workload=workload,
        completed=completed,
        final_summary_lines=lines,
        accounting=accounting,
    )
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".partial")
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        temporary.replace(output)
    return result


def report(
    end_to_end_s,
    emit=print,
    *,
    workload="infer",
    e2e_scope="Inference loop total, excluding warmup and NetCDF writing",
    cpu_compute_s=0.0,
    compute_timing=None,
    output=None,
):
    result = {
        "gpu_pure_compute": compute_timing
        or {"state": "no_useful_steps", "gpu_pure_compute_s": None},
        "timing_contract": "user_compute_v3",
        "end_to_end_s": end_to_end_s if workload == "infer" else None,
        "end_to_end_scope": e2e_scope,
        "CPU_compute_s": cpu_compute_s,
    }
    if workload == "train":
        result["trainer_call_s"] = end_to_end_s
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return result
