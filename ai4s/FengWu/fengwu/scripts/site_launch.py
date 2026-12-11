"""Host-only Docker adapter. No Torch import, stopped-container start or card search.

The same release is used at every site. Bind mounts and device mapping belong to
deployment, not scientific Python code. Existing user data stays outside it.
"""

from __future__ import annotations

import time

_HOST_ENTRY_START_NS = time.time_ns()

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.launch_defaults import apply_defaults

CANDIDATES = {
    "ascend": {
        "train": ["yl-fengwu-910c", "yl-fengwu-910c-io109", "yl-fengwu-910c-io111"],
        "infer": ["yl-fengwu-910c", "yl-fengwu-910c-io109", "yl-fengwu-910c-io111"],
    },
    "metax": {
        "train": ["yl-fengwu-metax-io101", "yl-fengwu-metax-io121", "yl-fengwu-metax"],
        "infer": ["yl-fengwu-metax-io101", "yl-fengwu-metax-io121", "yl-fengwu-metax"],
    },
    "mthreads": {
        "train": ["yl-fengwu-moore-train-musa7", "yl-fengwu-moore-data-musa7"],
        "infer": ["yl-fengwu-moore-data-musa7"],
    },
    "thead": {"train": ["yl-fengwu-pingtou-shared"], "infer": ["yl-fengwu-pingtou-shared"]},
    "hcu": {"train": ["yl-fengwu-hygon"], "infer": ["yl-fengwu-hygon"]},
}


def runtime_environment(platform, workload, inherited):
    """Preserve the original host CLI controls without inheriting visibility."""
    env = {
        k: v
        for k, v in inherited.items()
        if k.startswith("FENGWU_")
        and k not in ("FENGWU_SOURCE_SHA256", "FENGWU_SOURCE_FILES", "FENGWU_PROFILE_STEP")
    }
    if workload == "train":
        env["FENGWU_TRAIN_START_NS"] = str(_HOST_ENTRY_START_NS)
    names = (
        "WORLD_SIZE",
        "TENSOR_MODEL_PARALLEL_SIZE",
        "PIPELINE_MODEL_PARALLEL_SIZE",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
        "TE_PARALLEL_COMPILER",
    )
    env.update({k: inherited[k] for k in names if k in inherited})
    if workload == "infer" and platform in ("ascend", "metax", "thead", "hcu"):
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        if platform != "ascend":
            env.setdefault("MKL_NUM_THREADS", "4")
        else:
            env.setdefault("TE_PARALLEL_COMPILER", "2")
    threads = int(env.get("TORCHINDUCTOR_COMPILE_THREADS", "2"))
    if threads < 1:
        raise ValueError("Compilation concurrency must be positive")
    env["TORCHINDUCTOR_COMPILE_THREADS"] = str(min(threads, 2))
    if platform == "ascend" and "TE_PARALLEL_COMPILER" in env:
        threads = int(env["TE_PARALLEL_COMPILER"])
        if threads < 1:
            raise ValueError("TE compilation concurrency must be positive")
        env["TE_PARALLEL_COMPILER"] = str(min(threads, 2))
    fp32 = "on"
    if platform == "hcu":
        fp32 = "auto"
    elif platform == "ascend":
        fg_off = env.get("FENGWU_FLAGGEMS", "on").lower() in ("off", "false", "0", "no")
        opt_off = env.get("FENGWU_ASCEND_INFER_OPT", "auto").lower() == "off"
        if workload == "train" or fg_off or opt_off:
            fp32 = "auto"
    env.setdefault("FENGWU_FP32_ACCEL", fp32)
    return env


def mapped(path, mounts):
    path = Path(path).resolve()
    options = []
    for mount in mounts:
        if mount["Type"] != "bind":
            continue
        source = Path(mount["Source"]).resolve()
        try:
            relative = path.relative_to(source)
        except ValueError:
            continue
        options.append((len(source.parts), str(Path(mount["Destination"]) / relative)))
    if not options:
        raise RuntimeError(
            "Release/data is not bind-mounted into the selected personal container: " + str(path)
        )
    return max(options)[1]


def select(workload):
    explicit = os.environ.get("FENGWU_CONTAINER")
    names = subprocess.check_output(
        ["docker", "ps", "-a", "--format", "{{.Names}}"], text=True
    ).splitlines()
    if explicit:
        matches = [
            (p, explicit)
            for p, v in CANDIDATES.items()
            if explicit in v[workload] or (p == "ascend" and explicit.startswith("yl-fengwu-910c-"))
        ]
        if explicit not in names or len(matches) != 1:
            raise RuntimeError("Unrecognized personal container: " + explicit)
        return matches[0]
    groups = [
        (p, next((n for n in v[workload] if n in names), None)) for p, v in CANDIDATES.items()
    ]
    matches = [(p, n) for p, n in groups if n]
    if len(matches) != 1:
        raise RuntimeError("Ambiguous/missing current container; set FENGWU_CONTAINER explicitly")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("train", "infer"))
    parser.add_argument("physical_device", type=int)
    args, extra = parser.parse_known_args()
    if args.physical_device < 0:
        parser.error("Device index must be nonnegative")
    from scripts.verify_release import verify

    print("[ReleaseIntegrity] " + json.dumps(verify()), flush=True)
    platform, container = select(args.workload)
    info = json.loads(subprocess.check_output(["docker", "inspect", container], text=True))[0]
    if not info["State"]["Running"]:
        raise RuntimeError(
            "Selected personal container is stopped; do not auto-start stale environments"
        )
    release = mapped(ROOT, info["Mounts"])
    workload_root = Path(release) / (
        "FengWu_train" if args.workload == "train" else "FengWu/networks"
    )
    env = runtime_environment(platform, args.workload, os.environ)
    env.update(
        FENGWU_PLATFORM=platform,
        FENGWU_DEVICE="0",
        FENGWU_FLAGGEMS=os.environ.get("FENGWU_FLAGGEMS", "on"),
        FENGWU_TIMING=os.environ.get("FENGWU_TIMING", "1"),
    )
    existing = dict(v.split("=", 1) for v in info["Config"]["Env"] if "=" in v)
    physical = str(args.physical_device)
    if platform == "mthreads":
        bound = existing.get("MUSA_VISIBLE_DEVICES", "7")
        if physical != bound:
            raise RuntimeError("MTT personal container is fixed to physical " + bound)
        # Inherit the creation-time MUSA visibility. It is not CUDA remapping.
    elif platform == "ascend":
        bound = existing.get("ASCEND_VISIBLE_DEVICES")
        if bound and bound not in ("all", "-1") and physical not in bound.split(","):
            raise RuntimeError("Chip does not match personal-container binding")
        env["ASCEND_RT_VISIBLE_DEVICES"] = physical if info["HostConfig"]["Privileged"] else "0"
        env["PYTORCH_NPU_ALLOC_CONF"] = os.environ.get(
            "PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True"
        )
    elif platform == "hcu":
        env["HIP_VISIBLE_DEVICES"] = physical
    else:
        env["CUDA_VISIBLE_DEVICES"] = physical
    # Compilation sockets/cache must not reside on CPFS or a public /tmp.
    cache = (
        "/root/yanglei_fengwu_hcu_infer_v1"
        if platform == "hcu" and args.workload == "infer"
        else "/root/yanglei_fengwu_unified_cache"
    )
    env.setdefault("TMPDIR", cache + "/tmp")
    env.setdefault("TRITON_CACHE_DIR", cache + "/triton")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", cache + "/inductor")
    python = "/opt/conda/bin/python3" if platform == "metax" else "python3"
    if args.workload == "train":
        env.setdefault(
            "FENGWU_CONFIG", str(workload_root / "config/platforms" / f"{platform}.yaml")
        )
        command = ["bash", "./run_train.sh", *extra]
    else:
        command = [python, "-u", "run_fengwu.py", *extra]
    host_root = Path(
        os.environ.get(
            "FENGWU_HOST_ENTRY_DIR",
            str(ROOT / ("FengWu_train" if args.workload == "train" else "FengWu/networks")),
        )
    )
    env = apply_defaults(platform, args.workload, env, host_root, workload_root)
    inner = (
        "mkdir -p "
        + shlex.quote(cache + "/tmp")
        + " "
        + shlex.quote(cache + "/triton")
        + " "
        + shlex.quote(cache + "/inductor")
        + "; "
    )
    if platform == "metax":
        inner += "export PATH=/opt/conda/bin:$PATH; "
    elif platform == "hcu":
        inner += "source /opt/dtk-26.04-DCC2602-0317/env.sh >/dev/null 2>&1 && export ROCM_PATH=/opt/dtk; "
    inner += "exec " + shlex.join(command)
    command = [
        "docker",
        "exec",
        "-w",
        str(workload_root),
        *[item for k, v in sorted(env.items()) for item in ("-e", f"{k}={v}")],
        container,
        "bash",
        "-c",
        inner,
    ]
    print(
        json.dumps(
            {
                "platform": platform,
                "container": container,
                "physical_device": physical,
                "workdir": str(workload_root),
                "source_release": str(ROOT),
                "command": shlex.join(command),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if os.environ.get("FENGWU_DRY_RUN") == "1":
        return
    if os.environ.get("FENGWU_BACKGROUND", "1") == "0":
        raise SystemExit(subprocess.call(command))
    log = Path(env["FENGWU_LOG"])
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as output:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"Started host PID={process.pid}; log={log}", flush=True)


if __name__ == "__main__":
    main()
