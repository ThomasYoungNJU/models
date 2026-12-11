"""Accepted PPU training path, with original cold step and full state rollback."""

import copy
import hashlib
import importlib.metadata
import json
import os
import sys
import types
from pathlib import Path

VERSION = "RN_original_V_static_window_pyramid_refwarm_accepted_20261018_v1"
KEEP = "enc.enc_list.0."


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, data):
    p = Path(p)
    temporary = p.with_name(p.name + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(p)


def record_process(args, runtime):
    if runtime.platform != "thead":
        return
    import torch

    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    write(
        Path(args.run_dir) / "thead_train_process.json",
        {
            "pid": os.getpid(),
            "pgid": os.getpgid(0),
            "birth": Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
            "argv": sys.argv,
            "device_count": torch.cuda.device_count(),
            "uuid": str(p.uuid),
            "pci_bus_id": p.pci_bus_id,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    )


def paired(attention, qkv):
    from . import train_rope_rn as rope

    coefficients, scale = rope._tensors(attention, qkv)
    return rope.PairedRoPE.apply(qkv, *coefficients, scale)


def _admit(trainer, runtime, fg, args, contract):
    import flag_gems
    import torch
    import yaml

    from . import state

    root = Path(__file__).resolve().parents[2]
    if args.world_size != 1 or args.seed != 0 or args.resume or args.deterministic:
        raise RuntimeError(
            "Qualified only for single-device seed0 fresh training, without deterministic-algorithm override; resume uses original path"
        )
    if (
        fg.get("state") != "enabled"
        or fg.get("platform") != "thead"
        or fg.get("vendor") != "thead"
        or sorted(fg.get("unused", [])) != sorted(contract["unused"])
    ):
        raise RuntimeError("Original PPU FG-on/eight-exclusion policy required")
    if {n: importlib.metadata.version(n) for n in contract["packages"]} != contract["packages"]:
        raise RuntimeError("Qualified packages changed")
    if (
        not torch.backends.cuda.matmul.allow_tf32
        or not torch.backends.cudnn.allow_tf32
        or torch.get_float32_matmul_precision() != "high"
        or torch.backends.cudnn.benchmark
        or torch.backends.cudnn.deterministic
    ):
        raise RuntimeError("Original PPU native TF32/high and algorithm policy changed")
    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() != "PPU-ZW810E"
        or torch.is_autocast_enabled("cuda")
        or trainer.extra_params.get("enabled_amp", False)
    ):
        raise RuntimeError("One real PPU, FP32 and AMP off required")
    for name, digest in contract["formal_sources"].items():
        if sha(root / name) != digest:
            raise RuntimeError("Qualified formal source changed: " + name)
    for name, digest in contract["helper_sources"].items():
        if sha(Path(__file__).parent / name) != digest:
            raise RuntimeError("Qualified helper changed: " + name)
    fgroot = Path(flag_gems.__file__).resolve().parent
    files = {
        str(p.relative_to(fgroot)): sha(p)
        for p in sorted(fgroot.rglob("*"))
        if p.is_file()
        and p.suffix in (".py", ".json", ".yaml", ".yml")
        and "__pycache__" not in p.parts
    }
    if (
        len(files) != contract["fg_files"]
        or hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        != contract["fg_digest"]
    ):
        raise RuntimeError("Installed FlagGems source changed")
    expected = yaml.safe_load((root / "config/platforms/thead.yaml").read_text())
    current = copy.deepcopy({k: v for k, v in args.cfg_params.items() if k != "logger"})
    current["model"]["params"].pop("constants_len", None)
    for schedule in expected["model"]["params"]["lr_scheduler"].values():
        if schedule.get("by_step"):
            for name in schedule:
                if "epochs" in name:
                    schedule[name] *= 6
    limit = current["trainer"]["max_epoch"]
    checkpoint = current["model"]["params"]["extra_params"]["whether_save_checkpoint"]
    if type(limit) is not int or not 1 <= limit <= 400 or type(checkpoint) is not bool:
        raise RuntimeError("Unexpected execution limit/checkpoint option")
    expected["trainer"]["max_epoch"] = limit
    expected["model"]["params"]["extra_params"]["whether_save_checkpoint"] = checkpoint
    if current != expected:
        raise RuntimeError("Model/data/scheduler/optimizer/DataLoader contract changed")
    if set(trainer.model) != {"lgunet_all"}:
        raise RuntimeError("Expected pure LGUnet_all")
    model = trainer.model["lgunet_all"]
    params = list(model.parameters())
    if type(model).__name__ != "LGUnet_all" or type(model).__module__ != "networks.LGUnet_all":
        raise RuntimeError("Wrapped/distributed model not admitted")
    if (
        not params
        or any(
            p.dtype != torch.float32 or p.device != params[0].device or p.grad is not None
            for p in params
        )
        or params[0].device.type != "cuda"
    ):
        raise RuntimeError("Original fresh single-PPU FP32 parameters required")
    if trainer.max_logvar is not model.max_logvar or trainer.min_logvar is not model.min_logvar:
        raise RuntimeError("Loss-parameter alias changed")
    if (
        any(type(o) is not torch.optim.AdamW or o.state for o in trainer.optimizer.values())
        or trainer.begin_epoch != 0
    ):
        raise RuntimeError("Initial empty AdamW state required; resume is not qualified")
    return model, state._binding_snapshot(trainer)


class Session:
    def __init__(self, trainer, model, binding, args, logger, contract):
        from . import state

        self.trainer, self.model, self.binding, self.args, self.logger, self.contract = (
            trainer,
            model,
            binding,
            args,
            logger,
            contract,
        )
        self.original_step = trainer.train_one_step
        self.original_test = trainer.test_one_step
        self.plain = state.plain(model)
        self.pending = True
        self.closed = False
        self.installed = False
        self.calls = 0
        self.validation_calls = 0
        self.training_prefix = []
        self.validation_prefix = []
        self.installation = {}
        self.cold = None

        def step(owner, batch, index):
            if self.pending:
                if index != 0:
                    raise RuntimeError("Cold qualification must precede first useful step")
                from . import cold_start

                self.cold = cold_start.run(owner, batch, self.original_step, Path(args.run_dir))
                write(Path(args.run_dir) / "thead_train_opt_cold_start.json", self.cold)
                if self.cold["status"] != "passed_original_warmup_complete_state_rollback":
                    raise RuntimeError("Original cold step/rollback failed")
                self.install()
                self.pending = False
                logger.info(
                    "[TheadTrainOpt] enabled after original cold step/full rollback: %.6fs; extra useful updates=0",
                    self.cold["wall_s"],
                )
            value = self.original_step(batch, index)
            self.calls += 1
            if len(self.training_prefix) < 12:
                self.training_prefix.append(
                    {
                        "loss": copy.deepcopy(value),
                        "timing": copy.deepcopy(getattr(owner, "last_step_timing", None)),
                    }
                )
            return value

        def test(owner, batch):
            value = self.original_test(batch)
            self.validation_calls += 1
            if len(self.validation_prefix) < 4:
                self.validation_prefix.append(copy.deepcopy(value))
            return value

        trainer.train_one_step = types.MethodType(step, trainer)
        trainer.test_one_step = types.MethodType(test, trainer)

    def install(self):
        from . import (
            state,
        )
        from . import (
            train_pyramid_layout as pyramid,
        )
        from . import (
            train_rope_rn as rope,
        )
        from . import (
            train_static_rope as mask,
        )
        from . import (
            train_window as window,
        )

        try:
            for _, a in self.model.named_modules():
                if type(a).__name__ == "SD_attn":
                    rope._attention_source(a)
            self.installation["window"] = window.install(self.model, keep_original_prefix=KEEP)
            self.installation["mask_rope"] = mask.install(
                self.model,
                keep_original_prefix=KEEP,
                add_layout="flat1d",
                rope_run=paired,
                rope_observed=rope._has_observers,
            )
            self.installation["pyramid"] = pyramid.install(self.model)
            if state._binding_snapshot(self.trainer) != self.binding:
                raise RuntimeError("Bindings changed during installation")
            self.installed = True
        except BaseException:
            pyramid.uninstall(self.model)
            mask.uninstall(self.model)
            window.uninstall(self.model)
            state.restore(self.plain)
            raise

    def metadata(self):
        from . import state
        from . import train_pyramid_layout as pyramid
        from . import train_static_rope as mask

        cache = (
            mask.cache_report(self.model)
            if hasattr(self.model, "_train_mask_layout_state")
            else {"state": "not_installed_yet"}
        )
        return {
            "state": "armed_for_reference_cold_start" if self.pending else "enabled",
            "version": VERSION,
            "useful_training_steps": self.calls,
            "validation_steps": self.validation_calls,
            "training_prefix": self.training_prefix,
            "validation_prefix": self.validation_prefix,
            "prefix_note": "Only already-returned Python loss scalars/timing metadata; bounded first12 train/first4 val; no tensors or extra synchronization",
            "cold_start_wall_s": None if self.cold is None else self.cold["wall_s"],
            "original_cold_step_rolled_back": self.cold is not None,
            "initial_only": True,
            "resume_qualified": False,
            "AMP": False,
            "new_compile": False,
            "project_operators_part_of_FlagGems": True,
            "installation": self.installation,
            "mask_cache": cache,
            "pyramid_launch_API_returns": pyramid.HITS.copy(),
            "bindings_unchanged": state._binding_snapshot(self.trainer) == self.binding,
        }

    def close(self):
        if self.closed:
            return
        from . import (
            state,
        )
        from . import (
            train_pyramid_layout as pyramid,
        )
        from . import (
            train_static_rope as mask,
        )
        from . import (
            train_window as window,
        )

        metadata = self.metadata()
        pyramid.uninstall(self.model)
        mask.uninstall(self.model)
        window.uninstall(self.model)
        state.restore(self.plain)
        self.trainer.train_one_step = self.original_step
        self.trainer.test_one_step = self.original_test
        if state._binding_snapshot(self.trainer) != self.binding:
            raise RuntimeError("Bindings changed during optimized training")
        metadata["uninstalled"] = True
        metadata["original_train_one_step_restored"] = True
        write(Path(self.args.run_dir) / "thead_train_opt_result.json", metadata)
        self.logger.info("[TheadTrainOpt] completed: %s", json.dumps(metadata, ensure_ascii=False))
        self.closed = True


def maybe_enable(trainer, runtime, fg, args, logger):
    mode = os.environ.get("FENGWU_THEAD_TRAIN_OPT", "auto").lower()
    if mode not in ("auto", "on", "off", "0", "1"):
        raise ValueError("FENGWU_THEAD_TRAIN_OPT must be auto/on/off")
    if mode in ("off", "0") or runtime.platform != "thead":
        logger.info("[TheadTrainOpt] disabled mode=%s platform=%s", mode, runtime.platform)
        return None
    contract = json.loads(Path(__file__).with_name("contract.json").read_text())
    try:
        model, binding = _admit(trainer, runtime, fg, args, contract)
    except Exception as error:
        logger.info("[TheadTrainOpt] skipped: %s", error)
        if mode in ("on", "1"):
            raise
        return None
    session = Session(trainer, model, binding, args, logger, contract)
    logger.info("[TheadTrainOpt] %s", json.dumps(session.metadata(), ensure_ascii=False))
    return session
