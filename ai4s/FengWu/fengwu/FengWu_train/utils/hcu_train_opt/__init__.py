"""HCU training admission and lifecycle, separate from qualified FG mathematics.

Single fresh seed0 FP32 training only. No implicit precision change, graph
compilation, cold optimizer update, state_dict wrapper or reference data load.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = Path(__file__).with_name("contract.json")
VERSION = "hcu_gfx938_serial_FP32_layout_exact_matrix_v1_20261020"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sources():
    """CPU-only source guard, also used by release regression tests."""
    contract = json.loads(CONTRACT.read_text(encoding="utf8"))
    for relative, expected in contract["source_SHA256"].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError("Unqualified HCU training source: " + relative)
    return contract


def bindings(trainer):
    return (
        tuple(
            (
                key,
                tuple((name, id(parameter)) for name, parameter in model.named_parameters()),
                tuple(model.state_dict()),
            )
            for key, model in trainer.model.items()
        ),
        tuple(
            (
                key,
                id(optimizer),
                tuple(
                    tuple(id(parameter) for parameter in group["params"])
                    for group in optimizer.param_groups
                ),
            )
            for key, optimizer in trainer.optimizer.items()
        ),
    )


def admit(trainer, runtime, fg, args, contract):
    import torch
    import triton
    import yaml

    required = contract["runtime"]
    if args.world_size != 1 or args.seed != 0 or args.resume or args.deterministic:
        raise RuntimeError(
            "Only fresh single-device seed0 training without deterministic override is qualified"
        )
    if (
        fg.get("state") != "enabled"
        or fg.get("platform") != "hcu"
        or fg.get("vendor") != "hygon"
        or sorted(fg.get("unused", [])) != sorted(contract["unused"])
    ):
        raise RuntimeError("Keep actual HCU FG-on and the original eight exclusions")
    if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
        raise RuntimeError(
            "Exactly the explicitly selected physical HCU must be visible as logical0"
        )
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith(required["architecture"]):
        raise RuntimeError("Only qualified gfx938 is supported; old gfx936 is not migrated")
    if (
        str(torch.__version__).split("+")[0] != required["torch"]
        or str(torch.version.hip) != required["hip"]
        or str(triton.__version__) != required["triton"]
        or importlib.metadata.version("flag_gems") != required["flag_gems"]
    ):
        raise RuntimeError("Qualified Torch/HIP/Triton/vendor-FG versions changed")
    if (
        torch.backends.cuda.matmul.allow_tf32
        or not torch.backends.cudnn.allow_tf32
        or torch.get_float32_matmul_precision() != "highest"
        or torch.is_autocast_enabled("cuda")
        or torch.is_autocast_enabled("cpu")
        or trainer.extra_params.get("enabled_amp", False)
    ):
        raise RuntimeError("Keep original native precision, FP32 and AMP off")
    if os.environ.get("FENGWU_GEMS_TF32", "on").lower() != "on":
        raise RuntimeError(
            "Keep the existing qualified FG precision switch, or disable the project optimization explicitly"
        )
    expected = yaml.safe_load((ROOT / "FengWu_train/config/platforms/hcu.yaml").read_text())
    current = copy.deepcopy(
        {key: value for key, value in args.cfg_params.items() if key != "logger"}
    )
    current["model"]["params"].pop("constants_len", None)
    for schedule in expected["model"]["params"]["lr_scheduler"].values():
        if schedule.get("by_step"):
            for name in schedule:
                if "epochs" in name:
                    schedule[name] *= 6
    epochs = current["trainer"]["max_epoch"]
    save = current["model"]["params"]["extra_params"]["whether_save_checkpoint"]
    if type(epochs) is not int or not 1 <= epochs <= 400 or type(save) is not bool:
        raise RuntimeError("Unexpected execution limit/checkpoint-write switch")
    expected["trainer"]["max_epoch"] = epochs
    expected["model"]["params"]["extra_params"]["whether_save_checkpoint"] = save
    if current != expected:
        raise RuntimeError("Model/data/optimizer/400epoch scheduler/DataLoader contract changed")
    if set(trainer.model) != {"lgunet_all"}:
        raise RuntimeError("Expected the pure original LGUnet_all submodel")
    model = trainer.model["lgunet_all"]
    parameters = list(model.parameters())
    if (
        type(model).__name__ != "LGUnet_all"
        or type(model).__module__ != "networks.LGUnet_all"
        or not parameters
        or any(
            parameter.dtype != torch.float32
            or parameter.device != parameters[0].device
            or parameter.grad is not None
            for parameter in parameters
        )
    ):
        raise RuntimeError("Original fresh single-device FP32 parameters required")
    if (
        trainer.max_logvar is not model.max_logvar
        or trainer.min_logvar is not model.min_logvar
        or trainer.begin_epoch != 0
        or any(
            type(optimizer) is not torch.optim.AdamW or optimizer.state
            for optimizer in trainer.optimizer.values()
        )
    ):
        raise RuntimeError(
            "Original loss aliases and empty fresh AdamW state required; resume not qualified"
        )
    from fengwu_gems.training.hcu import rope

    rope._runtime_contract(parameters[0].device)
    return model


class Session:
    def __init__(self, trainer, model, args, logger, contract):
        self.trainer, self.model, self.args, self.logger, self.contract = (
            trainer,
            model,
            args,
            logger,
            contract,
        )
        self.before = bindings(trainer)
        self.installed = self.closed = False
        self.details = {}
        self.restore_helpers = None
        original = model.train
        had_train = "train" in model.__dict__
        previous = model.__dict__.get("train")

        def restore_train():
            if had_train:
                model.train = previous
            elif "train" in model.__dict__:
                del model.train

        def train(owner, mode=True):
            value = original(mode)
            if mode and not self.installed:
                from fengwu_gems.training.hcu import install

                self.details, self.restore_helpers = install(trainer)
                self.installed = True
                restore_train()
                if bindings(trainer) != self.before:
                    raise RuntimeError(
                        "Parameter/optimizer/state_dict bindings changed during installation"
                    )
                logger.info("[HCUTrainOpt] %s", json.dumps(self.metadata(), ensure_ascii=False))
            return value

        self.restore_train = restore_train
        model.train = types.MethodType(train, model)

    def metadata(self):
        return {
            "state": "enabled" if self.installed else "armed_after_original_train",
            "version": VERSION,
            "acceptance": self.contract["acceptance"],
            "FP32": True,
            "AMP": False,
            "new_compile": False,
            "new_multistream": False,
            "first_order_training_only": True,
            "resume_qualified": False,
            "project_operators_part_of_merged_FlagGems": True,
            "vendor_BLAS_is_not_FG": True,
            "installation": self.details,
            "parameter_optimizer_state_dict_bindings_unchanged": bindings(self.trainer)
            == self.before,
        }

    def close(self):
        if self.closed:
            return
        metadata = self.metadata()
        self.restore_train()
        if self.restore_helpers is not None:
            self.restore_helpers()
        if bindings(self.trainer) != self.before:
            raise RuntimeError("Bindings changed while HCU training optimization was active")
        metadata["uninstalled"] = True
        target = Path(self.args.run_dir) / "hcu_training_optimization.json"
        temporary = target.with_suffix(".partial")
        temporary.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf8",
        )
        temporary.replace(target)
        self.logger.info("[HCUTrainOpt] completed: %s", json.dumps(metadata, ensure_ascii=False))
        self.closed = True


def maybe_enable(trainer, runtime, fg, args, logger):
    mode = os.environ.get("FENGWU_HCU_TRAIN_OPT", "auto").lower()
    if mode not in ("auto", "on", "off", "0", "1"):
        raise ValueError("FENGWU_HCU_TRAIN_OPT must be auto/on/off")
    if runtime.platform != "hcu" or mode in ("off", "0"):
        logger.info("[HCUTrainOpt] disabled mode=%s platform=%s", mode, runtime.platform)
        return None
    try:
        contract = verify_sources()
        model = admit(trainer, runtime, fg, args, contract)
    except Exception as error:
        logger.info("[HCUTrainOpt] skipped: %s", error)
        if mode in ("on", "1"):
            raise
        return None
    session = Session(trainer, model, args, logger, contract)
    logger.info("[HCUTrainOpt] %s", json.dumps(session.metadata(), ensure_ascii=False))
    return session
