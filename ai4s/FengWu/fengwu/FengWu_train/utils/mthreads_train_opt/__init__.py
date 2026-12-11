"""Accepted MTT training package; frozen mathematical helpers remain byte-identical."""

import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

VERSION = "static_masks_rope_window_pyramid_accepted_20261018_v1"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _bindings(trainer):
    return (
        tuple(
            (k, tuple((n, id(p)) for n, p in m.named_parameters()), tuple(m.state_dict()))
            for k, m in trainer.model.items()
        ),
        tuple(
            (k, id(o), tuple(tuple(id(p) for p in group["params"]) for group in o.param_groups))
            for k, o in trainer.optimizer.items()
        ),
    )


def _admit(trainer, runtime, fg, args, contract):
    import flag_gems
    import torch
    import yaml

    root = Path(__file__).resolve().parents[2]
    if args.world_size != 1 or args.seed != 0:
        raise RuntimeError("Only qualified single-device seed0 training is admitted")
    if (
        fg.get("state") != "enabled"
        or fg.get("platform") != "mthreads"
        or fg.get("vendor") != "mthreads"
    ):
        raise RuntimeError("Actual MUSA FlagGems-on training is required")
    if sorted(fg.get("unused", [])) != sorted(contract["unused"]):
        raise RuntimeError("Training FG exclusions changed")
    if {n: importlib.metadata.version(n) for n in contract["packages"]} != contract["packages"]:
        raise RuntimeError("Qualified package versions changed")
    if not torch.backends.mudnn.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError("Original MUSA native TF32 on/highest policy changed")
    if torch.is_autocast_enabled("musa") or trainer.extra_params.get("enabled_amp", False):
        raise RuntimeError("Requires FP32 parameters/inputs and AMP off")
    if torch.musa.device_count() != 1:
        raise RuntimeError("Exactly one physical GPU must be visible")
    for name, digest in contract["formal_sources"].items():
        if _sha(root / name) != digest:
            raise RuntimeError("Qualified formal source changed: " + name)
    for name, digest in contract["helper_sources"].items():
        if _sha(Path(__file__).parent / name) != digest:
            raise RuntimeError("Qualified helper changed: " + name)
    fg_root = Path(flag_gems.__file__).resolve().parent
    files = {
        str(p.relative_to(fg_root)): _sha(p)
        for p in sorted(fg_root.rglob("*"))
        if p.is_file()
        and p.suffix in (".py", ".json", ".yaml", ".yml")
        and "__pycache__" not in p.parts
    }
    if (
        len(files) != contract["fg_files"]
        or hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        != contract["fg_digest"]
    ):
        raise RuntimeError("Installed FlagGems source fingerprint changed")
    expected = yaml.safe_load((root / "config/platforms/mthreads.yaml").read_text())
    current = copy.deepcopy({k: v for k, v in args.cfg_params.items() if k != "logger"})
    current["model"]["params"].pop("constants_len", None)
    for schedule in expected["model"]["params"]["lr_scheduler"].values():
        if schedule.get("by_step"):
            for name in schedule:
                if "epochs" in name:
                    schedule[name] *= 6
    limit = current["trainer"]["max_epoch"]
    save = current["model"]["params"]["extra_params"]["whether_save_checkpoint"]
    if type(limit) is not int or not 1 <= limit <= 400 or type(save) is not bool:
        raise RuntimeError("Unexpected epoch limit/checkpoint switch")
    expected["trainer"]["max_epoch"] = limit
    expected["model"]["params"]["extra_params"]["whether_save_checkpoint"] = save
    if current != expected:
        raise RuntimeError("Model/data/optimizer/scheduler/DataLoader contract changed")
    if set(trainer.model) != {"lgunet_all"}:
        raise RuntimeError("Expected pure LGUnet_all submodel")
    model = trainer.model["lgunet_all"]
    params = list(model.parameters())
    if type(model).__name__ != "LGUnet_all" or type(model).__module__ != "networks.LGUnet_all":
        raise RuntimeError("Wrapped/distributed models not admitted")
    if (
        not params
        or any(p.dtype != torch.float32 or p.device != params[0].device for p in params)
        or params[0].device.type != "musa"
    ):
        raise RuntimeError("Original single-MUSA FP32 parameters required")
    return model


class Session:
    def __init__(self, trainer, model, contract):
        self.trainer, self.model, self.contract = trainer, model, contract
        self.binding = _bindings(trainer)
        self.closed = False
        from . import train_pyramid_layout, train_rope, train_static_masks, train_window

        keep = "enc.enc_list.0.layers.0.blocks.1."
        try:
            self.rope = train_rope.install(model)
            self.window = train_window.install(model, keep_original_prefix=keep)
            self.mask = train_static_masks.install(
                model, keep_original_prefix=keep, add_layout="flat1d"
            )
            self.pyramid = train_pyramid_layout.install(model)
            if _bindings(trainer) != self.binding:
                raise RuntimeError("Parameter/optimizer/state_dict binding changed")
        except BaseException:
            self.close()
            raise

    def metadata(self):
        from . import train_pyramid_layout, train_static_masks

        return {
            "state": "enabled",
            "version": VERSION,
            "acceptance": self.contract["acceptance"],
            "first_order_training_only": True,
            "AMP": False,
            "new_compile": False,
            "project_operators_part_of_merged_FlagGems": True,
            "changed_attention_count": len(self.rope["modules"]),
            "retained_original": self.window["retained_original"],
            "mask_cache": train_static_masks.cache_report(self.model),
            "pyramid_launch_API_returns": train_pyramid_layout.HITS.copy(),
            "parameter_optimizer_state_dict_bindings_unchanged": _bindings(self.trainer)
            == self.binding,
        }

    def close(self):
        if self.closed:
            return
        from . import train_pyramid_layout, train_rope, train_static_masks, train_window

        train_pyramid_layout.uninstall(self.model)
        train_static_masks.uninstall(self.model)
        train_window.uninstall(self.model)
        train_rope.uninstall(self.model)
        if _bindings(self.trainer) != self.binding:
            raise RuntimeError("Bindings changed during optimization")
        self.closed = True


def maybe_enable(trainer, runtime, fg, args, logger):
    mode = os.environ.get("FENGWU_MTHREADS_TRAIN_OPT", "auto").lower()
    if mode not in ("auto", "on", "off", "0", "1"):
        raise ValueError("FENGWU_MTHREADS_TRAIN_OPT must be auto/on/off")
    if mode in ("off", "0") or runtime.platform != "mthreads":
        logger.info("[MThreadsTrainOpt] disabled mode=%s platform=%s", mode, runtime.platform)
        return None
    contract = json.loads(Path(__file__).with_name("contract.json").read_text())
    try:
        model = _admit(trainer, runtime, fg, args, contract)
    except Exception as error:
        logger.info("[MThreadsTrainOpt] skipped: %s", error)
        if mode in ("on", "1"):
            raise
        return None
    session = Session(trainer, model, contract)
    logger.info("[MThreadsTrainOpt] %s", json.dumps(session.metadata(), ensure_ascii=False))
    return session
