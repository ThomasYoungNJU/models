"""User-accepted RN RoPE and unchanged-FG loss-layout training optimization.

No inference/TF32x3 integration. Qualified mathematical helper bytes are kept
verbatim; this wrapper supplies current admission, lifecycle and human consent.
"""

import copy
import hashlib
import importlib.metadata
import json
import os
import types
from pathlib import Path

VERSION = "rn_original_v_and_FG_loss_views_accepted_20261018_v1"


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
    if fg.get("state") != "enabled" or fg.get("platform") != "metax" or fg.get("vendor") != "metax":
        raise RuntimeError("Actual MetaX FlagGems-on training is required")
    if sorted(fg.get("unused", [])) != sorted(contract["unused"]):
        raise RuntimeError("Training FG exclusions changed")
    if {n: importlib.metadata.version(n) for n in contract["packages"]} != contract["packages"]:
        raise RuntimeError("Qualified package versions changed")
    if (
        not torch.backends.cuda.matmul.allow_tf32
        or not torch.backends.cudnn.allow_tf32
        or torch.get_float32_matmul_precision() != "high"
    ):
        raise RuntimeError("Original native TF32 on/on/high policy changed")
    if (
        torch.is_autocast_enabled("cuda")
        or torch.is_autocast_enabled("cpu")
        or trainer.extra_params.get("enabled_amp", False)
    ):
        raise RuntimeError("Requires FP32 parameters/inputs and AMP off")
    if torch.cuda.device_count() != 1:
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
        for p in sorted(fg_root.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    if (
        len(files) != contract["fg_files"]
        or hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        != contract["fg_digest"]
    ):
        raise RuntimeError("Installed FlagGems source fingerprint changed")
    expected = yaml.safe_load((root / "config/platforms/metax.yaml").read_text())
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
        raise RuntimeError("Unexpected epoch limit or checkpoint-write switch")
    expected["trainer"]["max_epoch"] = limit
    expected["model"]["params"]["extra_params"]["whether_save_checkpoint"] = save
    if current != expected:
        raise RuntimeError("Model/data/optimizer/scheduler/DataLoader contract changed")
    if set(trainer.model) != {"lgunet_all"}:
        raise RuntimeError("Expected the qualified pure LGUnet_all model")
    model = trainer.model["lgunet_all"]
    params = list(model.parameters())
    if type(model).__name__ != "LGUnet_all" or type(model).__module__ != "networks.LGUnet_all":
        raise RuntimeError("Wrapped/distributed models not admitted")
    if (
        not params
        or any(p.dtype != torch.float32 or p.device != params[0].device for p in params)
        or params[0].device.type != "cuda"
    ):
        raise RuntimeError("Single-device original FP32 parameters required")
    from . import rope

    rope._runtime_contract(params[0].device)
    return model


def after_original_train(model, installer):
    """One-shot lifecycle adapter; no early train/loader/RNG/parameter change."""
    original = model.train
    had = "train" in model.__dict__
    prior = model.__dict__.get("train")
    state = {"installed": False, "original_train_called_first": False}

    def restore():
        if had:
            model.train = prior
        elif "train" in model.__dict__:
            del model.train

    def train(this, mode=True):
        value = original(mode)
        state["original_train_called_first"] = True
        if mode and not state["installed"]:
            if not this.training:
                raise RuntimeError("Original train(True) did not enter training mode")
            installer()
            state["installed"] = True
            restore()
        return value

    model.train = types.MethodType(train, model)
    return state, restore


class Session:
    def __init__(self, trainer, model, contract, logger):
        self.trainer, self.model, self.contract, self.logger = trainer, model, contract, logger
        self.binding = _bindings(trainer)
        self.installed = False
        self.closed = False
        self.rope_metadata = None
        from . import flat_loss, rope

        self.restore_loss, self.loss_metadata = flat_loss.install(trainer)
        try:

            def install():
                self.rope_metadata = rope.install(model, keep_original_prefix="enc.enc_list.0.")
                self.installed = True
                if _bindings(trainer) != self.binding:
                    raise RuntimeError("Parameter/optimizer/state_dict binding changed")
                logger.info("[MetaXTrainOpt] %s", json.dumps(self.metadata(), ensure_ascii=False))

            self.lifecycle, self.restore_train = after_original_train(model, install)
        except BaseException:
            self.restore_loss()
            raise

    def metadata(self):
        raw = self.rope_metadata or {}
        return {
            "state": "enabled" if self.installed else "armed_after_original_train",
            "version": VERSION,
            "human_accepted_current_result": True,
            "acceptance": self.contract["acceptance"],
            "first_order_training_only": True,
            "TF32x3": False,
            "new_compile": False,
            "project_operators_part_of_merged_FlagGems": True,
            "loss_only_2D_views": self.loss_metadata,
            "changed_attention_count": len(raw.get("changed", [])),
            "retained_original": raw.get("retained_original", []),
            "parameter_optimizer_state_dict_bindings_unchanged": _bindings(self.trainer)
            == self.binding,
        }

    def close(self):
        if self.closed:
            return
        from . import rope

        self.restore_train()
        try:
            if self.installed:
                rope.uninstall(self.model)
        finally:
            self.restore_loss()
        if _bindings(self.trainer) != self.binding:
            raise RuntimeError("Bindings changed while optimization was active")
        self.closed = True


def maybe_enable(trainer, runtime, fg, args, logger):
    mode = os.environ.get("FENGWU_METAX_TRAIN_OPT", "auto").lower()
    if mode not in ("auto", "on", "off", "0", "1"):
        raise ValueError("FENGWU_METAX_TRAIN_OPT must be auto/on/off")
    if mode in ("off", "0") or runtime.platform != "metax":
        logger.info("[MetaXTrainOpt] disabled mode=%s platform=%s", mode, runtime.platform)
        return None
    contract = json.loads(Path(__file__).with_name("contract.json").read_text())
    try:
        model = _admit(trainer, runtime, fg, args, contract)
    except Exception as error:
        logger.info("[MetaXTrainOpt] skipped: %s", error)
        if mode in ("on", "1"):
            raise
        return None
    session = Session(trainer, model, contract, logger)
    logger.info("[MetaXTrainOpt] %s", json.dumps(session.metadata(), ensure_ascii=False))
    return session
