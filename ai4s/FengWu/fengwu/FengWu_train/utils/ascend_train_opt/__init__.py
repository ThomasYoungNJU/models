"""User-accepted Huawei training optimization, isolated from inference and DDP.

The two mathematical helpers retain their qualified research bytes verbatim.
This wrapper owns deployment admission and reports the later human acceptance;
the frozen research gate files and their negative results are not rewritten.
"""

import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

VERSION = "static_complete_rope_accepted_20261017_v1"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bindings(instance):
    return (
        tuple(
            (k, tuple(id(p) for p in m.parameters()), tuple(m.state_dict()))
            for k, m in instance.model.items()
        ),
        tuple(
            (k, id(o), tuple(tuple(id(p) for p in g["params"]) for g in o.param_groups))
            for k, o in instance.optimizer.items()
        ),
    )


def _admit(instance, runtime, fg, args, contract):
    import flag_gems
    import torch
    import yaml

    root = Path(__file__).resolve().parents[2]
    if args.world_size != 1 or args.seed != 0:
        raise RuntimeError("Only the qualified single-Chip, seed0 run is admitted")
    if fg.get("state") != "enabled" or fg.get("platform") != "ascend":
        raise RuntimeError("The original training FlagGems path must be enabled")
    if sorted(fg.get("unused", [])) != sorted(contract["unused"]):
        raise RuntimeError("Original training FlagGems exclusion policy changed")
    actual = {n: importlib.metadata.version(n) for n in contract["packages"]}
    if actual != contract["packages"]:
        raise RuntimeError("Qualified package versions changed: " + str(actual))
    if (
        torch.npu.matmul.allow_hf32
        or not torch.npu.conv.allow_hf32
        or torch.get_float32_matmul_precision() != "highest"
        or torch.is_autocast_enabled("npu")
    ):
        raise RuntimeError("Requires original matmul HF32 off / conv HF32 on / AMP off")
    for name, expected in contract["formal_sources"].items():
        if _sha(root / name) != expected:
            raise RuntimeError("Qualified formal source changed: " + name)
    for name, expected in contract["helper_sources"].items():
        if _sha(Path(__file__).parent / name) != expected:
            raise RuntimeError("Qualified optimization helper changed: " + name)
    fg_root = Path(flag_gems.__file__).resolve().parent
    files = {
        str(p.relative_to(fg_root)): _sha(p)
        for p in sorted(fg_root.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if len(files) != contract["fg_files"] or digest != contract["fg_digest"]:
        raise RuntimeError("Installed FlagGems source contract changed")

    expected = yaml.safe_load((root / "config/platforms/ascend.yaml").read_text())
    current = copy.deepcopy({k: v for k, v in args.cfg_params.items() if k != "logger"})
    current["model"]["params"].pop("constants_len", None)
    # train.py scales the 400-epoch scheduler by the six actual batches, before
    # this integration point. Never replace it with a two-epoch scheduler.
    for scheduler in expected["model"]["params"]["lr_scheduler"].values():
        if scheduler.get("by_step"):
            for key in scheduler:
                if "epochs" in key:
                    scheduler[key] *= 6
    limit = current["trainer"]["max_epoch"]
    save = current["model"]["params"]["extra_params"]["whether_save_checkpoint"]
    if type(limit) is not int or not 1 <= limit <= 400 or type(save) is not bool:
        raise RuntimeError("Unexpected execution/checkpoint-write setting")
    # Only an explicit independent short config may change these two fields.
    expected["trainer"]["max_epoch"] = limit
    expected["model"]["params"]["extra_params"]["whether_save_checkpoint"] = save
    if current != expected:
        raise RuntimeError("Model, optimizer, scheduler, data or DataLoader contract changed")
    if set(instance.model) != {"lgunet_all"}:
        raise RuntimeError("Expected the qualified pure LGUnet_all submodel")
    model = instance.model["lgunet_all"]
    if type(model).__name__ != "LGUnet_all":
        raise RuntimeError("Wrapped/distributed model is outside this contract")
    params = list(model.parameters())
    if (
        not params
        or any(p.dtype != torch.float32 or p.device != params[0].device for p in params)
        or params[0].device.type != "npu"
    ):
        raise RuntimeError("Expected single-NPU FP32 parameters")
    return model


class Session:
    def __init__(self, handle, contract):
        self.handle, self.contract = handle, contract

    def metadata(self):
        raw = self.handle.metadata()
        return {
            "state": "enabled",
            "version": VERSION,
            "acceptance": self.contract["acceptance"],
            "first_order_training_only": True,
            "native_FA": False,
            "project_operators_part_of_merged_FlagGems": True,
            "static_hits": raw["static"]["hits"],
            "cached_mask_bytes": raw["static"]["cached_mask_bytes"],
            "project_rope_hits": raw["project_rope"]["hits"],
            "parameters_optimizer_state_dict_unchanged": True,
        }


def maybe_enable(instance, runtime, fg, args, logger):
    mode = os.environ.get("FENGWU_ASCEND_TRAIN_OPT", "auto").lower()
    if mode not in ("auto", "on", "off", "0", "1"):
        raise ValueError("FENGWU_ASCEND_TRAIN_OPT must be auto/on/off")
    if mode in ("off", "0") or runtime.platform != "ascend":
        logger.info("[AscendTrainOpt] disabled mode=%s platform=%s", mode, runtime.platform)
        return None
    contract = json.loads(Path(__file__).with_name("contract.json").read_text())
    try:
        model = _admit(instance, runtime, fg, args, contract)
    except Exception as error:
        logger.info("[AscendTrainOpt] skipped: %s", error)
        if mode in ("on", "1"):
            raise
        return None
    # An installation error is not an admission skip: do not hide partial work.
    before = _bindings(instance)
    from .ascend_static_rope_complete import install

    handle = install(model)
    if _bindings(instance) != before:
        handle.uninstall()
        raise RuntimeError("Optimization changed optimizer/parameter/checkpoint bindings")
    session = Session(handle, contract)
    logger.info("[AscendTrainOpt] %s", json.dumps(session.metadata(), ensure_ascii=False))
    return session
