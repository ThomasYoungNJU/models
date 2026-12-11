"""One lifecycle interface for the four accepted, intentionally different paths."""

from __future__ import annotations

import importlib
import json

_BACKENDS = frozenset(("ascend", "metax", "mthreads", "thead", "hcu"))


class TrainingSession:
    def __init__(self, session, logger):
        self.session, self.logger = session, logger

    def close(self):
        if self.session is None:
            return
        try:
            self.logger.info(
                "[ProjectFlagGems] %s", json.dumps(self.session.metadata(), ensure_ascii=False)
            )
        finally:
            close = getattr(self.session, "close", None)
            if close is not None:
                close()
            else:
                # Huawei's accepted wrapper exposes the reversible static handle.
                self.session.handle.uninstall()


def training(instance, runtime, flaggems, args, logger):
    from .compute_time import configure_training_accounting

    scope = configure_training_accounting(args.cfg_params, getattr(instance, "begin_epoch", 0))
    logger.info("[TimingScope] training accounting: %s", json.dumps(scope, ensure_ascii=False))
    if runtime.platform not in _BACKENDS:
        return TrainingSession(None, logger)
    module = importlib.import_module(f"utils.{runtime.platform}_train_opt")
    return TrainingSession(module.maybe_enable(instance, runtime, flaggems, args, logger), logger)


class InferenceSession:
    """Owns output placement, not model mathematics or postprocessing."""

    def __init__(self, platform, handle):
        self.platform, self.handle = platform, handle
        self.enabled = handle is not None and getattr(handle, "enabled", True)
        self.host_denormalization = self.enabled and platform == "ascend"
        self.preparation_iterations = 3 if self.enabled else 1

    def device_denormalize(self, value, stds, means):
        if self.host_denormalization:
            return value
        if not self.enabled:
            return value * stds + means
        if self.platform == "metax":
            return self.handle.denormalize(value, stds, means)
        return self.handle.denorm(value, stds, means)

    def host_denormalize(self, value):
        return self.handle.denormalize(value) if self.host_denormalization else value

    def ready(self):
        method = getattr(self.handle, "ready", None)
        if self.enabled and method is not None:
            method()

    def finish(self):
        if self.handle is None:
            return {"state": "disabled"}
        if self.platform == "ascend":
            return self.handle.evidence()
        method = getattr(self.handle, "finish", None)
        return method() if method is not None else self.handle.status


def inference(model, initial, means_cpu, stds_cpu, means_device, stds_device, runtime, flaggems):
    platform = runtime.platform
    if platform not in _BACKENDS and platform != "hcu":
        return InferenceSession(platform, None)
    module = importlib.import_module(f"utils.{platform}_infer_opt")
    if platform == "ascend":
        handle = module.configure(model, initial, means_cpu, stds_cpu, runtime, flaggems)
    elif platform == "metax":
        handle = module.configure(model, initial, stds_device, means_device, runtime, flaggems)
    else:
        handle = module.configure(model, initial, runtime, flaggems)
    return InferenceSession(platform, handle)
