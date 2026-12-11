"""Exact state/RNG helpers extracted from the qualified cold gate."""

import sys

import torch


def plain(model):
    rows = []
    for m in model.modules():
        if type(m).__name__ == "SD_attn":
            rows.append((m, "scale", m.scale))
            for n in ("position_enc", "rope_quad"):
                o = getattr(m, n)
                rows.extend((o, k, getattr(o, k)) for k in ("sin1", "cos1", "sin2", "cos2"))
    return rows


def restore(rows):
    for o, k, v in rows:
        setattr(o, k, v)


def _binding_snapshot(instance):
    roots = [("trainer", instance)]
    roots.extend(("model:" + str(k), v) for k, v in instance.model.items())
    parameters = []
    state_keys = []
    for root_name, module in roots:
        parameters.extend(
            (root_name, name, id(p), tuple(p.shape), str(p.dtype), str(p.device))
            for name, p in module.named_parameters()
        )
        state_keys.append((root_name, tuple(module.state_dict().keys())))
    optimizers = tuple(
        (
            str(key),
            id(optimizer),
            tuple(tuple(id(p) for p in group["params"]) for group in optimizer.param_groups),
        )
        for key, optimizer in instance.optimizer.items()
    )
    return (tuple(parameters), tuple(state_keys), optimizers)


def _save_rng(tensors):
    states = [(torch, None, torch.get_rng_state())]
    devices = sorted({str(value.device) for value in tensors if value.device.type != "cpu"})
    for name in devices:
        device = torch.device(name)
        backend = getattr(torch, device.type, None)
        if not (
            callable(getattr(backend, "get_rng_state", None))
            and callable(getattr(backend, "set_rng_state", None))
        ):
            raise RuntimeError("Cannot preserve RNG for component device " + name)
        # Inputs already exist on this device; this does not probe another GPU.
        states.append((backend, device, backend.get_rng_state(device)))
    return states


def _restore_rng(states):
    for backend, device, state in states:
        if device is None:
            backend.set_rng_state(state)
        else:
            backend.set_rng_state(state, device)


def _loss_module():
    return sys.modules[__name__]


def _rng(instance):
    module = _loss_module()
    return module._save_rng((instance.max_logvar, instance.min_logvar))
