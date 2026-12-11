"""Controlled original first-batch warmup, with complete scientific state rollback.

Cold diagnostic only: same real first batch, no extra DataLoader iteration;
original FWD/checkpoint/BWD/AdamW, then restore all values/state/gradients/RNG.
No change to precision, algorithms flags, model, scheduler or useful step count.
"""

import copy
import hashlib
import json
import pickle
import random
import time


def run(instance, batch, original_step, out=None):
    import numpy as np
    import torch

    from . import state as gate
    from . import state as static_candidate

    assert torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")
    (model,) = instance.model.values()
    parameters = list(model.parameters())
    assert parameters and all(p.grad is None for p in parameters)
    assert all(not o.state for o in instance.optimizer.values()), (
        "Only the untouched first useful step may be warmed"
    )
    binding = gate._loss_module()._binding_snapshot(instance)
    plain = static_candidate.plain(model)
    state = {
        key: {n: v.detach().cpu().clone() for n, v in m.state_dict().items()}
        for key, m in instance.model.items()
    }
    optim = {k: copy.deepcopy(o.state_dict()) for k, o in instance.optimizer.items()}
    sched = {k: copy.deepcopy(s.state_dict()) for k, s in instance.lr_scheduler.items()}
    attrs = {
        k: {
            n: (n in o.__dict__, copy.deepcopy(o.__dict__.get(n)))
            for n in ("_opt_called", "_step_count", "_warned_capturable_if_run_uncaptured")
        }
        for k, o in instance.optimizer.items()
    }
    flags = [(m, m.training) for m in model.modules()]
    rng = gate._rng(instance)
    py = random.getstate()
    numpy = np.random.get_state()
    prior_timing = getattr(instance, "last_step_timing", None)

    def rng_sha():
        return {
            "torch": [
                hashlib.sha256(bytes(v.tolist())).hexdigest() for _, _, v in gate._rng(instance)
            ],
            "python": hashlib.sha256(pickle.dumps(random.getstate())).hexdigest(),
            "numpy": hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest(),
        }

    before_rng = rng_sha()
    precision = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
        torch.get_float32_matmul_precision(),
    )
    start = time.perf_counter()
    report = {
        "status": "running",
        "cold_only": True,
        "extra_DataLoader_iterations": 0,
        "additional_rolled_back_reference_update": 1,
        "extra_useful_training_updates": 0,
        "reference_step_completed": False,
    }
    try:
        report["original_reference_loss"] = original_step(batch, 0)
        report["reference_step_completed"] = True
    finally:
        for p in parameters:
            p.grad = None
        for k, m in instance.model.items():
            m.load_state_dict(state[k], strict=True)
        for k, o in instance.optimizer.items():
            o.state.clear()
            o.load_state_dict(optim[k])
            for n, (existed, value) in attrs[k].items():
                if existed:
                    setattr(o, n, value)
                elif n in o.__dict__:
                    delattr(o, n)
        for k, s in instance.lr_scheduler.items():
            s.load_state_dict(sched[k])
        static_candidate.restore(plain)
        for m, training in flags:
            m.training = training
        gate._loss_module()._restore_rng(rng)
        random.setstate(py)
        np.random.set_state(numpy)
        instance.last_step_timing = prior_timing
        assert gate._loss_module()._binding_snapshot(instance) == binding
        assert all(p.grad is None for p in parameters)
        assert all(o.state_dict() == optim[k] for k, o in instance.optimizer.items())
        assert all(s.state_dict() == sched[k] for k, s in instance.lr_scheduler.items())
        inventory = {}
        for k, m in instance.model.items():
            for n, v in m.state_dict().items():
                cpu = v.detach().cpu()
                assert torch.equal(cpu, state[k][n]), (k, n)
                inventory[k + "/" + n] = {
                    "shape": list(cpu.shape),
                    "dtype": str(cpu.dtype),
                    "sha256": hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
                }
        assert rng_sha() == before_rng
        assert precision == (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.get_float32_matmul_precision(),
        )
        report.update(
            status="passed_original_warmup_complete_state_rollback"
            if report["reference_step_completed"]
            else "failed_reference_step_but_state_restored",
            wall_s=time.perf_counter() - start,
            state_tensor_count=len(inventory),
            state_inventory=inventory,
            RNG_before=before_rng,
            RNG_after=rng_sha(),
            precision_and_algorithm_flags_unchanged=list(precision),
            optimizer_scheduler_binding_and_none_gradients_restored=True,
            notes="one extra physical reference update is rolled back; 12 useful updates remain; cold work excluded from batch 8 trace; first epoch wall includes it",
        )
        if out is not None:
            (out / "reference_warmup.json").write_text(json.dumps(report, indent=2))
    return report
