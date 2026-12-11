"""Periodic CPU preparation and device-resident training inputs, owned by main process.

No model/optimizer math, sample selection, or useful update is cached. Sources
are re-read at each refresh. Device storage is reused, never doubled on refresh.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path


def refresh_due(epoch, interval):
    if type(interval) is not int or interval < 1:
        raise ValueError("Refresh interval must be a positive integer")
    return epoch % interval == 0


@dataclass(frozen=True)
class PreparedBatch:
    inp: object
    target: object


class ResidentLoader:
    def __init__(self, original, cache, split):
        self.original, self.resident_cache, self.split = original, cache, split
        self.dataset, self.sampler = original.dataset, original.sampler
        self._started = False

    def __len__(self):
        return len(self.original)

    def __iter__(self):
        import torch

        # Match the original DataLoader iterator's CPU base-seed consumption.
        # Persistent workers consume this only on their first iterator creation.
        if not self._started or not self.original.persistent_workers:
            torch.empty((), dtype=torch.int64).random_(generator=self.original.generator)
        self._started = True
        for indices in self.original.batch_sampler:
            if len(indices) != 1 or indices[0] < 0:
                raise RuntimeError("Resident loader requires ordinary batch-size-one indices")
            yield self.resident_cache.pairs[self.resident_cache.samples[self.split][indices[0]]]


class ResidentData:
    def __init__(self, loaders, runtime, device, interval, budget_gib, run_dir, logger):
        if interval < 1 or not math.isfinite(budget_gib) or budget_gib <= 0:
            raise ValueError("Resident interval and device budget must be positive")
        self.runtime, self.device = runtime, device
        self.interval, self.logger = interval, logger
        self.path = Path(run_dir) / "resident_data.json"
        self.pairs, self.samples, self.frames, self.unique_pairs = {}, {}, {}, {}
        self.events = []
        self.loaders = {}
        self.expected_bytes = 0
        for split, loader in loaders.items():
            if loader is None:
                continue
            ds = loader.dataset
            if (
                type(ds).__name__ != "era5_npy_f32"
                or ds.compound_data_queue_num != 0
                or ds.constants_data is not None
                or ds.rm_equator
                or ds.length < 2
                or loader.batch_size != 1
                or getattr(loader.sampler, "replay_buff_rate", 0)
            ):
                raise ValueError(
                    "Resident mode supports deterministic era5_npy_f32, process_num=0, no constants/equator removal, batch_size=1, no replay"
                )
            # Include normalization and field order in identity; never merge
            # training/validation frames solely because their timestamps match.
            signature = (
                os.path.abspath(os.path.expanduser(ds.data_dir)),
                tuple(ds.single_level_vnames),
                tuple(ds.multi_level_vnames),
                tuple(ds.height_level_list),
                hashlib.sha256(ds.mean.numpy().tobytes() + ds.std.numpy().tobytes()).hexdigest(),
            )
            frame_bytes = int(ds.a.nbytes)
            sample_keys = []
            for index in range(len(ds)):
                start = min(index, len(ds.file_list) - (ds.length - 1) * ds.sample_stride - 1)
                if ds.split == "valid":
                    start *= 2
                keys = []
                for step in range(ds.length):
                    idx = start + step * ds.sample_stride
                    key = (signature, ds.file_list[idx], ds.single_file_list[idx])
                    self.frames.setdefault(key, (ds, idx))
                    keys.append(key)
                pair = tuple(keys)
                if pair not in self.unique_pairs:
                    self.unique_pairs[pair] = None
                    self.expected_bytes += ds.length * frame_bytes
                    if self.expected_bytes > budget_gib * 1024**3:
                        raise MemoryError(
                            "Resident dataset exceeds configured device budget; reduce dataset or explicitly increase FENGWU_DATA_CACHE_MAX_GIB. No samples were dropped."
                        )
                sample_keys.append(pair)
            self.samples[split] = sample_keys
            self.loaders[split] = ResidentLoader(loader, self, split)
        self.metadata = {
            "mode": "periodic_device_resident",
            "refresh_epochs": interval,
            "configured_device_budget_gib": budget_gib,
            "expected_device_bytes": self.expected_bytes,
            "unique_frames": len(self.frames),
            "unique_pairs": len(self.unique_pairs),
            "samples": {k: len(v) for k, v in self.samples.items()},
            "refresh_events": self.events,
            "cpu_preprocessing": "original Dataset.get_data then CPU torch.cat/float",
            "shuffle": "original sampler and batch_sampler; per-iterator CPU base seed preserved",
            "timing": "refresh included in full E2E; outside pure compute windows",
        }
        self._write()

    def _write(self):
        tmp = self.path.with_suffix(".partial")
        tmp.write_text(json.dumps(self.metadata, indent=2) + "\n", encoding="utf8")
        tmp.replace(self.path)

    def refresh(self, epoch):
        import torch

        if self.pairs and not refresh_due(epoch, self.interval):
            return
        self.runtime.synchronize()
        started = time.perf_counter()
        cpu_frames = {}
        for key, (ds, idx) in self.frames.items():
            value = ds.get_data([idx])[idx]
            if value.dtype.name != "float32" or tuple(value.shape) != tuple(ds.a.shape):
                raise RuntimeError("Resident frame shape/dtype changed")
            cpu_frames[key] = torch.from_numpy(value).unsqueeze(0)
        frame_ready = time.perf_counter()
        # Prepare every pair on CPU before starting any H2D transfer.
        cpu_pairs = {}
        for key in self.unique_pairs:
            frames = [cpu_frames[k] for k in key]
            cpu_pairs[key] = PreparedBatch(
                torch.cat(frames[:-1], dim=1).float(), frames[-1].float()
            )
        cpu_ready = time.perf_counter()
        del cpu_frames
        uploaded = 0
        with torch.no_grad():
            for key, pair in cpu_pairs.items():
                if key not in self.pairs:
                    self.pairs[key] = PreparedBatch(
                        torch.empty_like(pair.inp, device=self.device),
                        torch.empty_like(pair.target, device=self.device),
                    )
                dest = self.pairs[key]
                dest.inp.copy_(pair.inp, non_blocking=False)
                dest.target.copy_(pair.target, non_blocking=False)
                uploaded += (pair.inp.numel() + pair.target.numel()) * 4
        self.runtime.synchronize()
        completed = time.perf_counter()
        row = {
            "epoch": epoch + 1,
            "unique_frames": len(self.frames),
            "device_bytes_uploaded": uploaded,
            "read_normalize_s": frame_ready - started,
            "cpu_pack_s": cpu_ready - frame_ready,
            "h2d_completed_s": completed - cpu_ready,
            "total_s": completed - started,
            "memory_reserved_bytes": self.runtime.memory_reserved(),
            "max_memory_allocated_bytes": self.runtime.max_memory_allocated(),
        }
        self.events.append(row)
        self._write()
        self.logger.info("[ResidentData] refresh %s", json.dumps(row, sort_keys=True))


def configure(loaders, runtime, model, args, logger):
    interval = args.data_refresh_epochs
    if interval < 0:
        raise ValueError("data_refresh_epochs must be nonnegative (0 disables resident mode)")
    if interval == 0:
        logger.info("[ResidentData] disabled: original per-batch path")
        return loaders
    if args.resume or args.cfg_params["model"]["type"] != "mts2d_model":
        raise ValueError("Resident mode requires from-scratch mts2d_model training")
    cache = ResidentData(
        loaders, runtime, model.device, interval, args.data_cache_max_gib, args.run_dir, logger
    )
    logger.info("[ResidentData] configured %s", json.dumps(cache.metadata, sort_keys=True))
    return cache.loaders
