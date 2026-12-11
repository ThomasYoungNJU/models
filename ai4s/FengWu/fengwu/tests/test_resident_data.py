"""Schedule boundaries and real CPU tensor/cache semantics; no accelerator needed."""

import importlib.util
import logging
import tempfile
import unittest

from fengwu_runtime.resident_data import refresh_due


class Schedule(unittest.TestCase):
    def test_default_boundaries(self):
        self.assertEqual([i + 1 for i in range(400) if refresh_due(i, 200)], [1, 201])
        self.assertEqual([i + 1 for i in range(5) if refresh_due(i, 2)], [1, 3, 5])

    def test_invalid_interval(self):
        for n in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                refresh_due(0, n)


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "CPU tensor test needs existing Torch runtime"
)
class Cache(unittest.TestCase):
    def test_refresh_reloads_without_intermediate_h2d_and_keeps_shuffle(self):
        import numpy as np
        import torch
        from fengwu_runtime.resident_data import ResidentData
        from torch.utils.data import DataLoader, SequentialSampler

        class era5_npy_f32:
            compound_data_queue_num = 0
            constants_data = None
            rm_equator = False
            length = 3
            sample_stride = 1
            split = "train"
            data_dir = "data"
            single_level_vnames = ["x"]
            multi_level_vnames = []
            height_level_list = []
            mean = torch.tensor([0.0])
            std = torch.tensor([1.0])
            a = np.zeros((1, 2, 2), dtype=np.float32)
            file_list = ["0", "1", "2", "3"]
            single_file_list = file_list
            version = 0
            reads = 0

            def __len__(self):
                return 2

            def get_data(self, indices):
                self.reads += len(indices)
                return {i: np.full((1, 2, 2), i + self.version, dtype=np.float32) for i in indices}

        class Runtime:
            def synchronize(self):
                pass

            def memory_reserved(self):
                return 0

            def max_memory_allocated(self):
                return 0

        ds = era5_npy_f32()
        loader = DataLoader(ds, batch_size=1, sampler=SequentialSampler(ds))
        with tempfile.TemporaryDirectory() as d:
            cache = ResidentData(
                {"train": loader, "test": loader}, Runtime(), "cpu", 2, 1, d, logging.getLogger()
            )
            cache.refresh(0)
            self.assertEqual(ds.reads, 4)
            batch = list(cache.loaders["train"])[1]
            self.assertTrue(
                torch.equal(
                    batch.inp, torch.tensor([[[[1.0, 1.0], [1.0, 1.0]], [[2.0, 2.0], [2.0, 2.0]]]])
                )
            )
            pointer = batch.inp.data_ptr()
            ds.version = 100
            cache.refresh(1)
            self.assertEqual(ds.reads, 4)
            self.assertEqual(batch.target.flatten()[0].item(), 3)
            cache.refresh(2)
            self.assertEqual(ds.reads, 8)
            self.assertEqual(batch.inp.data_ptr(), pointer)
            self.assertEqual(batch.target.flatten()[0].item(), 103)
            self.assertEqual([e["epoch"] for e in cache.events], [1, 3])
            self.assertEqual(len(cache.pairs), 2)
            self.assertEqual(cache.events[0]["device_bytes_uploaded"], 2 * 3 * 1 * 2 * 2 * 4)
            # Exact CPU base-seed RNG progression matches a normal loader.
            cache.loaders["train"]._started = False
            torch.manual_seed(19)
            iter(loader)
            expected = torch.get_rng_state()
            torch.manual_seed(19)
            list(cache.loaders["train"])
            actual = torch.get_rng_state()
            self.assertTrue(torch.equal(actual, expected))

    def test_budget_failure_before_read(self):
        # Constructor admission is also exercised by the real loader above;
        # malformed budgets fail before touching any dataset.
        from fengwu_runtime.resident_data import ResidentData

        for limit in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                ResidentData({}, None, "cpu", 200, limit, ".", None)
