"""CPU structural guards; real numerical/speed/coverage gates run on MUSA."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "FengWu/networks/utils/mthreads_infer_opt/precision.py"
KERNELS = ROOT / "fengwu_gems/backends/mthreads/fengwu_inference_precision.py"


class MthreadsInferencePrecisionTests(unittest.TestCase):
    def test_no_global_tensor_mutation_or_parameter_replacement(self):
        tree = ast.parse(POLICY.read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign | ast.AugAssign | ast.AnnAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    text = ast.unparse(target)
                    self.assertNotIn("torch.Tensor.", text)
                    self.assertNotIn(".weight.data", text)

    def test_packed_operands_do_not_enter_state_dict(self):
        tree = ast.parse(POLICY.read_text(encoding="utf8"))
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "register_buffer"
        ]
        self.assertEqual(len(calls), 1)
        self.assertTrue(
            any(
                k.arg == "persistent"
                and isinstance(k.value, ast.Constant)
                and k.value.value is False
                for k in calls[0].keywords
            )
        )
        expected = ast.parse("state_keys_before == tuple(model.state_dict())", mode="eval").body
        self.assertIn(
            ast.dump(expected),
            {
                ast.dump(n.test)
                for n in ast.walk(ast.parse(POLICY.read_text()))
                if isinstance(n, ast.Assert)
            },
        )

    def test_static_fused_kernels_are_fp32_not_fp16_or_bfloat16(self):
        source = KERNELS.read_text(encoding="utf8")
        tree = ast.parse(source)
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue(
            {"rne", "round_kernel", "round_tensor", "softmax_rne", "gelu_rne"}.issubset(names)
        )
        self.assertNotIn("tl.float16", source)
        self.assertNotIn("tl.bfloat16", source)
        self.assertNotIn("exec(", source)

    def test_ordinary_forecast_keeps_original_timer_and_warmup(self):
        source = (ROOT / "FengWu/networks/run_fengwu.py").read_text()
        self.assertLess(source.index("optimization.ready()"), source.index("inference_result = []"))
        self.assertIn("3e. Untimed warmup step before formal inference", source)
        self.assertIn("t_accelerator_total += t_accelerator", source)


if __name__ == "__main__":
    unittest.main()
