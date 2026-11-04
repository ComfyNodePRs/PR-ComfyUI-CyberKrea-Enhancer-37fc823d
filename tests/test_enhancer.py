"""CPU regression tests; run with the same Python/PyTorch as ComfyUI."""

import copy
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import sys
import time
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path, package=False):
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# A real ComfyUI patcher_extension can be used without importing all of ComfyUI.
# Otherwise use the small test double below; this is not a full ComfyUI runtime.
comfy = types.ModuleType("comfy")
sys.modules["comfy"] = comfy
extension_path = os.environ.get("CYBERKREA_PATCHER_EXTENSION")
if extension_path:
    extension = load_module("comfy.patcher_extension", Path(extension_path))
else:
    extension = types.ModuleType("comfy.patcher_extension")
    extension.WrappersMP = types.SimpleNamespace(DIFFUSION_MODEL="diffusion_model")

    class WrapperExecutor:
        def __init__(self, original, class_obj, wrappers, idx=0):
            self.original, self.class_obj = original, class_obj
            self.wrappers, self.idx = list(wrappers), idx

        def __call__(self, *args, **kwargs):
            return type(self)(self.original, self.class_obj, self.wrappers, self.idx + 1).execute(*args, **kwargs)

        def execute(self, *args, **kwargs):
            if self.idx == len(self.wrappers):
                return self.original(*args, **kwargs)
            return self.wrappers[self.idx](self, *args, **kwargs)

        @classmethod
        def new_class_executor(cls, original, class_obj, wrappers):
            return cls(original, class_obj, wrappers)

    extension.WrapperExecutor = WrapperExecutor
    sys.modules["comfy.patcher_extension"] = extension
comfy.patcher_extension = extension
package = load_module("cyberkrea_under_test", ROOT / "__init__.py", package=True)
nodes = sys.modules["cyberkrea_under_test.nodes"]
fusion = sys.modules["cyberkrea_under_test.fusion"]
reference = load_module("original_fusion", ROOT / "tests/fixtures/original_fusion.py")


class Block(nn.Module):
    def forward(self, x, mask=None, transformer_options=None):
        return x + 0.1 * torch.tanh(x)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.layerwise_blocks = nn.ModuleList([Block(), Block()])
        self.projector = nn.Linear(12, 1, bias=False)
        self.refiner_blocks = nn.ModuleList([Block(), Block()])

    def forward(self, x, mask=None, transformer_options=None):
        # Native Krea2 sequence layout, implemented independently of the enhancer.
        b, seq, taps, dim = x.shape
        y = x.reshape(b * seq, taps, dim)
        for block in self.layerwise_blocks:
            y = block(y.contiguous(), mask=None, transformer_options=transformer_options)
        y = y.reshape(b, seq, taps, dim).permute(0, 1, 3, 2)
        y = self.projector(y).squeeze(-1)
        for block in self.refiner_blocks:
            y = block(y, mask=mask, transformer_options=transformer_options)
        return y


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.txtlayers, self.txtdim = 12, 2560
        self.txtfusion = Fusion()
        self.txtmlp = nn.Identity()
        self.blocks = nn.ModuleList()

    def _unpack_context(self, context):
        return context

    def run(self, x, timesteps=None, context=None, attention_mask=None,
            ref_latents=None, transformer_options=None):
        return self.txtmlp(self.txtfusion(x, mask=attention_mask, transformer_options=transformer_options))


class Patcher:
    def __init__(self, dm=None):
        self.dm = dm if dm is not None else Model()
        self.model_options = {}
        self.wrappers = {}

    def get_model_object(self, name):
        assert name == "diffusion_model"
        return self.dm

    def clone(self):
        result = Patcher(self.dm)
        result.model_options = copy.deepcopy(self.model_options)
        result.wrappers = copy.deepcopy(self.wrappers)
        return result

    def remove_wrappers_with_key(self, kind, key):
        self.wrappers.get(kind, {}).pop(key, None)

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.wrappers.setdefault(kind, {}).setdefault(key, []).append(wrapper)


def run(patcher, x, *, positional=False, original=None):
    options = copy.deepcopy(patcher.model_options.get("transformer_options", {}))
    wrappers = [w for group in patcher.wrappers.get("diffusion_model", {}).values() for w in group]
    executor = extension.WrapperExecutor.new_class_executor(original or patcher.dm.run, patcher.dm, wrappers)
    if positional:
        return executor.execute(x, None, None, None, None, options)
    return executor.execute(x, transformer_options=options)


class EnhancerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = Patcher()
        self.node = nodes.CyberKreaEnhancerAdvanced()
        self.x = torch.randn(1, 3, 12, 2560)

    def apply(self, **kwargs):
        return self.node.apply(self.model, **kwargs)[0]

    def test_only_one_new_node_registered(self):
        self.assertEqual(list(package.NODE_CLASS_MAPPINGS), ["CyberKreaEnhancerAdvanced"])
        self.assertEqual(list(self.node.INPUT_TYPES()["required"]),
                         ["model", "enabled", "strength", "text_scale", "debug"])

    def test_reference_equivalence_and_token_cap(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            dm = self.model.dm.to(dtype=dtype)
            x = self.x.to(dtype=dtype)
            for strength in (0.0, 0.25, 1.0, 2.0):
                with self.subTest(dtype=dtype, strength=strength):
                    old, old_debug = reference._enhanced_txtfusion_forward(
                        dm.txtfusion, x, strength=strength, collect_debug=True)
                    new, new_debug = fusion._enhanced_txtfusion_forward(
                        dm.txtfusion, x, strength=strength, collect_debug=True,
                        original_forward=dm.txtfusion.forward)
                    self.assertTrue(torch.equal(old, new))
                    self.assertEqual(old_debug, new_debug)
                    baseline = dm.txtfusion(x).float()
                    rel = (new.float() - baseline).square().mean(-1).sqrt() / baseline.square().mean(-1).sqrt().clamp_min(1e-8)
                    self.assertLessEqual(rel.max().item(), 0.76)  # allow low precision rounding

    def test_enabled_wrapper_matches_reference_with_text_scale(self):
        patched = self.apply(strength=0.7, text_scale=1.2)
        expected, _ = reference._enhanced_txtfusion_forward(self.model.dm.txtfusion, self.x, strength=0.7)
        self.assertTrue(torch.equal(run(patched, self.x), expected * 1.2))

    def test_disabled_and_neutral_are_exact_bypasses(self):
        baseline = self.model.dm.run(self.x)
        for kwargs in ({"enabled": False}, {"strength": 0, "text_scale": 1}):
            patched = self.apply(**kwargs)
            self.assertFalse(patched.wrappers.get("diffusion_model", {}))
            self.assertTrue(torch.equal(run(patched, self.x), baseline))

    def test_text_scale_only_uses_original_fusion(self):
        def custom(x, **kwargs):
            return x.sum(-2)
        self.model.dm.txtfusion.forward = custom
        patched = self.apply(strength=0, text_scale=1.5)
        self.assertTrue(torch.equal(run(patched, self.x), custom(self.x) * 1.5))
        self.assertIs(self.model.dm.txtfusion.forward, custom)

    def test_positional_and_keyword_options(self):
        patched = self.apply()
        self.assertTrue(torch.equal(run(patched, self.x), run(patched, self.x, positional=True)))

    def test_fallback_wrong_dimensions_and_rank_preserves_arguments(self):
        seen = []
        mask, options = object(), {"sentinel": 1}
        def custom(x, mask=None, transformer_options=None):
            seen.append((mask, transformer_options))
            return x + 3
        for shape in ((1, 2, 11, 2560), (1, 2, 12, 1280), (2, 3, 4)):
            x = torch.zeros(shape)
            out, debug = fusion._enhanced_txtfusion_forward(
                self.model.dm.txtfusion, x, mask=mask,
                transformer_options=options, original_forward=custom)
            self.assertTrue(torch.equal(out, x + 3))
            self.assertIsNone(debug)
            self.assertEqual(seen[-1], (mask, options))

    def test_runtime_fallback_uses_saved_original(self):
        def original(x, **kwargs):
            return x + 7
        self.model.dm.txtfusion.forward = original
        x = torch.zeros(1, 2, 11, 2560)
        self.assertTrue(torch.equal(run(self.apply(text_scale=2), x), (x + 7) * 2))
        self.assertIs(self.model.dm.txtfusion.forward, original)

    def test_restores_inherited_forward_and_does_not_mutate_config(self):
        patched = self.apply(text_scale=1.4)
        before = copy.deepcopy(patched.model_options)
        for _ in range(2):
            run(patched, self.x)
            self.assertNotIn("forward", vars(self.model.dm.txtfusion))
            self.assertNotIn("forward", vars(self.model.dm.txtmlp))
            self.assertEqual(patched.model_options, before)
            self.assertEqual(nodes._ACTIVE_MODELS.get(), ())

    def test_restores_instance_forward_after_exception(self):
        custom = lambda x, **kwargs: x
        self.model.dm.txtmlp.forward = custom
        patched = self.apply(text_scale=2)
        def failing(*args, **kwargs):
            raise RuntimeError("test failure")
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            run(patched, self.x, original=failing)
        self.assertNotIn("forward", vars(self.model.dm.txtfusion))
        self.assertIs(self.model.dm.txtmlp.forward, custom)
        self.assertEqual(nodes._ACTIVE_MODELS.get(), ())
        self.assertTrue(torch.isfinite(run(patched, self.x)).all())

    def test_fusion_exception_cleans_up(self):
        patched = self.apply(text_scale=2)
        with patch.object(fusion, "_run_txtfusion_parts", side_effect=RuntimeError("fusion failed")):
            with self.assertRaisesRegex(RuntimeError, "fusion failed"):
                run(patched, self.x)
        self.assertNotIn("forward", vars(self.model.dm.txtfusion))
        self.assertNotIn("forward", vars(self.model.dm.txtmlp))
        self.assertEqual(nodes._ACTIVE_MODELS.get(), ())

    def test_reapply_replaces_wrapper_and_keeps_input_branch(self):
        self.model.add_wrapper_with_key("diffusion_model", "unrelated", lambda ex, *a, **kw: ex(*a, **kw))
        first = self.apply(strength=0.4)
        before = copy.deepcopy(first.model_options)
        second = self.node.apply(first, strength=1.2)[0]
        self.assertEqual(first.model_options, before)
        self.assertEqual(len(second.wrappers["diffusion_model"][nodes.WRAPPER_KEY]), 1)
        self.assertIn("unrelated", second.wrappers["diffusion_model"])
        self.assertNotIn(nodes.CONFIG_KEY, self.model.model_options.get("transformer_options", {}))
        disabled = self.node.apply(second, enabled=False)[0]
        self.assertNotIn(nodes.WRAPPER_KEY, disabled.wrappers["diffusion_model"])
        self.assertIn(nodes.WRAPPER_KEY, second.wrappers["diffusion_model"])

    def test_diagnostics_do_not_synchronize_when_disabled(self):
        with patch.object(nodes, "_step_progress", side_effect=AssertionError("unexpected diagnostics")):
            run(self.apply(), self.x)

    def test_debug_writes_diagnostics(self):
        with self.assertLogs(nodes.LOGGER, level="INFO") as logs:
            run(self.apply(debug=True), self.x)
        self.assertTrue(any("proj_ratio=" in message for message in logs.output))

    def test_invalid_numbers_are_sanitized(self):
        cfg = self.apply(strength=float("nan"), text_scale=float("inf")).model_options["transformer_options"][nodes.CONFIG_KEY]
        self.assertEqual(cfg["strength"], 1.0)
        self.assertEqual(cfg["text_scale"], 1.0)
        self.assertEqual(fusion._bounded_float(-10, 1, 0, 2), 0)
        self.assertEqual(fusion._bounded_float(100, 1, 0, 2), 2)

    def test_wrong_model_fails_clearly_but_disabled_can_bypass(self):
        self.model.dm = nn.Identity()
        with self.assertRaisesRegex(TypeError, "native Krea2"):
            self.apply()
        self.apply(enabled=False)

    def test_nested_wrapper_does_not_apply_twice(self):
        patched = self.apply(strength=0, text_scale=2)
        def nested(*args, **kwargs):
            return run(patched, self.x)
        baseline = self.model.dm.run(self.x)
        self.assertTrue(torch.equal(run(patched, self.x, original=nested), baseline * 2))

    def test_concurrent_patched_clones_keep_their_own_scale(self):
        p2, p3 = self.apply(strength=0, text_scale=2), self.apply(strength=0, text_scale=3)
        baseline = self.model.dm.run(self.x)
        def slow(*args, **kwargs):
            time.sleep(0.02)
            return self.model.dm.run(*args, **kwargs)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run, p, self.x, original=slow) for p in (p2, p3)]
            for future, scale in zip(futures, (2, 3)):
                self.assertTrue(torch.equal(future.result(), baseline * scale))


if __name__ == "__main__":
    unittest.main()
