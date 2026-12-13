"""Test partial codec loads and kernel fallback without a running host or CUDA."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from drama3 import kernels

with patch.dict(sys.modules, {
    "comfy.ldm.flux.math": SimpleNamespace(apply_rope1=None),
    "comfy.ldm.minimax_music.dav": SimpleNamespace(Snake1d=None),
}):
    from drama3.codec import ConvNeXtBlock, LayerScale, RMSNorm


class PartialCodecLoad(unittest.TestCase):
    def test_parameters_follow_activations_without_moving_the_module(self):
        # A meta activation exercises device checks without an accelerator.
        x = torch.empty(1, 4, 4, device="meta", dtype=torch.float32)
        block = ConvNeXtBlock(4, device="meta", operations=nn)
        block.gamma = nn.Parameter(torch.ones(4, dtype=torch.float64))
        for module in (RMSNorm(4, 1e-5, dtype=torch.float64), LayerScale(4, dtype=torch.float64), block):
            with self.subTest(module=type(module).__name__):
                y = module(x)
                self.assertEqual(y.device, x.device)
                self.assertEqual(y.dtype, x.dtype)
                self.assertEqual(next(module.parameters()).device.type, "cpu")

    def test_cpu_values(self):
        x = torch.tensor([[1., 2., 3., 4.]])
        scale = LayerScale(4, dtype=torch.float64)
        norm = RMSNorm(4, 1e-5, dtype=torch.float64)
        with torch.no_grad():
            scale.gamma.fill_(2)
            norm.weight.fill_(3)
            torch.testing.assert_close(scale(x), 2 * x)
            torch.testing.assert_close(norm(x), 3 * x / (x.square().mean() + 1e-5).sqrt())


class KernelFallback(unittest.TestCase):
    def test_compile_failure_is_logged_once(self):
        kernels.available.cache_clear()
        self.addCleanup(kernels.available.cache_clear)
        with patch.object(kernels, "_kernel", side_effect=OSError("CUDA_HOME is unset")) as compile_kernel:
            self.assertFalse(kernels.available(torch.device("cpu")))
            compile_kernel.assert_not_called()
            with self.assertLogs(level="WARNING") as logs:
                for _ in range(2):
                    self.assertFalse(kernels.available(torch.device("cuda:0")))
            compile_kernel.assert_called_once_with("route_experts", 0)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("CUDA_HOME is unset", logs.output[0])
            self.assertIn("cuda:0", logs.output[0])
