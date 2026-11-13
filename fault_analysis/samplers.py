# Input samplers for the RedMulE fault-injection generator (gemm_fi.py).
#
# A sampler decides the VALUES of X, W, Y. Everything else (bit-true reference, file formats,
# per-FMA feature logging) lives in gemm_fi.py and does not change when a new sampler is added.
#
# Current version: only the "golden" sampler, which reproduces the original golden model
# (golden-model/FP16/scripts/gemm.py): X, W, Y = torch.rand(...), i.e. U[0,1) float32.
#
# ---------------------------------------------------------------------------------------------
# How to add a better sampler later (next step of the project):
#
#   from samplers import InputSampler, register_sampler
#
#   @register_sampler("my_sampler")
#   class MySampler(InputSampler):
#       """One line: what this sampler is meant to exercise."""
#       def sample_gemm(self, m, n, k):
#           X = ...  # shape (m, n)   float values (torch tensor or numpy array)
#           W = ...  # shape (n, k)
#           Y = ...  # shape (m, k)
#           return X, W, Y
#       def sample_ops(self, count):          # optional: independent (x, w, y) triplets
#           ...
#           return x, w, y                    # each shape (count,)
#
#   - Put it in this file, or in a separate file loaded with  --sampler_module my_file.py
#   - Select it with  --sampler my_sampler
#   - Pass parameters with  --sampler_param sigma=0.08 --sampler_param path=weights.npy
#     (they arrive as self.params["sigma"], self.params["path"])
#   - Use self.seed / self.rng for reproducibility.
#   - Return plain float values: gemm_fi.py converts them to FP16 exactly like the original script.
# ---------------------------------------------------------------------------------------------

import numpy as np

SAMPLERS = {}


def register_sampler(name):
    """Class decorator: make a sampler selectable with --sampler <name>."""
    def deco(cls):
        if name in SAMPLERS:
            raise ValueError(f"sampler '{name}' already registered")
        cls.name = name
        SAMPLERS[name] = cls
        return cls
    return deco


def build_sampler(name, seed=None, **params):
    if name not in SAMPLERS:
        raise ValueError(f"unknown sampler '{name}'. Available: {', '.join(sorted(SAMPLERS))}")
    return SAMPLERS[name](seed=seed, **params)


class InputSampler:
    """Base class. Subclasses implement sample_gemm (and optionally sample_ops)."""
    name = "base"

    def __init__(self, seed=None, **params):
        self.seed = seed
        self.params = params
        self.rng = np.random.default_rng(seed)

    def sample_gemm(self, m, n, k):
        """Return X (m x n), W (n x k), Y (m x k) as float tensors/arrays."""
        raise NotImplementedError

    def sample_ops(self, count):
        """Return x, w, y, each of length `count`, for independent single-FMA tests (--ops_only)."""
        raise NotImplementedError(f"sampler '{self.name}' supports matrix mode only (no --ops_only)")

    def describe(self):
        return f"{self.name} seed={self.seed} params={self.params}"


@register_sampler("golden")
class GoldenUniformSampler(InputSampler):
    """Original RedMulE golden model: X, W, Y = torch.rand(...)  ->  U[0,1), float32.
    Identical calls (and call order) to golden-model/FP16/scripts/gemm.py.
    With --seed, torch.manual_seed(seed) is applied first; without it the run is unseeded, as in gemm.py."""

    def __init__(self, seed=None, **params):
        super().__init__(seed=seed, **params)
        import torch
        self.torch = torch
        if seed is not None:
            torch.manual_seed(seed)

    def sample_gemm(self, m, n, k):
        torch = self.torch
        X = torch.rand(m, n)
        W = torch.rand(n, k)
        Y = torch.rand(m, k)
        return X, W, Y

    def sample_ops(self, count):
        # Same distribution as gemm.py, one independent (x, w, y) per FMA test.
        torch = self.torch
        return torch.rand(count), torch.rand(count), torch.rand(count)