from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
MethodName = Literal["direct", "sigma_delta_1st", "optimized_g"]
SpectrumKind = Literal["flat", "power_law", "exponential"]


@dataclass
class QuantConfig:
    bits: int
    optimize_g_iters: int = 25
    optimize_g_lr: float = 0.05
    warmstart_iters: int = 50
    seed: int = 0

    @property
    def levels(self) -> int:
        return 2 ** self.bits


@dataclass
class SyntheticConfig:
    n: int = 64
    m: int = 512
    rank: int = 16
    spectrum_kind: SpectrumKind = "flat"
    spectrum_param: float = 1.0
    weight_inf_norm: float = 0.9
    seeds: Tuple[int, ...] = (0, 1, 2, 3, 4)


def set_seed(seed: int) -> np.random.Generator:
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    return rng


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def rel_l2_error(a: Array, b: Array, eps: float = 1e-12) -> float:
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + eps))


def mse(a: Array, b: Array) -> float:
    diff = a - b
    return float(np.mean(diff * diff))


def project_to_l1_ball(v: Array, radius: float) -> Array:
    """Project v onto the l1-ball {x : ||x||_1 <= radius}."""
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    if np.linalg.norm(v, 1) <= radius:
        return v.copy()
    if radius == 0:
        return np.zeros_like(v)

    u = np.abs(v)
    s = np.sort(u)[::-1]
    cssv = np.cumsum(s)
    rho = np.nonzero(s * np.arange(1, len(s) + 1) > (cssv - radius))[0][-1]
    theta = (cssv[rho] - radius) / (rho + 1.0)
    return np.sign(v) * np.maximum(u - theta, 0.0)
