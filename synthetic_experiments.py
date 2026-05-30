from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from config_and_utils import Array, MethodName, QuantConfig, SpectrumKind, rel_l2_error, mse, set_seed
from quantization import quantize_vector


@dataclass
class SyntheticResult:
    experiment: str
    seed: int
    method: str
    bits: int
    m: int
    n: int
    rank: int
    spectrum_kind: str
    spectrum_param: float
    rel_output_error: float
    weight_mse: float
    objective_xg_fro2: float | None
    actual_distortion_xgq2: float | None


@dataclass
class BiasVariancePoint:
    method: str
    bits: int
    bias2: float
    variance: float
    mse: float


def random_orthonormal_matrix(rows: int, cols: int, rng: np.random.Generator) -> Array:
    M = rng.standard_normal((rows, cols))
    Q, _ = np.linalg.qr(M)
    return Q[:, :cols]



def make_singular_values(rank: int, kind: SpectrumKind, param: float) -> Array:
    idx = np.arange(1, rank + 1, dtype=np.float64)
    if kind == "flat":
        s = np.ones(rank, dtype=np.float64)
    elif kind == "power_law":
        s = idx ** (-param)
    elif kind == "exponential":
        s = param ** (idx - 1.0)
    else:
        raise ValueError(f"Unknown spectrum kind: {kind}")
    return s / s[0]



def make_synthetic_design(
    m: int,
    n: int,
    rank: int,
    spectrum_kind: SpectrumKind,
    spectrum_param: float,
    seed: int,
) -> Array:
    if not (1 <= rank <= min(m, n)):
        raise ValueError("rank must be between 1 and min(m, n)")
    rng = set_seed(seed)
    U = random_orthonormal_matrix(m, rank, rng)
    V = random_orthonormal_matrix(n, rank, rng)
    s = make_singular_values(rank, spectrum_kind, spectrum_param)
    return U @ np.diag(s) @ V.T



def sample_weight(n: int, seed: int, inf_norm: float = 0.9) -> Array:
    rng = set_seed(seed)
    w = rng.standard_normal(n)
    w = w / (np.max(np.abs(w)) + 1e-12)
    return inf_norm * w.astype(np.float64)



def evaluate_synthetic_once(X: Array, w: Array, method: MethodName, cfg: QuantConfig) -> SyntheticResult:
    y = X @ w
    wq, q, G = quantize_vector(w=w, X=X, method=method, cfg=cfg)
    rel_err = rel_l2_error(y, X @ wq)
    wmse = mse(w, wq)
    xg_fro2 = None if G is None else float(np.linalg.norm(X @ G, ord="fro") ** 2)
    xgq2 = None if (G is None or q is None) else float(np.linalg.norm(X @ (G @ q), 2) ** 2)
    return SyntheticResult(
        experiment="single",
        seed=cfg.seed,
        method=method,
        bits=cfg.bits,
        m=X.shape[0],
        n=X.shape[1],
        rank=int(np.linalg.matrix_rank(X)),
        spectrum_kind="unknown",
        spectrum_param=np.nan,
        rel_output_error=rel_err,
        weight_mse=wmse,
        objective_xg_fro2=xg_fro2,
        actual_distortion_xgq2=xgq2,
    )



def run_rank_sweep(
    m: int = 512,
    n: int = 64,
    ranks: Sequence[int] = (64, 32, 16, 8, 4, 2, 1),
    bits_list: Sequence[int] = (1, 2, 3),
    spectrum_kind: SpectrumKind = "flat",
    spectrum_param: float = 1.0,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for seed in seeds:
        for rank in ranks:
            X = make_synthetic_design(m, n, rank, spectrum_kind, spectrum_param, seed)
            w = sample_weight(n, seed + 10_000)
            for bits in bits_list:
                cfg = QuantConfig(bits=bits, seed=seed)
                for method in ("direct", "sigma_delta_1st", "optimized_g"):
                    res = evaluate_synthetic_once(X, w, method=method, cfg=cfg)
                    row = asdict(res)
                    row.update(
                        {
                            "experiment": "rank_sweep",
                            "rank_target": rank,
                            "spectrum_kind": spectrum_kind,
                            "spectrum_param": spectrum_param,
                        }
                    )
                    rows.append(row)
    return pd.DataFrame(rows)



def run_spectrum_sweep(
    m: int = 512,
    n: int = 64,
    rank: int = 16,
    bits_list: Sequence[int] = (1, 2, 3),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> pd.DataFrame:
    settings: list[tuple[SpectrumKind, float]] = [
        ("flat", 1.0),
        ("power_law", 0.5),
        ("power_law", 1.0),
        ("power_law", 2.0),
        ("exponential", 0.95),
        ("exponential", 0.8),
        ("exponential", 0.6),
    ]
    rows: list[dict[str, object]] = []
    for seed in seeds:
        for spectrum_kind, spectrum_param in settings:
            X = make_synthetic_design(m, n, rank, spectrum_kind, spectrum_param, seed)
            w = sample_weight(n, seed + 20_000)
            for bits in bits_list:
                cfg = QuantConfig(bits=bits, seed=seed)
                for method in ("direct", "sigma_delta_1st", "optimized_g"):
                    res = evaluate_synthetic_once(X, w, method=method, cfg=cfg)
                    row = asdict(res)
                    row.update(
                        {
                            "experiment": "spectrum_sweep",
                            "rank_target": rank,
                            "spectrum_kind": spectrum_kind,
                            "spectrum_param": spectrum_param,
                        }
                    )
                    rows.append(row)
    return pd.DataFrame(rows)



def run_bias_variance_bitsweep(
    m: int = 512,
    n: int = 64,
    rank: int = 16,
    spectrum_kind: SpectrumKind = "flat",
    spectrum_param: float = 1.0,
    bits_list: Sequence[int] = (1, 2, 3, 4, 5),
    trials: int = 20,
    base_seed: int = 123,
) -> pd.DataFrame:
    """
    Experiment 3: aggregate the sample-wise residual mean/variance into
    Bias^2, Variance, and MSE curves versus bitwidth.
    """
    X = make_synthetic_design(m, n, rank, spectrum_kind, spectrum_param, seed=base_seed)
    rows: list[dict[str, object]] = []

    for bits in bits_list:
        for method in ("direct", "optimized_g"):
            residuals = []
            for t in range(trials):
                seed = base_seed + 1000 + t
                w = sample_weight(n, seed)
                cfg = QuantConfig(bits=bits, seed=seed)
                wq, _, _ = quantize_vector(w, X, method=method, cfg=cfg)
                residuals.append(X @ w - X @ wq)

            R = np.stack(residuals, axis=1)  # [m, trials]
            mu = np.mean(R, axis=1)
            var = np.var(R, axis=1, ddof=0)
            bias2 = float(np.mean(mu * mu))
            variance = float(np.mean(var))
            rows.append(
                asdict(
                    BiasVariancePoint(
                        method=method,
                        bits=bits,
                        bias2=bias2,
                        variance=variance,
                        mse=bias2 + variance,
                    )
                )
            )
    return pd.DataFrame(rows)
