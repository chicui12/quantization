from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config_and_utils import ensure_dir
from synthetic_experiments import run_bias_variance_bitsweep, run_rank_sweep, run_spectrum_sweep
from real_data_experiments import (
    run_breast_cancer_logistic_experiment,
    run_hill_valley_logistic_experiment,
    run_mnist_mlp_experiment,
)


METHOD_DISPLAY = {
    "direct": "Direct",
    "sigma_delta_1st": "1st-order $\\Sigma\\Delta$",
    "optimized_g": "Optimized $G$",
}

METHOD_COLOR = {
    "direct": "tab:pink",
    "sigma_delta_1st": "tab:orange",
    "optimized_g": "tab:blue",
}



def save_dataframe(df: pd.DataFrame, out_csv: str | Path) -> None:
    out_csv = Path(out_csv)
    ensure_dir(out_csv.parent)
    df.to_csv(out_csv, index=False)



def mean_std_by_group(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    value_col: str,
) -> pd.DataFrame:
    out = (
        df.groupby(list(group_cols))[value_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    out.columns = list(group_cols) + [f"{value_col}_mean", f"{value_col}_std", f"{value_col}_count"]
    return out



def plot_rank_sweep_paper(
    df: pd.DataFrame,
    bits: int = 2,
    out_path: Optional[str | Path] = None,
) -> None:
    plt.figure(figsize=(5.2, 3.6))
    sub = df[df["bits"] == bits].copy()
    agg = mean_std_by_group(sub, ["rank_target", "method"], "rel_output_error")

    for method in ["direct", "sigma_delta_1st", "optimized_g"]:
        cur = agg[agg["method"] == method].sort_values("rank_target")
        x = cur["rank_target"].to_numpy(dtype=float)
        y = cur["rel_output_error_mean"].to_numpy(dtype=float)
        s = cur["rel_output_error_std"].fillna(0.0).to_numpy(dtype=float)
        plt.plot(x, y, marker="o", linewidth=2, label=METHOD_DISPLAY[method], color=METHOD_COLOR[method])
        plt.fill_between(x, y - s, y + s, alpha=0.15, color=METHOD_COLOR[method])

    plt.xlabel("rank$(X)$")
    plt.ylabel("relative output error")
    plt.title(f"Experiment 1: rank sweep ({bits}-bit)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.show()



def plot_spectrum_sweep_paper(
    df: pd.DataFrame,
    bits: int = 2,
    out_path: Optional[str | Path] = None,
) -> None:
    plt.figure(figsize=(6.8, 3.6))
    sub = df[df["bits"] == bits].copy()
    sub["setting"] = sub["spectrum_kind"] + ":" + sub["spectrum_param"].astype(str)
    agg = mean_std_by_group(sub, ["setting", "method"], "rel_output_error")

    setting_order = [
        "flat:1.0",
        "power_law:0.5",
        "power_law:1.0",
        "power_law:2.0",
        "exponential:0.95",
        "exponential:0.8",
        "exponential:0.6",
    ]
    xpos = np.arange(len(setting_order), dtype=float)

    for offset, method in zip([-0.22, 0.0, 0.22], ["direct", "sigma_delta_1st", "optimized_g"]):
        cur = agg[agg["method"] == method].copy()
        cur = cur.set_index("setting").reindex(setting_order).reset_index()
        y = cur["rel_output_error_mean"].to_numpy(dtype=float)
        s = cur["rel_output_error_std"].fillna(0.0).to_numpy(dtype=float)
        plt.errorbar(
            xpos + offset,
            y,
            yerr=s,
            fmt="o-",
            linewidth=1.8,
            capsize=3,
            label=METHOD_DISPLAY[method],
            color=METHOD_COLOR[method],
        )

    plt.xticks(xpos, setting_order, rotation=30, ha="right")
    plt.ylabel("relative output error")
    plt.title(f"Experiment 2: spectrum sweep ({bits}-bit, rank fixed)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.show()



def plot_bias_variance_paper(df: pd.DataFrame, out_path: Optional[str | Path] = None) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))

    for method in ["direct", "optimized_g"]:
        cur = df[df["method"] == method].sort_values("bits")
        bits = cur["bits"].to_numpy(dtype=float)
        axes[0].plot(bits, cur["bias2"], marker="o", linewidth=2, color=METHOD_COLOR[method], label=f"{METHOD_DISPLAY[method]}: bias$^2$")
        axes[0].plot(bits, cur["variance"], marker="s", linewidth=2, linestyle="--", color=METHOD_COLOR[method], alpha=0.85, label=f"{METHOD_DISPLAY[method]}: var")
        axes[1].plot(bits, cur["mse"], marker="o", linewidth=2, color=METHOD_COLOR[method], label=METHOD_DISPLAY[method])

    axes[0].set_title("Experiment 3: bias-variance")
    axes[0].set_xlabel("bits")
    axes[0].set_ylabel("aggregated residual statistic")
    axes[0].set_xticks([1, 2, 3, 4, 5])
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)

    axes[1].set_title("Experiment 3: total residual MSE")
    axes[1].set_xlabel("bits")
    axes[1].set_ylabel("MSE")
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.show()



def synthetic_summary_tables(
    rank_df: pd.DataFrame,
    spec_df: pd.DataFrame,
    bv_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    rank_tbl = mean_std_by_group(rank_df, ["bits", "rank_target", "method"], "rel_output_error")
    spec_tbl = mean_std_by_group(spec_df, ["bits", "spectrum_kind", "spectrum_param", "method"], "rel_output_error")
    bv_tbl = bv_df.copy().sort_values(["bits", "method"]).reset_index(drop=True)
    return {
        "rank_sweep": rank_tbl,
        "spectrum_sweep": spec_tbl,
        "bias_variance": bv_tbl,
    }



def export_synthetic_bundle_for_paper(
    out_dir: str | Path = "outputs/synthetic_bundle",
    rank_bits: int = 2,
    spectrum_bits: int = 2,
) -> dict[str, pd.DataFrame]:
    """
    Run the three synthetic experiments and export paper-ready CSVs and figures.
    Recommended as the first debugging step.
    """
    out_dir = ensure_dir(out_dir)

    rank_df = run_rank_sweep()
    spec_df = run_spectrum_sweep()
    bv_df = run_bias_variance_bitsweep()

    save_dataframe(rank_df, out_dir / "rank_sweep_raw.csv")
    save_dataframe(spec_df, out_dir / "spectrum_sweep_raw.csv")
    save_dataframe(bv_df, out_dir / "bias_variance_raw.csv")

    tables = synthetic_summary_tables(rank_df, spec_df, bv_df)
    save_dataframe(tables["rank_sweep"], out_dir / "rank_sweep_summary.csv")
    save_dataframe(tables["spectrum_sweep"], out_dir / "spectrum_sweep_summary.csv")
    save_dataframe(tables["bias_variance"], out_dir / "bias_variance_summary.csv")

    plot_rank_sweep_paper(rank_df, bits=rank_bits, out_path=out_dir / "fig_rank_sweep.png")
    plot_spectrum_sweep_paper(spec_df, bits=spectrum_bits, out_path=out_dir / "fig_spectrum_sweep.png")
    plot_bias_variance_paper(bv_df, out_path=out_dir / "fig_bias_variance_bitsweep.png")

    return {
        "rank_raw": rank_df,
        "spectrum_raw": spec_df,
        "bias_variance_raw": bv_df,
        "rank_summary": tables["rank_sweep"],
        "spectrum_summary": tables["spectrum_sweep"],
        "bias_variance_summary": tables["bias_variance"],
    }



def main_demo() -> None:
    out_dir = ensure_dir("outputs")

    export_synthetic_bundle_for_paper(out_dir / "synthetic_bundle")

    bc_df = run_breast_cancer_logistic_experiment()
    save_dataframe(bc_df, out_dir / "breast_cancer_logistic.csv")

    hv_df = run_hill_valley_logistic_experiment()
    save_dataframe(hv_df, out_dir / "hill_valley_logistic.csv")

    mnist_df = run_mnist_mlp_experiment()
    save_dataframe(mnist_df, out_dir / "mnist_mlp.csv")


if __name__ == "__main__":
    main_demo()
