"""Cross-sensor statistical comparison between Sentinel-2 MSI and Landsat 8/9 OLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .utils import save_json


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta effect size for two samples."""
    diff = x[:, None] - y[None, :]
    n_gt = float(np.sum(diff > 0))
    n_lt = float(np.sum(diff < 0))
    return (n_gt - n_lt) / float(len(x) * len(y))


def bootstrap_mean_ci(
    diff: np.ndarray,
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Percentile bootstrap 95% CI for mean paired difference."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def compute_spatial_autocorrelation_morans_i(
    values: np.ndarray,
    coords_xy: np.ndarray,
    distance_threshold_m: float = 8000.0,
) -> Dict[str, float]:
    """Compute Moran's I spatial autocorrelation for paired metric differences across patches."""
    n = len(values)
    if n < 3:
        return {"morans_i": 0.0, "neighbor_pairs": 0}
    dists = np.linalg.norm(coords_xy[:, None, :] - coords_xy[None, :, :], axis=-1)
    W = ((dists > 0) & (dists <= distance_threshold_m)).astype(np.float64)
    w_sum = float(W.sum())
    if w_sum == 0.0:
        return {"morans_i": 0.0, "neighbor_pairs": 0}
    z = values - values.mean()
    denom = float(np.sum(z ** 2))
    if denom == 0.0:
        return {"morans_i": 0.0, "neighbor_pairs": int(w_sum / 2)}
    num = float(z @ W @ z)
    morans_i = (n / w_sum) * (num / denom)
    return {"morans_i": round(float(morans_i), 4), "neighbor_pairs": int(w_sum / 2)}


def run_paired_statistical_analysis(
    s2_df: pd.DataFrame,
    ls_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    out_dir: str | Path,
    figures_dir: str | Path,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run complete paired parametric/non-parametric statistical tests and generate plots."""
    out_dir = Path(out_dir)
    figures_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Align strictly by patch index (s2_test_0000 <-> ls_paired_0000)
    s2_df = s2_df.sort_values("patch_id").reset_index(drop=True)
    ls_df = ls_df.sort_values("patch_id").reset_index(drop=True)
    if len(s2_df) != len(ls_df):
        raise ValueError(f"Mismatched paired counts: S2={len(s2_df)}, LS={len(ls_df)}")

    metrics = ["dice", "iou", "precision", "recall", "pred_area_km2"]
    summary_rows: List[Dict[str, Any]] = []

    # Extract patch center coordinates for spatial dependence assessment
    test_man = manifest_df[manifest_df["dataset_split"] == "test"].sort_values("patch_id").reset_index(drop=True)
    # Approximate meters from lat/lon around 31N for neighbor check
    coords_m = np.column_stack([
        test_man["center_lon"].to_numpy() * 95500.0,
        test_man["center_lat"].to_numpy() * 110900.0,
    ])

    for m in metrics:
        x = s2_df[m].to_numpy(dtype=np.float64)
        y = ls_df[m].to_numpy(dtype=np.float64)
        diff = x - y

        # Shapiro-Wilk normality on paired differences
        if np.std(diff) > 1e-12:
            shapiro_w, shapiro_p = stats.shapiro(diff)
        else:
            shapiro_w, shapiro_p = 1.0, 1.0
        normal_ok = bool(shapiro_p >= 0.05)

        # Wilcoxon signed-rank test
        if np.any(np.abs(diff) > 1e-12):
            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(x, y, zero_method="wilcox")
        else:
            wilcoxon_stat, wilcoxon_p = 0.0, 1.0

        # Paired t-test
        if np.std(diff) > 1e-12:
            t_stat, t_p = stats.ttest_rel(x, y)
        else:
            t_stat, t_p = 0.0, 1.0

        ci_lo, ci_hi = bootstrap_mean_ci(diff, n_resamples=n_bootstrap, seed=seed)
        cohens_d = float(diff.mean() / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 1e-12 else 0.0
        c_delta = float(cliffs_delta(x, y))

        pearson_r, pearson_p = stats.pearsonr(x, y) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else (0.0, 1.0)
        spearman_rho, spearman_p = stats.spearmanr(x, y) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else (0.0, 1.0)

        # Bland-Altman
        ba_bias = float(diff.mean())
        ba_sd = float(np.std(diff, ddof=1))
        ba_loa_lo = ba_bias - 1.96 * ba_sd
        ba_loa_hi = ba_bias + 1.96 * ba_sd

        spatial_ac = compute_spatial_autocorrelation_morans_i(diff, coords_m, distance_threshold_m=8000.0)

        summary_rows.append(
            {
                "metric": m,
                "n_pairs": len(diff),
                "sentinel2_mean": round(float(x.mean()), 4),
                "sentinel2_sd": round(float(x.std(ddof=1)), 4),
                "sentinel2_median": round(float(np.median(x)), 4),
                "landsat_mean": round(float(y.mean()), 4),
                "landsat_sd": round(float(y.std(ddof=1)), 4),
                "landsat_median": round(float(np.median(y)), 4),
                "mean_diff_s2_minus_ls": round(ba_bias, 4),
                "sd_diff": round(ba_sd, 4),
                "bootstrap_95ci_lo": round(ci_lo, 4),
                "bootstrap_95ci_hi": round(ci_hi, 4),
                "shapiro_w": round(float(shapiro_w), 4),
                "shapiro_p": float(shapiro_p),
                "normality_satisfied": normal_ok,
                "wilcoxon_stat": round(float(wilcoxon_stat), 4),
                "wilcoxon_p": float(wilcoxon_p),
                "paired_t_stat": round(float(t_stat), 4),
                "paired_t_p": float(t_p),
                "cohens_d_paired": round(cohens_d, 4),
                "cliffs_delta": round(c_delta, 4),
                "pearson_r": round(float(pearson_r), 4),
                "pearson_p": float(pearson_p),
                "spearman_rho": round(float(spearman_rho), 4),
                "spearman_p": float(spearman_p),
                "bland_altman_bias": round(ba_bias, 4),
                "bland_altman_loa_lo": round(ba_loa_lo, 4),
                "bland_altman_loa_hi": round(ba_loa_hi, 4),
                "morans_i_diff": spatial_ac["morans_i"],
                "adjacent_patch_pairs": spatial_ac["neighbor_pairs"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "cross_sensor_statistical_summary.csv", index=False)

    # Save paired raw table
    paired_raw = pd.DataFrame({"s2_patch_id": s2_df["patch_id"], "ls_patch_id": ls_df["patch_id"]})
    for m in metrics:
        paired_raw[f"s2_{m}"] = s2_df[m]
        paired_raw[f"ls_{m}"] = ls_df[m]
        paired_raw[f"diff_{m}"] = s2_df[m] - ls_df[m]
    paired_raw["gt_area_km2"] = s2_df["gt_area_km2"]
    paired_raw.to_csv(out_dir / "paired_patch_comparison.csv", index=False)

    # Generate all required statistical figures
    _plot_statistical_figures(paired_raw, figures_dir)

    meta_summary = {
        "n_paired_patches": int(len(s2_df)),
        "bootstrap_resamples": int(n_bootstrap),
        "spatial_dependence_note": (
            "Paired patches are sampled from the same Gangotri Glacier basin and 2024 acquisition pair; "
            "adjacent patches are not strictly spatially independent, so p-values treat patches as sampling "
            "units and Moran's I is reported alongside effect sizes and bootstrap CIs."
        ),
        "metrics_summary": summary_rows,
    }
    save_json(meta_summary, out_dir / "statistical_summary.json")
    return summary_df, meta_summary


def _plot_statistical_figures(paired_raw: pd.DataFrame, out_dir: Path) -> None:
    """Create box plots, violin plots, scatter plots, Bland-Altman plots, diff distributions, and area bars."""
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # Prepare long-form DataFrame for Dice, IoU, Precision, Recall
    long_rows = []
    for _, r in paired_raw.iterrows():
        for m, label in [("dice", "Dice"), ("iou", "IoU"), ("precision", "Precision"), ("recall", "Recall")]:
            long_rows.append({"Metric": label, "Sensor": "Sentinel-2 MSI", "Score": r[f"s2_{m}"]})
            long_rows.append({"Metric": label, "Sensor": "Landsat 8/9 OLI", "Score": r[f"ls_{m}"]})
    long_df = pd.DataFrame(long_rows)

    # 1. Box Plot comparison
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.boxplot(data=long_df, x="Metric", y="Score", hue="Sensor", palette="Set2", ax=ax)
    ax.set_title("Cross-Sensor Segmentation Metrics Comparison (Box Plots, n=75 Paired Patches)")
    ax.set_ylim(-0.02, 1.05)
    fig.tight_layout()
    fig.savefig(out_dir / "cross_sensor_boxplots.png", dpi=200)
    plt.close(fig)

    # 2. Violin Plot comparison
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.violinplot(data=long_df, x="Metric", y="Score", hue="Sensor", split=True, inner="quartile", palette="Set2", ax=ax)
    ax.set_title("Cross-Sensor Metric Distributions (Violin Plots, n=75 Paired Patches)")
    ax.set_ylim(-0.05, 1.08)
    fig.tight_layout()
    fig.savefig(out_dir / "cross_sensor_violinplots.png", dpi=200)
    plt.close(fig)

    # 3. Correlation Scatter Plots (Dice & Predicted Glacier Area)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, col, label in [
        (axes[0], "dice", "Dice Score"),
        (axes[1], "pred_area_km2", "Predicted Glacier Area (km²)"),
    ]:
        x = paired_raw[f"s2_{col}"]
        y = paired_raw[f"ls_{col}"]
        r_val, _ = stats.pearsonr(x, y) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else (0.0, 1.0)
        rho_val, _ = stats.spearmanr(x, y) if (np.std(x) > 1e-12 and np.std(y) > 1e-12) else (0.0, 1.0)
        ax.scatter(x, y, alpha=0.72, edgecolor="k", linewidth=0.4)
        lim_max = max(float(x.max()), float(y.max()), 0.01) * 1.05
        ax.plot([0, lim_max], [0, lim_max], "r--", lw=1.2, label="1:1 Identity")
        ax.set_xlabel(f"Sentinel-2 {label}")
        ax.set_ylabel(f"Landsat 8/9 {label}")
        ax.set_title(f"{label}: r={r_val:.3f}, ρ={rho_val:.3f}")
        ax.legend()
    fig.suptitle("Sentinel-2 vs. Landsat 8/9 Paired Correlation Analysis", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "cross_sensor_correlation_scatter.png", dpi=200)
    plt.close(fig)

    # 4. Bland-Altman Plots (Dice & Predicted Glacier Area)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, col, label in [
        (axes[0], "dice", "Dice Score"),
        (axes[1], "pred_area_km2", "Predicted Glacier Area (km²)"),
    ]:
        s2_v = paired_raw[f"s2_{col}"].to_numpy()
        ls_v = paired_raw[f"ls_{col}"].to_numpy()
        mean_v = 0.5 * (s2_v + ls_v)
        diff_v = s2_v - ls_v
        bias = diff_v.mean()
        sd = np.std(diff_v, ddof=1)
        loa_hi = bias + 1.96 * sd
        loa_lo = bias - 1.96 * sd

        ax.scatter(mean_v, diff_v, alpha=0.72, edgecolor="k", linewidth=0.4)
        ax.axhline(bias, color="#d62728", lw=1.6, label=f"Mean Bias = {bias:+.4f}")
        ax.axhline(loa_hi, color="#1f77b4", ls="--", lw=1.2, label=f"+1.96 SD = {loa_hi:+.4f}")
        ax.axhline(loa_lo, color="#1f77b4", ls="--", lw=1.2, label=f"-1.96 SD = {loa_lo:+.4f}")
        ax.axhline(0.0, color="gray", ls=":", lw=1.0)
        ax.set_xlabel(f"Mean of Sensors ({label})")
        ax.set_ylabel(f"Difference (Sentinel-2 − Landsat)")
        ax.set_title(f"Bland–Altman Agreement: {label}")
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "cross_sensor_bland_altman.png", dpi=200)
    plt.close(fig)

    # 5. Paired Difference Distributions (Dice, IoU, Precision, Recall)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (col, label) in zip(
        axes.ravel(),
        [("dice", "Dice"), ("iou", "IoU"), ("precision", "Precision"), ("recall", "Recall")],
    ):
        d = paired_raw[f"diff_{col}"]
        sns.histplot(d, kde=True, bins=18, ax=ax, color="#2b7bba")
        ax.axvline(d.mean(), color="red", lw=1.5, ls="--", label=f"Mean = {d.mean():+.4f}")
        ax.axvline(0.0, color="black", lw=1.0, ls=":")
        ax.set_title(f"Paired Difference Distribution: {label} (S2 − Landsat)")
        ax.set_xlabel("Paired Difference")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "cross_sensor_paired_differences.png", dpi=200)
    plt.close(fig)

    # 6. Glacier Area Comparison Graph (Total & Per-Patch Cumulative)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    totals = [
        float(paired_raw["gt_area_km2"].sum()),
        float(paired_raw["s2_pred_area_km2"].sum()),
        float(paired_raw["ls_pred_area_km2"].sum()),
    ]
    labels = ["RGI 6.0 Reference", "Sentinel-2 Predicted", "Landsat 8/9 Predicted"]
    bars = axes[0].bar(labels, totals, color=["#4c72b0", "#55a868", "#dd8452"])
    axes[0].set_ylabel("Cumulative Glacier Area (km²)")
    axes[0].set_title("Total Mapped Glacier Area Across 75 Paired Test Patches")
    for b, v in zip(bars, totals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(totals) * 0.015, f"{v:.2f} km²", ha="center", fontsize=10)

    order = np.argsort(paired_raw["gt_area_km2"].to_numpy())
    axes[1].plot(paired_raw["gt_area_km2"].to_numpy()[order], lw=2, label="RGI Reference")
    axes[1].plot(paired_raw["s2_pred_area_km2"].to_numpy()[order], lw=1.6, label="Sentinel-2 Pred")
    axes[1].plot(paired_raw["ls_pred_area_km2"].to_numpy()[order], lw=1.6, label="Landsat Pred")
    axes[1].set_xlabel("Paired Patch Index (Sorted by Reference Glacier Area)")
    axes[1].set_ylabel("Glacier Area per Patch (km²)")
    axes[1].set_title("Per-Patch Glacier Area Profile")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "cross_sensor_glacier_area_comparison.png", dpi=200)
    plt.close(fig)
