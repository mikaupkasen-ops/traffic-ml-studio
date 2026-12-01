"""Visualization Module for Traffic Intersection Prediction.

Generates academic-quality figures for:
1. Traffic Volume distribution
2. Degree of Saturation distribution
3. Feature correlation matrix heatmap
4. MAE, RMSE, and R2 model comparison charts
5. Actual vs Predicted values for Delay and Queue Length
6. Residual error distribution and scatter
7. Feature importance rankings for Random Forest and XGBoost
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Use academic visualization styling
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8


def plot_traffic_distribution(
    df: pd.DataFrame,
    col: str = "Traffic_Volume",
    output_dir: Union[str, Path] = "results/figures",
) -> Path:
    """Plot distribution and KDE of Traffic Volume."""
    out_path = Path(output_dir) / "01_traffic_volume_distribution.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    sns.histplot(df[col], kde=True, color="#2b5c8f", bins=30, ax=ax)
    ax.set_title("Distribution of Traffic Volume (Q)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Traffic Volume (pcu/hour)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    mean_val = df[col].mean()
    median_val = df[col].median()
    ax.axvline(mean_val, color="red", linestyle="--", linewidth=1.5, label=f"Mean: {mean_val:.1f}")
    ax.axvline(median_val, color="green", linestyle=":", linewidth=1.5, label=f"Median: {median_val:.1f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logger.info(f"Saved: {out_path.name}")
    return out_path


def plot_saturation_distribution(
    df: pd.DataFrame,
    col: str = "Degree_of_Saturation",
    output_dir: Union[str, Path] = "results/figures",
) -> Path:
    """Plot Degree of Saturation with critical operational thresholds."""
    out_path = Path(output_dir) / "02_degree_of_saturation_distribution.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    sns.histplot(df[col], kde=True, color="#d95f02", bins=30, ax=ax)
    ax.set_title("Distribution of Degree of Saturation (DS)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Degree of Saturation (DS = Volume / Capacity)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)

    # Threshold markers
    ax.axvline(0.85, color="orange", linestyle="--", linewidth=1.8, label="Practical Capacity Threshold (DS=0.85)")
    ax.axvline(1.00, color="red", linestyle="-", linewidth=2.0, label="Oversaturation Boundary (DS=1.00)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logger.info(f"Saved: {out_path.name}")
    return out_path


def plot_correlation_matrix(
    df: pd.DataFrame,
    output_dir: Union[str, Path] = "results/figures",
) -> Path:
    """Plot correlation heatmap across features and targets."""
    out_path = Path(output_dir) / "03_correlation_matrix.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)

    sns.heatmap(
        corr,
        mask=mask,
        cmap=cmap,
        vmax=1.0,
        vmin=-1.0,
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.7,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Feature & Target Pearson Correlation Matrix", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logger.info(f"Saved: {out_path.name}")
    return out_path


def plot_metric_comparison(
    df_comparison: pd.DataFrame,
    output_dir: Union[str, Path] = "results/figures",
) -> List[Path]:
    """Plot bar charts comparing MAE, RMSE, and R2 between Random Forest and XGBoost."""
    out_paths = []
    base_dir = Path(output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        ("MAE", "Mean Absolute Error (Lower is Better)", "04_comparison_mae.png"),
        ("RMSE", "Root Mean Squared Error (Lower is Better)", "05_comparison_rmse.png"),
        ("R2", "Coefficient of Determination R² (Higher is Better)", "06_comparison_r2.png"),
    ]

    for metric_col, title_desc, filename in metrics:
        fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
        sns.barplot(
            data=df_comparison,
            x="Target",
            y=metric_col,
            hue="Model",
            palette=["#1f77b4", "#ff7f0e"],
            ax=ax,
        )
        ax.set_title(f"Model Comparison: {title_desc}", fontsize=13, fontweight="bold", pad=12)
        ax.set_ylabel(metric_col, fontsize=11)
        ax.set_xlabel("Target Variable", fontsize=11)

        # Annotate values on bars
        for p in ax.patches:
            height = p.get_height()
            if not np.isnan(height) and height > 0:
                ax.annotate(
                    f"{height:.3f}",
                    (p.get_x() + p.get_width() / 2.0, height),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    xytext=(0, 3),
                    textcoords="offset points",
                )

        ax.legend(title="Algorithm", loc="upper left")
        plt.tight_layout()
        save_file = base_dir / filename
        plt.savefig(save_file)
        plt.close()
        out_paths.append(save_file)
        logger.info(f"Saved: {save_file.name}")

    return out_paths


def plot_actual_vs_predicted(
    y_true: Union[pd.Series, np.ndarray],
    y_pred_rf: Union[pd.Series, np.ndarray],
    y_pred_xgb: Union[pd.Series, np.ndarray],
    target_name: str,
    unit: str,
    output_dir: Union[str, Path] = "results/figures",
) -> Path:
    """Plot Actual vs Predicted scatter plots with unity line for both models side-by-side."""
    clean_target = target_name.lower().replace(" ", "_")
    out_path = Path(output_dir) / f"07_actual_vs_predicted_{clean_target}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300, sharey=True)

    min_val = min(np.min(y_true), np.min(y_pred_rf), np.min(y_pred_xgb))
    max_val = max(np.max(y_true), np.max(y_pred_rf), np.max(y_pred_xgb))
    line_coords = [min_val, max_val]

    # Random Forest
    axes[0].scatter(y_true, y_pred_rf, alpha=0.6, color="#1f77b4", edgecolors="none")
    axes[0].plot(line_coords, line_coords, "r--", linewidth=1.5, label="Ideal Fit (y = x)")
    axes[0].set_title(f"Random Forest: Actual vs Predicted {target_name}", fontsize=12, fontweight="bold")
    axes[0].set_xlabel(f"Actual {target_name} ({unit})", fontsize=11)
    axes[0].set_ylabel(f"Predicted {target_name} ({unit})", fontsize=11)
    axes[0].legend()

    # XGBoost
    axes[1].scatter(y_true, y_pred_xgb, alpha=0.6, color="#ff7f0e", edgecolors="none")
    axes[1].plot(line_coords, line_coords, "r--", linewidth=1.5, label="Ideal Fit (y = x)")
    axes[1].set_title(f"XGBoost: Actual vs Predicted {target_name}", fontsize=12, fontweight="bold")
    axes[1].set_xlabel(f"Actual {target_name} ({unit})", fontsize=11)
    axes[1].legend()

    plt.suptitle(f"Comparative Actual vs Predicted: {target_name}", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {out_path.name}")
    return out_path


def plot_residuals(
    y_true: Union[pd.Series, np.ndarray],
    y_pred_rf: Union[pd.Series, np.ndarray],
    y_pred_xgb: Union[pd.Series, np.ndarray],
    target_name: str,
    unit: str,
    output_dir: Union[str, Path] = "results/figures",
) -> Path:
    """Plot prediction residuals (y_true - y_pred) distribution and scatter."""
    clean_target = target_name.lower().replace(" ", "_")
    out_path = Path(output_dir) / f"08_residuals_{clean_target}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    res_rf = np.asarray(y_true) - np.asarray(y_pred_rf)
    res_xgb = np.asarray(y_true) - np.asarray(y_pred_xgb)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Residual scatter against predicted
    axes[0].scatter(y_pred_rf, res_rf, alpha=0.5, color="#1f77b4", label="Random Forest")
    axes[0].scatter(y_pred_xgb, res_xgb, alpha=0.5, color="#ff7f0e", label="XGBoost")
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1.2)
    axes[0].set_title(f"Residuals vs Predicted ({target_name})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel(f"Predicted {target_name} ({unit})", fontsize=11)
    axes[0].set_ylabel(f"Residual Error ({unit})", fontsize=11)
    axes[0].legend()

    # Residual distribution KDE
    sns.kdeplot(res_rf, color="#1f77b4", fill=True, alpha=0.3, label="Random Forest Residuals", ax=axes[1])
    sns.kdeplot(res_xgb, color="#ff7f0e", fill=True, alpha=0.3, label="XGBoost Residuals", ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_title(f"Residual Error Distribution ({target_name})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel(f"Residual Error ({unit})", fontsize=11)
    axes[1].set_ylabel("Density", fontsize=11)
    axes[1].legend()

    plt.suptitle(f"Residual Analysis: {target_name}", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {out_path.name}")
    return out_path


def plot_feature_importance(
    df_importance: pd.DataFrame,
    model_name: str,
    target_name: str,
    output_dir: Union[str, Path] = "results/figures",
) -> Path:
    """Plot sorted feature importance bar chart."""
    clean_model = model_name.lower().replace(" ", "_")
    clean_target = target_name.lower().replace(" ", "_")
    out_path = Path(output_dir) / f"09_feature_importance_{clean_model}_{clean_target}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    sns.barplot(
        data=df_importance,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title(f"{model_name} Feature Importance: {target_name} Prediction", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Relative Importance Score", fontsize=11)
    ax.set_ylabel("Feature Name", fontsize=11)

    for p in ax.patches:
        width = p.get_width()
        ax.annotate(
            f"{width:.4f}",
            (width, p.get_y() + p.get_height() / 2.0),
            ha="left",
            va="center",
            fontsize=9,
            xytext=(4, 0),
            textcoords="offset points",
        )

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    logger.info(f"Saved: {out_path.name}")
    return out_path


def generate_all_plots(
    raw_df: pd.DataFrame,
    df_comparison: pd.DataFrame,
    results_dict: Dict,
    output_dir: Union[str, Path] = "results/figures",
) -> List[Path]:
    """Orchestrate generation of all 11+ figures as required by the project specifications."""
    created_plots = []

    # 1. Traffic Volume Distribution
    created_plots.append(plot_traffic_distribution(raw_df, output_dir=output_dir))

    # 2. Degree of Saturation Distribution
    created_plots.append(plot_saturation_distribution(raw_df, output_dir=output_dir))

    # 3. Correlation Matrix
    created_plots.append(plot_correlation_matrix(raw_df, output_dir=output_dir))

    # 4-6. Metrics Comparison (MAE, RMSE, R2)
    created_plots.extend(plot_metric_comparison(df_comparison, output_dir=output_dir))

    # 7. Actual vs Predicted Delay
    created_plots.append(
        plot_actual_vs_predicted(
            y_true=results_dict["y_test_delay"],
            y_pred_rf=results_dict["y_pred_rf_delay"],
            y_pred_xgb=results_dict["y_pred_xgb_delay"],
            target_name="Delay",
            unit="s/pcu",
            output_dir=output_dir,
        )
    )

    # 8. Actual vs Predicted Queue Length
    created_plots.append(
        plot_actual_vs_predicted(
            y_true=results_dict["y_test_queue"],
            y_pred_rf=results_dict["y_pred_rf_queue"],
            y_pred_xgb=results_dict["y_pred_xgb_queue"],
            target_name="Queue Length",
            unit="meters",
            output_dir=output_dir,
        )
    )

    # 9. Residuals Delay
    created_plots.append(
        plot_residuals(
            y_true=results_dict["y_test_delay"],
            y_pred_rf=results_dict["y_pred_rf_delay"],
            y_pred_xgb=results_dict["y_pred_xgb_delay"],
            target_name="Delay",
            unit="s/pcu",
            output_dir=output_dir,
        )
    )

    # 10. Residuals Queue Length
    created_plots.append(
        plot_residuals(
            y_true=results_dict["y_test_queue"],
            y_pred_rf=results_dict["y_pred_rf_queue"],
            y_pred_xgb=results_dict["y_pred_xgb_queue"],
            target_name="Queue Length",
            unit="meters",
            output_dir=output_dir,
        )
    )

    # 11. Feature Importance plots for both models & both targets
    created_plots.append(
        plot_feature_importance(
            df_importance=results_dict["fi_rf_delay"],
            model_name="Random Forest",
            target_name="Delay",
            output_dir=output_dir,
        )
    )
    created_plots.append(
        plot_feature_importance(
            df_importance=results_dict["fi_rf_queue"],
            model_name="Random Forest",
            target_name="Queue Length",
            output_dir=output_dir,
        )
    )
    created_plots.append(
        plot_feature_importance(
            df_importance=results_dict["fi_xgb_delay"],
            model_name="XGBoost",
            target_name="Delay",
            output_dir=output_dir,
        )
    )
    created_plots.append(
        plot_feature_importance(
            df_importance=results_dict["fi_xgb_queue"],
            model_name="XGBoost",
            target_name="Queue Length",
            output_dir=output_dir,
        )
    )

    return created_plots
