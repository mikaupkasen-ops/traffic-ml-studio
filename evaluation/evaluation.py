"""Evaluation Module for Traffic Intersection Prediction (Revised).

Computes MAE, MSE, RMSE, and R2 metrics for Delay and Queue Length regression.
Compares Random Forest and XGBoost performances, generates summary tables,
and provides preliminary operational saturation condition analysis.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


def calculate_metrics(y_true: Union[pd.Series, np.ndarray], y_pred: Union[pd.Series, np.ndarray]) -> Dict[str, float]:
    """Calculate regression evaluation metrics (MAE, MSE, RMSE, R2).

    Parameters
    ----------
    y_true : array-like
        Ground truth actual values.
    y_pred : array-like
        Predicted values from regression model.

    Returns
    -------
    dict
        Dictionary containing MAE, MSE, RMSE, and R2.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def evaluate_model(
    model_name: str,
    target_name: str,
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
) -> Dict[str, Any]:
    """Evaluate single model on a given target and format log results.

    Parameters
    ----------
    model_name : str
        Algorithm name (e.g., 'Random Forest', 'XGBoost').
    target_name : str
        Target name (e.g., 'Delay', 'Queue_Length').
    y_true : array-like
        Actual target values.
    y_pred : array-like
        Predicted target values.

    Returns
    -------
    dict
        Evaluation record dictionary.
    """
    metrics = calculate_metrics(y_true, y_pred)
    record = {
        "Model": model_name,
        "Target": target_name,
        **metrics,
    }
    logger.info(
        f"Evaluation [{model_name} | {target_name}]: "
        f"MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}, R2={metrics['R2']:.4f}"
    )
    return record


def compare_models(evaluation_records: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Aggregate model evaluation records into comparison DataFrame and select best models.

    Selection Criteria:
    - Lower test RMSE (primary accuracy metric)
    - Lower test MAE (secondary error magnitude metric)
    - Higher test R2 (goodness of fit)
    - Cross-validation consistency (mean and std of RMSE)

    Parameters
    ----------
    evaluation_records : list of dict
        List of records returned by evaluate_model.

    Returns
    -------
    df_comparison : pd.DataFrame
        Formatted comparison table.
    best_models : dict
        Mapping of target name to best model name with technical explanation.
    """
    df_comparison = pd.DataFrame(evaluation_records)

    best_models = {}
    targets = df_comparison["Target"].unique()

    for target in targets:
        sub = df_comparison[df_comparison["Target"] == target].copy()
        # Sort by test RMSE ascending, MAE ascending, R2 descending
        sub_sorted = sub.sort_values(by=["RMSE", "MAE", "R2"], ascending=[True, True, False])
        best_row = sub_sorted.iloc[0]
        other_row = sub_sorted.iloc[1] if len(sub_sorted) > 1 else None

        reason = (
            f"Best model for {target}: '{best_row['Model']}' with Test RMSE={best_row['RMSE']:.4f}, "
            f"Test MAE={best_row['MAE']:.4f}, Test R2={best_row['R2']:.4f}."
        )
        if "CV_RMSE_Mean" in best_row and pd.notnull(best_row["CV_RMSE_Mean"]):
            cv_std_str = f" +/- {best_row['CV_RMSE_Std']:.4f}" if "CV_RMSE_Std" in best_row else ""
            reason += f" (Training 5-Fold CV RMSE: {best_row['CV_RMSE_Mean']:.4f}{cv_std_str})."

        if other_row is not None:
            rmse_diff = other_row["RMSE"] - best_row["RMSE"]
            reason += (
                f" Outperformed '{other_row['Model']}' (RMSE={other_row['RMSE']:.4f}, "
                f"MAE={other_row['MAE']:.4f}, R2={other_row['R2']:.4f}) by lower RMSE "
                f"delta of {rmse_diff:.4f}."
            )

        best_models[target] = {
            "best_model": best_row["Model"],
            "best_rmse": best_row["RMSE"],
            "best_mae": best_row["MAE"],
            "best_r2": best_row["R2"],
            "explanation": reason,
        }
        logger.info(reason)

    return df_comparison, best_models


def analyze_saturation_condition(
    df: pd.DataFrame,
    ds_col: str = "Degree_of_Saturation",
    undersat_threshold: float = 0.85,
    oversat_threshold: float = 1.00,
) -> pd.DataFrame:
    """Analyze intersection operational conditions based on Degree of Saturation (DS).

    IMPORTANT AUDIT NOTE ON THRESHOLDS:
    - The classification thresholds (default: 0.85 and 1.00) are working configurations
      for preliminary exploratory analysis.
    - They MUST be verified and aligned with specific transportation guidelines (such as PKJI 2014,
      MKJI 1997, or local Kota Kupang survey criteria) when empirical data is evaluated.
    - These labels are NOT claimed as empirically confirmed local standards.
    - Operational conditions are derived from the DS indicator and are NOT equated
      automatically with raw Delay or Queue Length values.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing Degree of Saturation.
    ds_col : str
        Column name for DS.
    undersat_threshold : float
        Threshold below which traffic is deemed undersaturated (default: 0.85).
    oversat_threshold : float
        Threshold above which traffic is deemed oversaturated (default: 1.00).

    Returns
    -------
    pd.DataFrame
        Copy of DataFrame with 'Operational_Condition' column added.
    """
    result = df.copy()

    conditions = [
        result[ds_col] < undersat_threshold,
        (result[ds_col] >= undersat_threshold) & (result[ds_col] <= oversat_threshold),
        result[ds_col] > oversat_threshold,
    ]
    labels = [
        f"Undersaturated (DS < {undersat_threshold:.2f})",
        f"Near Capacity ({undersat_threshold:.2f} <= DS <= {oversat_threshold:.2f})",
        f"Oversaturated (DS > {oversat_threshold:.2f})",
    ]

    result["Operational_Condition"] = np.select(conditions, labels, default="Undefined")
    logger.info(
        f"Operational Condition Analysis (Thresholds: <{undersat_threshold}, >{oversat_threshold}):\n"
        f"{result['Operational_Condition'].value_counts()}"
    )
    return result


def save_metrics_summary(
    df_comparison: pd.DataFrame,
    filepath: Union[str, Path] = "results/metrics/model_comparison.csv",
) -> Path:
    """Save model comparison table to CSV.

    Parameters
    ----------
    df_comparison : pd.DataFrame
        Summary table.
    filepath : str or Path
        Output destination.

    Returns
    -------
    Path
        Saved file path.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_comparison.to_csv(path, index=False)
    logger.info(f"Model comparison metrics saved to: {path.resolve()}")
    return path
