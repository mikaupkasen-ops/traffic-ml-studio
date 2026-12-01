"""Preprocessing Module for Traffic Intersection Prediction (v1.2.0).

Contains dataset loading, inspection, deep validation, configurable missing-value handling,
and train-test splitting without data leakage. Supports flexible feature and target sets for external data.
"""

from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# Standard physical predictor features (8 features) & targets (2 targets)
STANDARD_PHYSICAL_FEATURES = [
    "Traffic_Volume",
    "Capacity",
    "Degree_of_Saturation",
    "Cycle_Time",
    "Effective_Green_Time",
    "Red_Time",
    "Green_Ratio",
    "Approach_Lanes",
]

STANDARD_TARGETS = ["Delay", "Queue_Length"]

# Standard columns for full traffic intersection modeling
REQUIRED_COLUMNS = STANDARD_PHYSICAL_FEATURES + STANDARD_TARGETS

_MISSING_STR_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "missing"}
_EU_THOUSANDS_COMMA_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(\.\d{3})+(,\d+)?$")
_US_THOUSANDS_DOT_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(,\d{3})+(\.\d+)$")
_US_MULTI_THOUSANDS_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(,\d{3}){2,}$")
_SIMPLE_COMMA_DECIMAL_RE = re.compile(r"^[+-]?\d+,\d+$")


def _parse_numeric_token(val: Any) -> Any:
    """Normalize a single numeric token supporting dot/comma decimals and thousands separators."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, bool):
        return np.nan
    s = str(val).strip()
    if s.lower() in _MISSING_STR_TOKENS:
        return np.nan
    # Strip internal spaces used as thousands separators (e.g. "1 200,5")
    s_compact = s.replace(" ", "")
    if _EU_THOUSANDS_COMMA_RE.match(s_compact):
        s_norm = s_compact.replace(".", "").replace(",", ".")
    elif _US_THOUSANDS_DOT_RE.match(s_compact) or _US_MULTI_THOUSANDS_RE.match(s_compact):
        s_norm = s_compact.replace(",", "")
    elif _SIMPLE_COMMA_DECIMAL_RE.match(s_compact):
        s_norm = s_compact.replace(",", ".")
    else:
        s_norm = s_compact
    return float(s_norm)


def coerce_numeric_series(series: pd.Series) -> Tuple[pd.Series, int, int]:
    """Convert a Series to numeric supporting text numbers, comma decimals, and whitespace.

    Returns
    -------
    (numeric_series, coerced_count, unparseable_count)
    """
    if np.issubdtype(series.dtype, np.number):
        return series.astype(float), 0, 0

    parsed_vals = []
    coerced = 0
    unparseable = 0
    for val in series.tolist():
        if val is None or (isinstance(val, float) and np.isnan(val)):
            parsed_vals.append(np.nan)
            continue
        if isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
            parsed_vals.append(float(val))
            continue
        s = str(val).strip()
        if s.lower() in _MISSING_STR_TOKENS:
            parsed_vals.append(np.nan)
            continue
        try:
            parsed_vals.append(_parse_numeric_token(s))
            coerced += 1
        except (ValueError, TypeError):
            parsed_vals.append(np.nan)
            unparseable += 1

    return pd.Series(parsed_vals, index=series.index, name=series.name, dtype="float64"), coerced, unparseable


@dataclass
class DatasetCleaningReport:
    """Transparent row-level and column-level audit summary of dataset cleaning."""

    initial_rows: int
    duplicate_rows_removed: int = 0
    coerced_numeric_cells: int = 0
    missing_values_before: int = 0
    rows_dropped_missing: int = 0
    values_imputed: int = 0
    invalid_rows_quarantined: int = 0
    final_rows: int = 0
    selected_features: List[str] = field(default_factory=list)
    selected_targets: List[str] = field(default_factory=list)
    metadata_columns_excluded: List[str] = field(default_factory=list)
    missing_strategy: str = "drop"
    warnings: List[str] = field(default_factory=list)
    quarantined_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable summary dictionary (excluding raw DataFrame)."""
        return {
            "initial_rows": self.initial_rows,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "coerced_numeric_cells": self.coerced_numeric_cells,
            "missing_values_before": self.missing_values_before,
            "rows_dropped_missing": self.rows_dropped_missing,
            "values_imputed": self.values_imputed,
            "invalid_rows_quarantined": self.invalid_rows_quarantined,
            "final_rows": self.final_rows,
            "selected_features": list(self.selected_features),
            "selected_targets": list(self.selected_targets),
            "metadata_columns_excluded": list(self.metadata_columns_excluded),
            "missing_strategy": self.missing_strategy,
            "warnings": list(self.warnings),
        }


class LeakageSafeImputer:
    """Leakage-free statistical imputer fitted strictly on training features (X_train).

    Prevents preprocessing data leakage by learning per-column mean or median
    statistics exclusively from X_train and applying those frozen statistics
    to X_train, X_test, and future inference batches.
    """

    def __init__(self, strategy: str = "median"):
        if strategy not in ("mean", "median"):
            raise ValueError(f"Unsupported imputer strategy '{strategy}'. Choose 'mean' or 'median'.")
        self.strategy = strategy
        self.statistics_: Dict[str, float] = {}
        self.is_fitted: bool = False

    def fit(self, X_train: pd.DataFrame) -> "LeakageSafeImputer":
        """Compute imputation statistics strictly from X_train."""
        stats: Dict[str, float] = {}
        for col in X_train.columns:
            col_num = pd.to_numeric(X_train[col], errors="coerce")
            val = col_num.mean() if self.strategy == "mean" else col_num.median()
            stats[col] = float(val) if pd.notna(val) else 0.0
        self.statistics_ = stats
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        """Fill missing values using frozen training statistics. Returns (df_filled, imputed_count)."""
        if not self.is_fitted:
            raise RuntimeError("LeakageSafeImputer must be fitted on X_train before transform().")
        out = X.copy()
        imputed_count = 0
        for col, fill_val in self.statistics_.items():
            if col in out.columns:
                n_na = int(out[col].isna().sum())
                if n_na > 0:
                    out[col] = out[col].fillna(fill_val)
                    imputed_count += n_na
        return out, imputed_count

    def fit_transform(self, X_train: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        """Fit on X_train and transform X_train."""
        self.fit(X_train)
        return self.transform(X_train)


def _find_physical_row_violations(df: pd.DataFrame, check_ds_consistency: bool = True) -> pd.Series:
    """Evaluate per-row physical traffic engineering violations and return reason strings."""
    reasons = pd.Series("", index=df.index, dtype="object")

    def _flag(mask: pd.Series, msg: str) -> None:
        nonlocal reasons
        hit = mask.fillna(False)
        if hit.any():
            reasons = np.where(
                hit,
                np.where(reasons == "", msg, reasons + "; " + msg),
                reasons,
            )
            reasons = pd.Series(reasons, index=df.index, dtype="object")

    # Infinite values check across numeric columns
    num_df = df.select_dtypes(include=[np.number])
    if len(num_df.columns) > 0:
        inf_mask = pd.Series(np.isinf(num_df.values).any(axis=1), index=df.index)
        _flag(inf_mask, "Nilai tak hingga (Inf/-Inf)")

    if "Traffic_Volume" in df.columns:
        _flag(df["Traffic_Volume"] < 0, "Traffic_Volume < 0")
    if "Capacity" in df.columns:
        _flag(df["Capacity"] <= 0, "Capacity <= 0")
    if "Degree_of_Saturation" in df.columns:
        _flag(df["Degree_of_Saturation"] < 0, "Degree_of_Saturation < 0")
    if "Cycle_Time" in df.columns:
        _flag(df["Cycle_Time"] <= 0, "Cycle_Time <= 0")
    if "Effective_Green_Time" in df.columns:
        _flag(df["Effective_Green_Time"] <= 0, "Effective_Green_Time <= 0")
    if "Red_Time" in df.columns:
        _flag(df["Red_Time"] <= 0, "Red_Time <= 0")
    if "Green_Ratio" in df.columns:
        _flag((df["Green_Ratio"] <= 0) | (df["Green_Ratio"] >= 1.0), "Green_Ratio di luar (0, 1)")
    if "Approach_Lanes" in df.columns:
        _flag(df["Approach_Lanes"] < 1, "Approach_Lanes < 1")
    if "Delay" in df.columns:
        _flag(df["Delay"] < 0, "Delay < 0")
    if "Queue_Length" in df.columns:
        _flag(df["Queue_Length"] < 0, "Queue_Length < 0")

    if {"Effective_Green_Time", "Red_Time", "Cycle_Time"}.issubset(df.columns):
        timing_sum = df["Effective_Green_Time"] + df["Red_Time"]
        lost_time = df["Cycle_Time"] - timing_sum
        _flag(timing_sum > df["Cycle_Time"] + 0.5, "Effective_Green_Time + Red_Time > Cycle_Time")
        _flag(lost_time < -0.1, "Implied lost time negatif")
        _flag(lost_time > 25.0, "Implied lost time > 25.0s")

    if check_ds_consistency and {"Traffic_Volume", "Capacity", "Degree_of_Saturation"}.issubset(df.columns):
        valid_cap = df["Capacity"] > 0
        calc_ds = pd.Series(np.nan, index=df.index, dtype="float64")
        calc_ds.loc[valid_cap] = df.loc[valid_cap, "Traffic_Volume"] / df.loc[valid_cap, "Capacity"]
        _flag((calc_ds - df["Degree_of_Saturation"]).abs() > 0.08, "Inkonsistensi DS vs Volume/Capacity (>0.08)")

    return reasons


def select_predictor_columns(
    df: pd.DataFrame,
    target_cols: List[str],
    feature_cols: Optional[List[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Separate numeric predictor features from metadata/text columns cleanly.

    If standard physical features are present, selects only standard physical features
    in canonical order so extra text/ID/timestamp metadata columns are never leaked
    into ML predictors. Otherwise selects numeric non-target columns.
    """
    if feature_cols is not None:
        selected = [c for c in feature_cols if c in df.columns and c not in target_cols]
        excluded = [c for c in df.columns if c not in selected and c not in target_cols]
        return selected, excluded

    std_present = [c for c in STANDARD_PHYSICAL_FEATURES if c in df.columns and c not in target_cols]
    if std_present:
        excluded = [c for c in df.columns if c not in std_present and c not in target_cols]
        return std_present, excluded

    # Fallback for custom numeric test DataFrames without standard column names
    selected = []
    excluded = []
    for col in df.columns:
        if col in target_cols:
            continue
        if np.issubdtype(df[col].dtype, np.number):
            selected.append(col)
        else:
            _, coerced, unparseable = coerce_numeric_series(df[col])
            if coerced > 0 and unparseable == 0:
                selected.append(col)
            else:
                excluded.append(col)
    return selected, excluded


def clean_dataset_with_report(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    target_cols: Optional[List[str]] = None,
    missing_strategy: str = "drop",
    drop_duplicates: bool = True,
    quarantine_invalid_rows: bool = True,
    defer_feature_imputation: bool = False,
    check_ds_consistency: bool = True,
) -> Tuple[pd.DataFrame, DatasetCleaningReport]:
    """Clean a raw or mapped dataset safely with full row-count transparency and anomaly quarantine.

    Parameters
    ----------
    defer_feature_imputation : bool
        When True and missing_strategy is 'mean'/'median', keeps feature NaNs intact
        so imputation can be fitted strictly on X_train AFTER train/test split
        (anti-leakage protocol). Target NaNs are always dropped because ground truth
        must never be imputed.
    """
    if missing_strategy not in ("drop", "mean", "median"):
        raise ValueError(f"Unsupported missing_strategy '{missing_strategy}'. Choose 'drop', 'mean', or 'median'.")

    work = df.copy()
    report = DatasetCleaningReport(initial_rows=len(work), missing_strategy=missing_strategy)

    # 1. Detect targets & separate predictor features from metadata/text columns
    if target_cols is None:
        resolved_targets = [c for c in STANDARD_TARGETS if c in work.columns]
    else:
        resolved_targets = [c for c in target_cols if c in work.columns]

    resolved_features, excluded_meta = select_predictor_columns(work, resolved_targets, feature_cols=feature_cols)
    report.selected_features = list(resolved_features)
    report.selected_targets = list(resolved_targets)
    report.metadata_columns_excluded = list(excluded_meta)

    if excluded_meta:
        report.warnings.append(
            f"Kolom metadata/non-fitur dipisahkan dari matriks prediktor: {excluded_meta}"
        )

    # 2. Drop exact duplicates if requested
    if drop_duplicates:
        n_before = len(work)
        work = work.drop_duplicates().reset_index(drop=True)
        report.duplicate_rows_removed = n_before - len(work)

    # 3. Coerce text-stored numeric values & comma decimals on feature + target columns
    active_cols = resolved_features + resolved_targets
    unparseable_cols: Dict[str, int] = {}
    for col in active_cols:
        num_ser, coerced, unparseable = coerce_numeric_series(work[col])
        work[col] = num_ser
        report.coerced_numeric_cells += coerced
        if unparseable > 0:
            unparseable_cols[col] = unparseable

    if unparseable_cols:
        report.warnings.append(
            f"Nilai teks non-numerik diubah menjadi NaN untuk ditangani aman: {unparseable_cols}"
        )

    # 4. Track missing values before handling
    if active_cols:
        report.missing_values_before = int(work[active_cols].isna().sum().sum())

    quarantined_parts: List[pd.DataFrame] = []

    # Always drop rows with missing target ground truth (never impute targets)
    if resolved_targets:
        tgt_na_mask = work[resolved_targets].isna().any(axis=1)
        if tgt_na_mask.any():
            q_tgt = work.loc[tgt_na_mask].copy()
            q_tgt["Quarantine_Reason"] = "Target aktual (Delay/Queue_Length) kosong (NaN)"
            quarantined_parts.append(q_tgt)
            report.rows_dropped_missing += int(tgt_na_mask.sum())
            work = work.loc[~tgt_na_mask].reset_index(drop=True)

    # Handle feature missing values
    if resolved_features and len(work) > 0:
        feat_na_mask = work[resolved_features].isna().any(axis=1)
        if feat_na_mask.any():
            if missing_strategy == "drop":
                q_na = work.loc[feat_na_mask].copy()
                q_na["Quarantine_Reason"] = "Fitur input memiliki nilai hilang (NaN)"
                quarantined_parts.append(q_na)
                report.rows_dropped_missing += int(feat_na_mask.sum())
                work = work.loc[~feat_na_mask].reset_index(drop=True)
            elif not defer_feature_imputation:
                imputer = LeakageSafeImputer(strategy=missing_strategy)
                filled_feats, n_imp = imputer.fit_transform(work[resolved_features])
                work[resolved_features] = filled_feats
                report.values_imputed += n_imp
            else:
                report.warnings.append(
                    f"Imputasi '{missing_strategy}' ditunda hingga setelah train/test split (anti-leakage)."
                )

    # 5. Quarantine physically invalid rows instead of silently dropping or crashing
    if quarantine_invalid_rows and active_cols and len(work) > 0:
        reasons = _find_physical_row_violations(work[active_cols], check_ds_consistency=check_ds_consistency)
        invalid_mask = reasons != ""
        if invalid_mask.any():
            q_inv = work.loc[invalid_mask].copy()
            q_inv["Quarantine_Reason"] = reasons.loc[invalid_mask].values
            quarantined_parts.append(q_inv)
            report.invalid_rows_quarantined = int(invalid_mask.sum())
            work = work.loc[~invalid_mask].reset_index(drop=True)

    if quarantined_parts:
        report.quarantined_df = pd.concat(quarantined_parts, ignore_index=True)
    report.final_rows = len(work)

    return work, report


def load_dataset(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load dataset from a CSV file.

    Parameters
    ----------
    file_path : str or Path
        Path to CSV dataset file.

    Returns
    -------
    pd.DataFrame
        Loaded pandas DataFrame.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path.resolve()}")

    logger.info(f"Loading dataset from: {path.resolve()}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns.")
    return df


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Union[int, List[str], Dict]]:
    """Inspect basic structure, columns, shape, and statistics of dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to inspect.

    Returns
    -------
    dict
        Inspection metadata summary.
    """
    info = {
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_usage_kb": float(df.memory_usage(deep=True).sum() / 1024),
    }
    logger.info(f"Dataset Inspection: {info['num_rows']} rows x {info['num_columns']} columns.")
    return info


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """Check for missing or NaN values in each column.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to check.

    Returns
    -------
    pd.Series
        Count of missing values per column.
    """
    missing = df.isnull().sum()
    total_missing = int(missing.sum())
    if total_missing > 0:
        logger.warning(f"Found {total_missing} missing values in dataset:\n{missing[missing > 0]}")
    else:
        logger.info("No missing values found in the dataset.")
    return missing


def check_duplicates(df: pd.DataFrame) -> int:
    """Check number of duplicated rows in dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to check.

    Returns
    -------
    int
        Count of duplicated rows.
    """
    num_duplicates = int(df.duplicated().sum())
    if num_duplicates > 0:
        logger.warning(f"Found {num_duplicates} duplicate rows in dataset.")
    else:
        logger.info("No duplicate rows found.")
    return num_duplicates


def check_data_types(df: pd.DataFrame) -> Dict[str, str]:
    """Check and verify all columns are strictly numeric.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to check.

    Returns
    -------
    dict
        Mapping of column name to data type string.
    """
    dtypes_dict = {}
    non_numeric_cols = []
    for col in df.columns:
        dtype = df[col].dtype
        dtypes_dict[col] = str(dtype)
        if not np.issubdtype(dtype, np.number):
            non_numeric_cols.append(col)

    if non_numeric_cols:
        raise TypeError(f"Non-numeric columns detected in dataset: {non_numeric_cols}")

    logger.info(f"All {len(dtypes_dict)} columns verified as numeric.")
    return dtypes_dict


def validate_features(df: pd.DataFrame, required_cols: Optional[List[str]] = None) -> bool:
    """Perform rigorous domain and physical constraint validations on available columns.

    Validations:
    1. Mandatory columns check (if specified).
    2. Numerical data types and absence of inf/nan.
    3. Non-negativity and positive constraints for physical quantities.
    4. Exact/bounded consistency between Degree of Saturation, Volume, and Capacity (Q ~ DS * c) if all present.
    5. Physical timing balance: Green + Red <= Cycle Time, and lost time in [0.0, 15.0]s if all present.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to validate.
    required_cols : list of str, optional
        List of required column names.

    Returns
    -------
    bool
        True if all checks pass.
    """
    anomalies = []

    # 1. Mandatory columns if requested
    if required_cols is not None:
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            anomalies.append(f"Missing mandatory columns: {missing_cols}")

    # 2. Check infinite values
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) > 0 and np.isinf(numeric_df.values).any():
        anomalies.append("Infinite (inf / -inf) values detected in numeric columns.")

    # 3. Physical Non-negativity and strictly positive bounds for present columns
    if "Traffic_Volume" in df.columns and (df["Traffic_Volume"] < 0).any():
        anomalies.append("Negative Traffic_Volume detected.")
    if "Capacity" in df.columns and (df["Capacity"] <= 0).any():
        anomalies.append("Non-positive Capacity detected.")
    if "Degree_of_Saturation" in df.columns and (df["Degree_of_Saturation"] < 0).any():
        anomalies.append("Negative Degree_of_Saturation detected.")
    if "Cycle_Time" in df.columns and (df["Cycle_Time"] <= 0).any():
        anomalies.append("Non-positive Cycle_Time detected.")
    if "Effective_Green_Time" in df.columns and (df["Effective_Green_Time"] <= 0).any():
        anomalies.append("Non-positive Effective_Green_Time detected.")
    if "Red_Time" in df.columns and (df["Red_Time"] <= 0).any():
        anomalies.append("Non-positive Red_Time detected.")
    if "Green_Ratio" in df.columns:
        if (df["Green_Ratio"] <= 0).any() or (df["Green_Ratio"] >= 1.0).any():
            anomalies.append("Green_Ratio out of valid (0.0, 1.0) interval.")
    if "Approach_Lanes" in df.columns and (df["Approach_Lanes"] < 1).any():
        anomalies.append("Approach_Lanes must be at least 1.")

    if "Delay" in df.columns and (df["Delay"] < 0).any():
        anomalies.append("Negative Delay target values detected.")
    if "Queue_Length" in df.columns and (df["Queue_Length"] < 0).any():
        anomalies.append("Negative Queue_Length target values detected.")

    # 4. Physical timing balance: g + r <= C (if all 3 exist)
    if {"Effective_Green_Time", "Red_Time", "Cycle_Time"}.issubset(df.columns):
        timing_sum = df["Effective_Green_Time"] + df["Red_Time"]
        if (timing_sum > df["Cycle_Time"] + 0.5).any():
            max_violation = (timing_sum - df["Cycle_Time"]).max()
            anomalies.append(f"Effective_Green_Time + Red_Time exceeds Cycle_Time by up to {max_violation:.2f}s.")

        lost_time_implied = df["Cycle_Time"] - timing_sum
        if (lost_time_implied < -0.1).any():
            anomalies.append("Negative implied lost time detected (green + red > cycle).")
        if (lost_time_implied > 25.0).any():
            anomalies.append("Implied lost time exceeds 25.0s, indicating implausible signal plan.")

    # 5. Consistency between DS, Volume, and Capacity: Q / c ~ DS (if all 3 exist)
    if {"Traffic_Volume", "Capacity", "Degree_of_Saturation"}.issubset(df.columns):
        calculated_ds = df["Traffic_Volume"] / df["Capacity"]
        ds_discrepancy = np.abs(calculated_ds - df["Degree_of_Saturation"])
        if (ds_discrepancy > 0.08).any():
            max_ds_disc = ds_discrepancy.max()
            anomalies.append(f"Inconsistent DS vs Volume/Capacity relationship (max diff: {max_ds_disc:.4f}).")

    if anomalies:
        for err in anomalies:
            logger.error(f"Validation Error: {err}")
        raise ValueError(f"Feature validation failed:\n - " + "\n - ".join(anomalies))

    logger.info("All traffic domain physical and algebraic validations passed successfully.")
    return True


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "drop",
) -> pd.DataFrame:
    """Handle missing values with explicit reporting and configurable strategies.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to clean.
    strategy : str
        Strategy for missing values: 'drop', 'mean', 'median'. Default is 'drop'.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    total_missing = df.isnull().sum().sum()
    if total_missing == 0:
        return df

    n_initial = len(df)
    missing_rows = df.isnull().any(axis=1).sum()
    pct_missing = (missing_rows / n_initial) * 100

    logger.info(
        f"Missing values detected: {missing_rows} rows ({pct_missing:.2f}%) "
        f"contain missing values. Strategy: '{strategy}'."
    )

    if strategy == "drop":
        if pct_missing > 5.0:
            logger.warning(
                f"Dropping {missing_rows} rows exceeds 5% threshold ({pct_missing:.2f}%). "
                f"Consider verifying the data collection pipeline."
            )
        cleaned = df.dropna().reset_index(drop=True)
    elif strategy == "mean":
        cleaned = df.fillna(df.mean(numeric_only=True)).reset_index(drop=True)
    elif strategy == "median":
        cleaned = df.fillna(df.median(numeric_only=True)).reset_index(drop=True)
    else:
        raise ValueError(f"Unsupported missing value strategy: '{strategy}'. Choose 'drop', 'mean', or 'median'.")

    logger.info(f"Missing value handling complete. Rows remaining: {len(cleaned)} of {n_initial}.")
    return cleaned


def preprocess_data(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    target_cols: Optional[List[str]] = None,
    missing_strategy: str = "drop",
    defer_imputation: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean dataset, validate, and separate input features from target variables.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or mapped dataset.
    feature_cols : list of str, optional
        List of feature column names. If None, selects standard physical predictor
        features (excluding text/metadata columns) or numeric columns.
    target_cols : list of str, optional
        List of target column names. If None, auto-detects 'Delay' and/or 'Queue_Length'.
    missing_strategy : str
        Strategy for handling missing values ('drop', 'mean', 'median').
    defer_imputation : bool
        If True and missing_strategy is 'mean'/'median', preserves feature NaNs so
        imputation is fitted strictly on X_train after train/test split (anti-leakage).

    Returns
    -------
    X : pd.DataFrame
        Feature matrix.
    y : pd.DataFrame
        Target matrix containing present targets.
    """
    cleaned_df = df.copy()

    # Drop exact duplicates if any
    n_before = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
    n_dropped_dup = n_before - len(cleaned_df)
    if n_dropped_dup > 0:
        logger.info(f"Dropped {n_dropped_dup} duplicate rows.")

    # Determine targets
    if target_cols is None:
        standard_possible_targets = ["Delay", "Queue_Length"]
        target_cols = [c for c in standard_possible_targets if c in cleaned_df.columns]

    if not target_cols:
        raise ValueError("No valid target columns found in dataset. Supervised regression requires at least one target.")

    # Determine predictor features (strictly excluding metadata/text columns)
    feature_cols, excluded_meta = select_predictor_columns(cleaned_df, target_cols, feature_cols=feature_cols)
    if excluded_meta:
        logger.info(f"Excluded non-predictor metadata/text columns from X: {excluded_meta}")

    if not feature_cols:
        raise ValueError("No feature columns available after target separation.")

    # Verify no target leakage in features
    for target in target_cols:
        if target in feature_cols:
            raise ValueError(f"Target leakage detected! '{target}' is present in feature_cols.")

    # Normalize text-stored numeric values & comma decimals on active columns
    for col in feature_cols + target_cols:
        if not np.issubdtype(cleaned_df[col].dtype, np.number):
            num_ser, _, unparseable = coerce_numeric_series(cleaned_df[col])
            if unparseable > 0:
                raise TypeError(f"Non-numeric values detected in column '{col}' ({unparseable} unparseable cells).")
            cleaned_df[col] = num_ser

    # Always drop rows with missing target ground truth (never impute targets)
    cleaned_df = cleaned_df.dropna(subset=target_cols).reset_index(drop=True)

    # Handle feature missing values (defer statistical imputation when anti-leakage post-split mode is enabled)
    if missing_strategy == "drop" or not defer_imputation:
        active_subset = cleaned_df[feature_cols + target_cols]
        active_subset = handle_missing_values(active_subset, strategy=missing_strategy)
        cleaned_df = active_subset
    elif missing_strategy not in ("mean", "median"):
        raise ValueError(f"Unsupported missing value strategy: '{missing_strategy}'. Choose 'drop', 'mean', or 'median'.")

    # Validate features against traffic engineering constraints
    validate_features(cleaned_df[feature_cols + target_cols])

    X = cleaned_df[feature_cols].copy()
    y = cleaned_df[target_cols].copy()

    logger.info(f"Preprocessing completed. Features: {list(X.columns)}, Targets: {list(y.columns)}")
    return X, y


def split_and_impute_without_leakage(
    X: pd.DataFrame,
    y: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    missing_strategy: str = "drop",
    chronological: bool = False,
) -> Dict[str, Any]:
    """Split dataset FIRST, then fit imputer strictly on X_train to guarantee zero data leakage.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (may contain NaNs when defer_imputation=True).
    y : pd.DataFrame
        Target matrix (must not contain NaNs).
    test_size : float
        Test fraction (default: 0.20).
    random_state : int
        Random seed for reproducible shuffling (default: 42).
    missing_strategy : str
        'drop', 'mean', or 'median'.
    chronological : bool
        If True, preserves row order (time-ordered split) instead of random shuffle.

    Returns
    -------
    dict
        Splits dict plus 'imputer' (LeakageSafeImputer or None) and 'imputation_counts'.
    """
    if len(X) < 2:
        raise ValueError(f"Dataset terlalu kecil untuk train/test split ({len(X)} baris). Minimal diperlukan 2 baris.")

    if chronological:
        split_idx = max(1, min(len(X) - 1, int(round(len(X) * (1.0 - test_size)))))
        X_train = X.iloc[:split_idx].copy()
        X_test = X.iloc[split_idx:].copy()
        y_train = y.iloc[:split_idx].copy()
        y_test = y.iloc[split_idx:].copy()
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=True
        )
        X_train, X_test = X_train.copy(), X_test.copy()
        y_train, y_test = y_train.copy(), y_test.copy()

    imputer: Optional[LeakageSafeImputer] = None
    imp_train = 0
    imp_test = 0

    if missing_strategy == "drop":
        train_valid = ~X_train.isna().any(axis=1)
        test_valid = ~X_test.isna().any(axis=1)
        X_train, y_train = X_train.loc[train_valid], y_train.loc[train_valid]
        X_test, y_test = X_test.loc[test_valid], y_test.loc[test_valid]
    elif missing_strategy in ("mean", "median"):
        imputer = LeakageSafeImputer(strategy=missing_strategy)
        X_train, imp_train = imputer.fit_transform(X_train)
        X_test, imp_test = imputer.transform(X_test)
    else:
        raise ValueError(f"Unsupported missing_strategy '{missing_strategy}'.")

    result: Dict[str, Any] = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "imputer": imputer,
        "imputation_counts": {"train_imputed": imp_train, "test_imputed": imp_test},
    }
    if "Delay" in y.columns:
        result["y_train_delay"] = y_train["Delay"]
        result["y_test_delay"] = y_test["Delay"]
    if "Queue_Length" in y.columns:
        result["y_train_queue"] = y_train["Queue_Length"]
        result["y_test_queue"] = y_test["Queue_Length"]
    return result


def split_dataset(
    X: pd.DataFrame,
    y: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict[str, Union[pd.DataFrame, pd.Series]]:
    """Split features and targets into reproducible train and test sets.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.DataFrame
        Target matrix.
    test_size : float
        Fraction of data for testing (default: 0.20).
    random_state : int
        Seed for reproducibility (default: 42).

    Returns
    -------
    dict
        Dictionary containing train and test splits for features and each target.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )

    splits: Dict[str, Union[pd.DataFrame, pd.Series]] = {
        "X_train": X_train,
        "X_test": X_test,
    }

    if "Delay" in y.columns:
        splits["y_train_delay"] = y_train["Delay"]
        splits["y_test_delay"] = y_test["Delay"]

    if "Queue_Length" in y.columns:
        splits["y_train_queue"] = y_train["Queue_Length"]
        splits["y_test_queue"] = y_test["Queue_Length"]

    logger.info(
        f"Dataset split: Train={len(X_train)} samples ({1-test_size:.0%}), "
        f"Test={len(X_test)} samples ({test_size:.0%}) with random_state={random_state}."
    )
    return splits


class TrafficInputTransformer:
    """Reusable preprocessing and validation transformer for inference and prediction.

    Ensures that new input data (single record or batch) adheres to standard feature ordering,
    strict numerical types, non-null/non-inf integrity, and physical traffic engineering bounds.
    """

    DEFAULT_FEATURES = [
        "Traffic_Volume",
        "Capacity",
        "Degree_of_Saturation",
        "Cycle_Time",
        "Effective_Green_Time",
        "Red_Time",
        "Green_Ratio",
        "Approach_Lanes",
    ]

    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
        imputer_stats: Optional[Dict[str, float]] = None,
    ):
        """Initialize transformer with target feature list, configuration, and optional train-fitted imputer stats."""
        self.feature_names = list(feature_names) if feature_names is not None else list(self.DEFAULT_FEATURES)
        self.imputer_stats: Optional[Dict[str, float]] = dict(imputer_stats) if imputer_stats is not None else None
        self.config = config or {
            "validation_rules": "Strict traffic physical bounds",
            "scaling": "None (Tree-based invariance)",
            "allow_nan": bool(self.imputer_stats),
            "allow_inf": False,
        }

    def fit(self, X: Any, y: Any = None) -> "TrafficInputTransformer":
        """Fit transformer (extract feature names if DataFrame provided)."""
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
        return self

    def transform(self, X: Union[pd.DataFrame, pd.Series, dict, List[dict]]) -> pd.DataFrame:
        """Validate and transform input into clean, ordered DataFrame for model inference."""
        return self.validate_and_transform(X)

    def validate_and_transform(
        self,
        input_data: Union[pd.DataFrame, pd.Series, dict, List[dict]],
    ) -> pd.DataFrame:
        """Validate and align feature columns to strict model input schema without mutating source data.

        Supports valid feature subsets (e.g., models trained on < 8 features),
        text-formatted numbers, comma decimals (e.g. '0,85'), and optional frozen
        training-set imputation statistics (preventing inference leakage).
        """
        # 1. Convert to DataFrame copy without modifying caller's data
        if isinstance(input_data, pd.DataFrame):
            df = input_data.copy()
        elif isinstance(input_data, pd.Series):
            df = pd.DataFrame([input_data.to_dict()])
        elif isinstance(input_data, dict):
            df = pd.DataFrame([input_data.copy()])
        elif isinstance(input_data, list) and all(isinstance(x, dict) for x in input_data):
            df = pd.DataFrame([x.copy() for x in input_data])
        else:
            raise TypeError(
                f"Unsupported input type '{type(input_data)}'. Expected pd.DataFrame, pd.Series, dict, or list of dicts."
            )

        if len(df) == 0:
            raise ValueError("Input data is empty (0 records).")

        # 2. Check required feature columns
        missing_cols = [col for col in self.feature_names if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Input data is missing required feature column(s): {missing_cols}. "
                f"Expected features: {self.feature_names}"
            )

        # 3. Select strictly the expected features in exact order
        ordered_df = df[self.feature_names].copy()

        # 4. Normalize numeric types (including text numbers & Indonesian comma decimals)
        non_numeric = []
        for col in self.feature_names:
            if not np.issubdtype(ordered_df[col].dtype, np.number):
                num_ser, _, unparseable = coerce_numeric_series(ordered_df[col])
                if unparseable > 0:
                    non_numeric.append(col)
                else:
                    ordered_df[col] = num_ser

        if non_numeric:
            raise TypeError(f"Non-numeric values detected in column(s): {non_numeric}. All features must be numeric.")

        # 5. Handle null / NaN values (apply frozen training imputer stats if paired; else reject strictly)
        null_counts = ordered_df.isnull().sum()
        if null_counts.any():
            if getattr(self, "imputer_stats", None):
                for col in self.feature_names:
                    if ordered_df[col].isna().any() and col in self.imputer_stats:
                        ordered_df[col] = ordered_df[col].fillna(self.imputer_stats[col])
            still_null = ordered_df.isnull().sum()
            if still_null.any():
                missing_dict = still_null[still_null > 0].to_dict()
                raise ValueError(
                    f"Input features contain missing/NaN values in columns: {missing_dict}. "
                    f"Prediction engine requires complete, valid input records."
                )

        # 6. Check infinite values
        if np.isinf(ordered_df.values).any():
            raise ValueError("Input features contain infinite (inf / -inf) values.")

        # 7. Physical Traffic Engineering Bounds Validation (subset-safe guards)
        anomalies = []
        if "Traffic_Volume" in ordered_df.columns and (ordered_df["Traffic_Volume"] < 0).any():
            anomalies.append("Traffic_Volume cannot be negative (< 0).")
        if "Capacity" in ordered_df.columns and (ordered_df["Capacity"] <= 0).any():
            anomalies.append("Capacity must be strictly positive (> 0).")
        if "Degree_of_Saturation" in ordered_df.columns and (ordered_df["Degree_of_Saturation"] < 0).any():
            anomalies.append("Degree_of_Saturation cannot be negative (< 0).")
        if "Cycle_Time" in ordered_df.columns and (ordered_df["Cycle_Time"] <= 0).any():
            anomalies.append("Cycle_Time must be strictly positive (> 0).")
        if "Effective_Green_Time" in ordered_df.columns and (ordered_df["Effective_Green_Time"] <= 0).any():
            anomalies.append("Effective_Green_Time must be strictly positive (> 0).")
        if "Red_Time" in ordered_df.columns and (ordered_df["Red_Time"] <= 0).any():
            anomalies.append("Red_Time must be strictly positive (> 0).")
        if "Green_Ratio" in ordered_df.columns:
            if (ordered_df["Green_Ratio"] <= 0).any() or (ordered_df["Green_Ratio"] >= 1.0).any():
                anomalies.append("Green_Ratio must be strictly within (0.0, 1.0).")
        if "Approach_Lanes" in ordered_df.columns and (ordered_df["Approach_Lanes"] < 1).any():
            anomalies.append("Approach_Lanes must be at least 1.")

        # Signal timing balance (only when all 3 timing columns are present in feature subset)
        if {"Effective_Green_Time", "Red_Time", "Cycle_Time"}.issubset(ordered_df.columns):
            timing_sum = ordered_df["Effective_Green_Time"] + ordered_df["Red_Time"]
            if (timing_sum > ordered_df["Cycle_Time"] + 0.5).any():
                max_viol = (timing_sum - ordered_df["Cycle_Time"]).max()
                anomalies.append(f"Effective_Green_Time + Red_Time exceeds Cycle_Time by up to {max_viol:.2f}s.")

            lost_time = ordered_df["Cycle_Time"] - timing_sum
            if (lost_time < -0.1).any():
                anomalies.append("Negative implied lost time detected (green + red > cycle).")
            if (lost_time > 25.0).any():
                anomalies.append("Implied lost time exceeds 25.0s, indicating implausible signal timing plan.")

        if anomalies:
            raise ValueError("Input domain validation failed:\n - " + "\n - ".join(anomalies))

        return ordered_df

    def validate_and_transform_with_report(
        self,
        df: pd.DataFrame,
        missing_strategy: str = "drop",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, DatasetCleaningReport]:
        """Safely clean and validate a batch DataFrame for inference with row quarantine.

        Returns
        -------
        (valid_ordered_features_df, valid_source_rows_df, cleaning_report)
        """
        missing_cols = [col for col in self.feature_names if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Input data is missing required feature column(s): {missing_cols}. "
                f"Expected features: {self.feature_names}"
            )

        cleaned_df, report = clean_dataset_with_report(
            df,
            feature_cols=list(self.feature_names),
            target_cols=[],
            missing_strategy=missing_strategy,
            drop_duplicates=False,
            quarantine_invalid_rows=True,
            defer_feature_imputation=False,
            check_ds_consistency=False,
        )
        if cleaned_df.empty:
            return pd.DataFrame(columns=self.feature_names), cleaned_df, report

        X_clean = self.validate_and_transform(cleaned_df[self.feature_names])
        return X_clean, cleaned_df, report

    def get_config(self) -> Dict[str, Any]:
        """Return transformer configuration details."""
        cfg = {
            "feature_names": self.feature_names,
            "config": self.config,
        }
        if getattr(self, "imputer_stats", None):
            cfg["imputer_stats"] = dict(self.imputer_stats)
        return cfg

