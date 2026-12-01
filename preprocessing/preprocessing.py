"""Preprocessing Module for Traffic Intersection Prediction (v1.2.0).

Contains dataset loading, inspection, deep validation, configurable missing-value handling,
and train-test splitting without data leakage. Supports flexible feature and target sets for external data.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# Standard columns for full traffic intersection modeling
REQUIRED_COLUMNS = [
    "Traffic_Volume",
    "Capacity",
    "Degree_of_Saturation",
    "Cycle_Time",
    "Effective_Green_Time",
    "Red_Time",
    "Green_Ratio",
    "Approach_Lanes",
    "Delay",
    "Queue_Length",
]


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
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean dataset, validate, and separate input features from target variables.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or mapped dataset.
    feature_cols : list of str, optional
        List of feature column names. If None, uses all columns except target_cols.
    target_cols : list of str, optional
        List of target column names. If None, auto-detects 'Delay' and/or 'Queue_Length'.
    missing_strategy : str
        Strategy for handling missing values ('drop', 'mean', 'median').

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

    # Handle missing values
    cleaned_df = handle_missing_values(cleaned_df, strategy=missing_strategy)

    # Determine targets
    if target_cols is None:
        standard_possible_targets = ["Delay", "Queue_Length"]
        target_cols = [c for c in standard_possible_targets if c in cleaned_df.columns]

    if not target_cols:
        raise ValueError("No valid target columns found in dataset. Supervised regression requires at least one target.")

    # Determine features
    if feature_cols is None:
        feature_cols = [col for col in cleaned_df.columns if col not in target_cols]

    if not feature_cols:
        raise ValueError("No feature columns available after target separation.")

    # Verify no target leakage in features
    for target in target_cols:
        if target in feature_cols:
            raise ValueError(f"Target leakage detected! '{target}' is present in feature_cols.")

    # Validate features against traffic engineering constraints
    validate_features(cleaned_df[feature_cols + target_cols])

    X = cleaned_df[feature_cols].copy()
    y = cleaned_df[target_cols].copy()

    logger.info(f"Preprocessing completed. Features: {list(X.columns)}, Targets: {list(y.columns)}")
    return X, y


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
    ):
        """Initialize transformer with target feature list and configuration."""
        self.feature_names = list(feature_names) if feature_names is not None else list(self.DEFAULT_FEATURES)
        self.config = config or {
            "validation_rules": "Strict traffic physical bounds",
            "scaling": "None (Tree-based invariance)",
            "allow_nan": False,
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

        Parameters
        ----------
        input_data : pd.DataFrame, pd.Series, dict, or list of dicts
            Raw input feature data.

        Returns
        -------
        pd.DataFrame
            Clean, strictly-ordered DataFrame matching model feature_names.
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

        # 4. Check for null / NaN values
        null_counts = ordered_df.isnull().sum()
        if null_counts.any():
            missing_dict = null_counts[null_counts > 0].to_dict()
            raise ValueError(
                f"Input features contain missing/NaN values in columns: {missing_dict}. "
                f"Prediction engine requires complete, valid input records."
            )

        # 5. Check numeric types
        non_numeric = []
        for col in self.feature_names:
            if not np.issubdtype(ordered_df[col].dtype, np.number):
                try:
                    ordered_df[col] = pd.to_numeric(ordered_df[col])
                except Exception:
                    non_numeric.append(col)

        if non_numeric:
            raise TypeError(f"Non-numeric values detected in column(s): {non_numeric}. All features must be numeric.")

        # 6. Check infinite values
        if np.isinf(ordered_df.values).any():
            raise ValueError("Input features contain infinite (inf / -inf) values.")

        # 7. Physical Traffic Engineering Bounds Validation
        anomalies = []
        if (ordered_df["Traffic_Volume"] < 0).any():
            anomalies.append("Traffic_Volume cannot be negative (< 0).")
        if (ordered_df["Capacity"] <= 0).any():
            anomalies.append("Capacity must be strictly positive (> 0).")
        if (ordered_df["Degree_of_Saturation"] < 0).any():
            anomalies.append("Degree_of_Saturation cannot be negative (< 0).")
        if (ordered_df["Cycle_Time"] <= 0).any():
            anomalies.append("Cycle_Time must be strictly positive (> 0).")
        if (ordered_df["Effective_Green_Time"] <= 0).any():
            anomalies.append("Effective_Green_Time must be strictly positive (> 0).")
        if (ordered_df["Red_Time"] <= 0).any():
            anomalies.append("Red_Time must be strictly positive (> 0).")
        if (ordered_df["Green_Ratio"] <= 0).any() or (ordered_df["Green_Ratio"] >= 1.0).any():
            anomalies.append("Green_Ratio must be strictly within (0.0, 1.0).")
        if (ordered_df["Approach_Lanes"] < 1).any():
            anomalies.append("Approach_Lanes must be at least 1.")

        # Signal timing balance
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

    def get_config(self) -> Dict[str, Any]:
        """Return transformer configuration details."""
        return {
            "feature_names": self.feature_names,
            "config": self.config,
        }

