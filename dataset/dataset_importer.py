"""Dataset Importer Module for Traffic Intersection Prediction (v1.2.0).

Handles reading and inspecting traffic intersection datasets from diverse sources:
- CSV files (with automatic encoding detection: utf-8, utf-8-sig, latin1, cp1252, etc.)
- Excel XLSX files (with optional sheet selection)
- Provides metadata extraction, data inspection, descriptive statistics, duplicate/missing/inf checks.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_CSV_EXTENSIONS = {".csv", ".txt"}
SUPPORTED_EXCEL_EXTENSIONS = {".xlsx", ".xls"}
COMMON_ENCODINGS = ["utf-8", "utf-8-sig", "latin1", "cp1252", "iso-8859-1"]


def detect_file_format(file_path: Union[str, Path]) -> str:
    """Detect whether a file is CSV, Excel XLSX, or unsupported format.

    Parameters
    ----------
    file_path : str or Path
        Path to dataset file.

    Returns
    -------
    str
        'csv' or 'excel'.

    Raises
    ------
    FileNotFoundError
        If file does not exist.
    ValueError
        If file extension is unsupported.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path.resolve()}")

    ext = path.suffix.lower()
    if ext in SUPPORTED_CSV_EXTENSIONS:
        return "csv"
    elif ext in SUPPORTED_EXCEL_EXTENSIONS:
        return "excel"
    else:
        raise ValueError(
            f"Unsupported file format '{ext}' for file: {path.name}. "
            f"Supported extensions are CSV: {SUPPORTED_CSV_EXTENSIONS} or Excel: {SUPPORTED_EXCEL_EXTENSIONS}."
        )


def load_csv(
    file_path: Union[str, Path],
    encoding: Optional[str] = None,
    delimiter: Optional[str] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Load dataset from a CSV file with robust encoding and delimiter handling.

    Parameters
    ----------
    file_path : str or Path
        Path to CSV file.
    encoding : str, optional
        Specific encoding to use. If None, tries common encodings automatically.
    delimiter : str, optional
        Specific delimiter. If None, auto-detected by pandas.
    kwargs : Any
        Additional arguments passed to pd.read_csv.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path.resolve()}")

    encodings_to_try = [encoding] if encoding else COMMON_ENCODINGS
    last_err = None

    for enc in encodings_to_try:
        try:
            logger.info(f"Attempting to read CSV '{path.name}' with encoding '{enc}'...")
            if delimiter is None:
                # Deterministic header-first delimiter detection (safe for ';' CSVs with ',' decimals)
                first_line = ""
                with open(path, "r", encoding=enc) as fh:
                    for line in fh:
                        if line.strip():
                            first_line = line.strip()
                            break
                n_semi = first_line.count(";")
                n_comma = first_line.count(",")
                n_tab = first_line.count("\t")
                if n_semi > n_comma and n_semi >= 1:
                    df = pd.read_csv(path, encoding=enc, sep=";", **kwargs)
                elif n_tab > max(n_comma, n_semi) and n_tab >= 1:
                    df = pd.read_csv(path, encoding=enc, sep="\t", **kwargs)
                elif n_comma >= 1:
                    df = pd.read_csv(path, encoding=enc, sep=",", **kwargs)
                else:
                    df = pd.read_csv(path, encoding=enc, sep=None, engine="python", **kwargs)
            else:
                df = pd.read_csv(path, encoding=enc, delimiter=delimiter, **kwargs)
            logger.info(f"Successfully loaded CSV '{path.name}' ({len(df)} rows, {len(df.columns)} cols).")
            return df
        except (UnicodeDecodeError, pd.errors.ParserError) as err:
            last_err = err
            continue

    raise ValueError(
        f"Failed to read CSV '{path.name}' using encodings {encodings_to_try}. "
        f"Last error: {last_err}"
    )


def load_excel(
    file_path: Union[str, Path],
    sheet_name: Optional[Union[str, int]] = 0,
    **kwargs: Any,
) -> pd.DataFrame:
    """Load dataset from an Excel XLSX file with sheet selection support.

    Parameters
    ----------
    file_path : str or Path
        Path to Excel file.
    sheet_name : str or int, optional
        Sheet name or 0-indexed position (default: 0).
    kwargs : Any
        Additional arguments passed to pd.read_excel.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path.resolve()}")

    try:
        excel_file = pd.ExcelFile(path, engine="openpyxl")
        available_sheets = excel_file.sheet_names

        # Validate requested sheet
        if isinstance(sheet_name, str) and sheet_name not in available_sheets:
            raise ValueError(
                f"Sheet '{sheet_name}' not found in Excel file '{path.name}'. "
                f"Available sheets: {available_sheets}"
            )

        df = pd.read_excel(excel_file, sheet_name=sheet_name, **kwargs)
        logger.info(
            f"Successfully loaded Excel '{path.name}' [Sheet: '{sheet_name}'] "
            f"({len(df)} rows, {len(df.columns)} cols)."
        )
        return df
    except Exception as err:
        logger.error(f"Error reading Excel file '{path.name}': {err}")
        raise


def load_dataset(
    file_path: Union[str, Path],
    sheet_name: Optional[Union[str, int]] = 0,
    encoding: Optional[str] = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Universal dataset loader supporting both CSV and Excel XLSX files.

    Parameters
    ----------
    file_path : str or Path
        Path to file.
    sheet_name : str or int, optional
        Used only for Excel files (default: 0).
    encoding : str, optional
        Used only for CSV files.
    kwargs : Any
        Additional arguments passed to the underlying loader.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    fmt = detect_file_format(file_path)
    if fmt == "csv":
        return load_csv(file_path, encoding=encoding, **kwargs)
    elif fmt == "excel":
        return load_excel(file_path, sheet_name=sheet_name, **kwargs)
    else:
        raise ValueError(f"Unrecognized file format: {fmt}")


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspect dataset structure, column data types, missing, duplicate, and infinite values.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to inspect.

    Returns
    -------
    dict
        Inspection summary.
    """
    num_rows, num_cols = df.shape
    columns = df.columns.tolist()
    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}

    # Missing values
    missing_series = df.isnull().sum()
    missing_dict = {str(col): int(count) for col, count in missing_series.items() if count > 0}
    total_missing = int(missing_series.sum())

    # Duplicates
    num_duplicates = int(df.duplicated().sum())

    # Infinite values in numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_dict = {}
    if len(numeric_cols) > 0:
        for col in numeric_cols:
            inf_count = int(np.isinf(df[col]).sum())
            if inf_count > 0:
                inf_dict[str(col)] = inf_count

    total_inf = sum(inf_dict.values())

    inspection = {
        "num_rows": num_rows,
        "num_cols": num_cols,
        "columns": columns,
        "dtypes": dtypes,
        "total_missing_values": total_missing,
        "missing_by_column": missing_dict,
        "num_duplicates": num_duplicates,
        "total_infinite_values": total_inf,
        "infinite_by_column": inf_dict,
    }

    logger.info(
        f"Dataset Inspection: {num_rows} rows x {num_cols} cols | "
        f"Missing: {total_missing} | Duplicates: {num_duplicates} | Infs: {total_inf}"
    )
    return inspection


def get_dataset_metadata(df: pd.DataFrame, file_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Extract comprehensive metadata including descriptive statistics and numerical ranges.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset.
    file_path : str or Path, optional
        Source file path.

    Returns
    -------
    dict
        Metadata dictionary.
    """
    inspection = inspect_dataset(df)

    # Descriptive statistics for numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    stats = {}
    if len(numeric_df.columns) > 0:
        desc = numeric_df.describe().to_dict()
        for col, col_stats in desc.items():
            stats[str(col)] = {
                "min": round(float(col_stats.get("min", 0.0)), 3),
                "max": round(float(col_stats.get("max", 0.0)), 3),
                "mean": round(float(col_stats.get("mean", 0.0)), 3),
                "std": round(float(col_stats.get("std", 0.0)), 3),
                "median": round(float(numeric_df[col].median()), 3),
            }

    metadata = {
        "file_name": Path(file_path).name if file_path else "in_memory_dataframe",
        "file_path": str(Path(file_path).resolve()) if file_path else None,
        "shape": {"rows": inspection["num_rows"], "columns": inspection["num_cols"]},
        "columns": inspection["columns"],
        "dtypes": inspection["dtypes"],
        "data_quality": {
            "total_missing": inspection["total_missing_values"],
            "missing_by_column": inspection["missing_by_column"],
            "num_duplicates": inspection["num_duplicates"],
            "total_infinite": inspection["total_infinite_values"],
            "infinite_by_column": inspection["infinite_by_column"],
        },
        "descriptive_statistics": stats,
    }
    return metadata
