"""Dataset Schema Mapper and Compatibility Module (v1.2.0).

Maps diverse external traffic dataset column naming conventions to standard project schemas.
Provides:
- Column normalization and fuzzy/alias matching with confidence scoring.
- Ambiguity detection and candidate conflict alerts.
- Manual mapping override.
- Strict unit validation (refusing blind conversion of kendaraan/jam to smp/jam).
- Comprehensive Compatibility Reporting (FULLY_COMPATIBLE, PARTIALLY_COMPATIBLE, NOT_COMPATIBLE).
"""

import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Standard Project Schema
STANDARD_FEATURE_COLUMNS = [
    "Traffic_Volume",
    "Capacity",
    "Degree_of_Saturation",
    "Cycle_Time",
    "Effective_Green_Time",
    "Red_Time",
    "Green_Ratio",
    "Approach_Lanes",
]

STANDARD_TARGET_COLUMNS = [
    "Delay",
    "Queue_Length",
]

ALL_STANDARD_COLUMNS = STANDARD_FEATURE_COLUMNS + STANDARD_TARGET_COLUMNS

# Standard Units Dictionary
STANDARD_UNITS = {
    "Traffic_Volume": "smp/jam",
    "Capacity": "smp/jam",
    "Degree_of_Saturation": "rasio",
    "Cycle_Time": "detik",
    "Effective_Green_Time": "detik",
    "Red_Time": "detik",
    "Green_Ratio": "rasio",
    "Approach_Lanes": "lajur",
    "Delay": "detik/smp",
    "Queue_Length": "meter",
}

# Known Aliases Dictionary
COLUMN_ALIASES: Dict[str, List[str]] = {
    "Traffic_Volume": [
        "traffic_volume",
        "volume",
        "traffic_flow",
        "flow_rate",
        "vehicle_volume",
        "q",
        "vol",
        "traffic_vol",
        "arus_lalu_lintas",
        "volume_lalu_lintas",
    ],
    "Capacity": [
        "capacity",
        "approach_capacity",
        "traffic_capacity",
        "c",
        "cap",
        "lane_capacity",
        "kapasitas",
        "kapasitas_pendekat",
    ],
    "Degree_of_Saturation": [
        "degree_of_saturation",
        "saturation_degree",
        "saturation_ratio",
        "ds",
        "x",
        "vc_ratio",
        "v_c_ratio",
        "derajat_kejenuhan",
    ],
    "Cycle_Time": [
        "cycle_time",
        "cycle_length",
        "signal_cycle",
        "cycle",
        "c_time",
        "waktu_siklus",
        "siklus",
    ],
    "Effective_Green_Time": [
        "effective_green_time",
        "green_time",
        "effective_green",
        "green",
        "g_time",
        "waktu_hijau",
        "hijau_efektif",
    ],
    "Red_Time": [
        "red_time",
        "red_duration",
        "red",
        "r_time",
        "waktu_merah",
        "merah",
    ],
    "Green_Ratio": [
        "green_ratio",
        "effective_green_ratio",
        "green_proportion",
        "g_c",
        "g_over_c",
        "rasio_hijau",
    ],
    "Approach_Lanes": [
        "approach_lanes",
        "number_of_lanes",
        "lanes",
        "lane_count",
        "num_lanes",
        "lajur",
        "jumlah_lajur",
    ],
    "Delay": [
        "delay",
        "average_delay",
        "control_delay",
        "delay_time",
        "avg_delay",
        "tundaan",
        "tundaan_rata_rata",
    ],
    "Queue_Length": [
        "queue_length",
        "queue",
        "average_queue_length",
        "queue_distance",
        "avg_queue",
        "panjang_antrean",
        "antrean",
    ],
}


def normalize_column_name(col_name: str) -> str:
    """Normalize column name for robust matching.

    Converts to lowercase, removes leading/trailing spaces, and collapses punctuation/spaces to single underscores.

    Parameters
    ----------
    col_name : str
        Raw column name.

    Returns
    -------
    str
        Normalized string.
    """
    cleaned = str(col_name).strip().lower()
    # Replace non-alphanumeric characters with single underscore
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    # Strip leading/trailing underscores
    cleaned = cleaned.strip("_")
    return cleaned


def suggest_column_mapping(
    raw_columns: List[str],
    manual_mapping: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Suggest mapping from raw dataset columns to standard project columns.

    Parameters
    ----------
    raw_columns : list of str
        List of raw column names from input dataset.
    manual_mapping : dict of {str: str}, optional
        Explicit mapping from standard_name to raw_name, or raw_name to standard_name.

    Returns
    -------
    dict
        Structured mapping dictionary with keys:
        - 'standard_to_raw': Dict[str, str] (validated 1-to-1 mapping)
        - 'raw_to_standard': Dict[str, str]
        - 'confidence': Dict[str, str] ('MANUAL', 'EXACT', 'HIGH_ALIAS', 'AMBIGUOUS')
        - 'unmatched_standard_features': List[str]
        - 'unmatched_standard_targets': List[str]
        - 'ambiguous_columns': Dict[str, List[str]] (conflicting candidate raw columns)
        - 'unmapped_raw_columns': List[str]
    """
    normalized_raw_map = {col: normalize_column_name(col) for col in raw_columns}
    norm_to_original: Dict[str, List[str]] = {}
    for orig, norm in normalized_raw_map.items():
        norm_to_original.setdefault(norm, []).append(orig)

    standard_to_raw: Dict[str, str] = {}
    raw_to_standard: Dict[str, str] = {}
    confidence: Dict[str, str] = {}
    ambiguous: Dict[str, List[str]] = {}

    # 1. Process manual mapping overrides first if provided
    if manual_mapping:
        for k, v in manual_mapping.items():
            # Support both {standard: raw} and {raw: standard}
            if k in ALL_STANDARD_COLUMNS and v in raw_columns:
                std_col, raw_col = k, v
            elif v in ALL_STANDARD_COLUMNS and k in raw_columns:
                std_col, raw_col = v, k
            else:
                logger.warning(f"Ignored invalid manual mapping entry: {k} -> {v}")
                continue

            standard_to_raw[std_col] = raw_col
            raw_to_standard[raw_col] = std_col
            confidence[std_col] = "MANUAL"

    # 2. Automated matching for remaining standard columns
    for std_col in ALL_STANDARD_COLUMNS:
        if std_col in standard_to_raw:
            continue

        norm_std = normalize_column_name(std_col)
        candidates: List[str] = []

        # Check exact normalized match
        if norm_std in norm_to_original:
            for orig in norm_to_original[norm_std]:
                if orig not in raw_to_standard and orig not in candidates:
                    candidates.append(orig)

        # Check known alias list as well to detect potential ambiguity
        if std_col in COLUMN_ALIASES:
            for alias in COLUMN_ALIASES[std_col]:
                norm_alias = normalize_column_name(alias)
                if norm_alias in norm_to_original:
                    for orig in norm_to_original[norm_alias]:
                        if orig not in raw_to_standard and orig not in candidates:
                            candidates.append(orig)

        # Evaluate candidate matches
        if len(candidates) == 1:
            matched_raw = candidates[0]
            standard_to_raw[std_col] = matched_raw
            raw_to_standard[matched_raw] = std_col
            match_type = "EXACT" if normalize_column_name(matched_raw) == norm_std else "HIGH_ALIAS"
            confidence[std_col] = match_type
        elif len(candidates) > 1:
            ambiguous[std_col] = candidates
            confidence[std_col] = "AMBIGUOUS"

    # Identify unmatched standard columns
    unmatched_features = [c for c in STANDARD_FEATURE_COLUMNS if c not in standard_to_raw]
    unmatched_targets = [c for c in STANDARD_TARGET_COLUMNS if c not in standard_to_raw]
    unmapped_raw = [c for c in raw_columns if c not in raw_to_standard]

    return {
        "standard_to_raw": standard_to_raw,
        "raw_to_standard": raw_to_standard,
        "confidence": confidence,
        "unmatched_standard_features": unmatched_features,
        "unmatched_standard_targets": unmatched_targets,
        "ambiguous_columns": ambiguous,
        "unmapped_raw_columns": unmapped_raw,
    }


def validate_mapping(
    mapping: Dict[str, str],
    raw_columns: List[str],
) -> Dict[str, Any]:
    """Validate that specified mapping is technically sound and non-ambiguous.

    Parameters
    ----------
    mapping : dict of {standard_col: raw_col}
        Mapping to validate.
    raw_columns : list of str
        List of raw columns available in dataset.

    Returns
    -------
    dict
        Validation report with 'is_valid', 'errors', 'warnings'.
    """
    errors = []
    warnings = []

    used_raw = set()
    for std_col, raw_col in mapping.items():
        if std_col not in ALL_STANDARD_COLUMNS:
            errors.append(f"Target column '{std_col}' is not part of standard schema.")
        if raw_col not in raw_columns:
            errors.append(f"Source column '{raw_col}' does not exist in dataset columns.")
        if raw_col in used_raw:
            errors.append(f"Duplicate mapping conflict: source column '{raw_col}' mapped to multiple standards.")
        used_raw.add(raw_col)

    missing_targets = [t for t in STANDARD_TARGET_COLUMNS if t not in mapping]
    if len(missing_targets) == len(STANDARD_TARGET_COLUMNS):
        errors.append("Neither 'Delay' nor 'Queue_Length' target is mapped. Cannot perform supervised learning.")
    elif missing_targets:
        warnings.append(f"Target '{missing_targets[0]}' is unmapped. Single-target modeling only.")

    missing_features = [f for f in STANDARD_FEATURE_COLUMNS if f not in mapping]
    if missing_features:
        warnings.append(f"{len(missing_features)} standard features unmapped: {missing_features}")

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "mapped_count": len(mapping),
    }


def apply_mapping(
    df: pd.DataFrame,
    mapping: Dict[str, str],
) -> pd.DataFrame:
    """Apply schema mapping to DataFrame, renaming matched raw columns to standard names.

    DOES NOT invent missing features or targets.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    mapping : dict of {standard_col: raw_col}
        Verified mapping.

    Returns
    -------
    pd.DataFrame
        New DataFrame with mapped columns renamed to standard names.
    """
    # Invert mapping to {raw: standard}
    rename_dict = {raw_col: std_col for std_col, raw_col in mapping.items() if raw_col in df.columns}
    mapped_df = df.rename(columns=rename_dict).copy()
    logger.info(f"Renamed {len(rename_dict)} columns to project standard schema.")
    return mapped_df


def validate_units(
    declared_units: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Validate declared column units against project standard units.

    Refuses blind automatic conversion (e.g. vehicle/hr != smp/hr, observed green != effective green).

    Parameters
    ----------
    declared_units : dict of {standard_column_name: unit_string}, optional
        Declared units for columns.

    Returns
    -------
    dict
        Audit of units with 'status', 'unit_report', 'warnings'.
    """
    if declared_units is None:
        declared_units = {}

    unit_audit = {}
    warnings = []

    for col in ALL_STANDARD_COLUMNS:
        declared = declared_units.get(col, "UNKNOWN").strip().lower()
        std_unit = STANDARD_UNITS[col]

        if declared == "unknown":
            unit_audit[col] = {
                "standard_unit": std_unit,
                "declared_unit": "UNKNOWN",
                "status": "UNVERIFIED",
            }
            warnings.append(f"Column '{col}' unit is UNKNOWN (standard: '{std_unit}').")
        elif declared in [std_unit.lower(), "pcu/h", "pcu/hr", "pcu/hour", "pcu", "smp", "s", "sec", "detik", "m", "meter"]:
            unit_audit[col] = {
                "standard_unit": std_unit,
                "declared_unit": declared,
                "status": "COMPATIBLE",
            }
        else:
            # Detect critical unit discrepancies
            if col in ["Traffic_Volume", "Capacity"] and "kendaraan" in declared:
                status = "POTENTIAL_MISMATCH"
                msg = f"'{col}' declared as '{declared}' (kendaraan/jam). Project standard requires 'smp/jam' (pcu/hr). Conversion requires passenger car equivalent (emp/pce) calibration."
                warnings.append(msg)
            elif col in ["Cycle_Time", "Effective_Green_Time", "Red_Time"] and ("min" in declared or "menit" in declared):
                status = "POTENTIAL_MISMATCH"
                msg = f"'{col}' declared in minutes ({declared}). Standard requires seconds (detik)."
                warnings.append(msg)
            else:
                status = "UNVERIFIED_CUSTOM"
                warnings.append(f"'{col}' unit declared as '{declared}'. Please verify consistency with standard '{std_unit}'.")

            unit_audit[col] = {
                "standard_unit": std_unit,
                "declared_unit": declared,
                "status": status,
            }

    return {
        "unit_audit": unit_audit,
        "warnings": warnings,
        "has_critical_mismatch": any(info["status"] == "POTENTIAL_MISMATCH" for info in unit_audit.values()),
    }


def generate_compatibility_report(
    df: pd.DataFrame,
    dataset_name: str = "dataset",
    source_type: str = "external",
    manual_mapping: Optional[Dict[str, str]] = None,
    declared_units: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Analyze dataset compatibility against project standards and return comprehensive audit report.

    Determines compatibility status:
    - FULLY COMPATIBLE: All 8 standard features and both targets present without unresolved ambiguity.
    - PARTIALLY COMPATIBLE: At least 1 target present and sufficient features (>= 4) for restricted modeling.
    - NOT COMPATIBLE: No valid targets present, or < 3 features, or unresolvable ambiguities.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to analyze.
    dataset_name : str
        Dataset identifier or file name.
    source_type : str
        Source tag ('synthetic', 'external', 'empirical').
    manual_mapping : dict, optional
        User manual column mapping.
    declared_units : dict, optional
        Declared units dictionary.

    Returns
    -------
    dict
        Comprehensive compatibility report dictionary.
    """
    raw_columns = df.columns.tolist()
    num_rows, num_cols = df.shape

    # 1. Suggest column mapping
    mapping_res = suggest_column_mapping(raw_columns, manual_mapping=manual_mapping)
    std_to_raw = mapping_res["standard_to_raw"]
    ambiguous = mapping_res["ambiguous_columns"]

    # 2. Check data quality
    num_duplicates = int(df.duplicated().sum())
    null_counts = int(df.isnull().sum().sum())
    numeric_df = df.select_dtypes(include=["number"])
    num_infs = int(np.isinf(numeric_df.values).sum()) if len(numeric_df.columns) > 0 else 0

    # 3. Unit validation
    unit_res = validate_units(declared_units)

    # 4. Check available features and targets
    available_features = [f for f in STANDARD_FEATURE_COLUMNS if f in std_to_raw]
    missing_features = [f for f in STANDARD_FEATURE_COLUMNS if f not in std_to_raw]
    available_targets = [t for t in STANDARD_TARGET_COLUMNS if t in std_to_raw]
    missing_targets = [t for t in STANDARD_TARGET_COLUMNS if t not in std_to_raw]

    # 5. Determine Compatibility Status
    if ambiguous:
        status = "NOT COMPATIBLE"
        recommendation = f"Resolve ambiguous column candidates before modeling: {ambiguous}"
    elif len(available_targets) == 0:
        status = "NOT COMPATIBLE"
        recommendation = "Dataset contains zero supervised learning targets (neither 'Delay' nor 'Queue_Length'). Cannot run predictive modeling."
    elif len(available_features) < 3:
        status = "NOT COMPATIBLE"
        recommendation = f"Dataset has only {len(available_features)} usable traffic features. At least 3 operational features required."
    elif len(missing_features) == 0 and len(missing_targets) == 0:
        status = "FULLY COMPATIBLE"
        recommendation = "Dataset satisfies all schema requirements. Full dual-target comparative experiments supported."
    else:
        status = "PARTIALLY COMPATIBLE"
        recommendation = (
            f"Dataset is partially compatible (Targets available: {available_targets}; "
            f"Missing features: {missing_features}). Restricted single-target or reduced-feature modeling supported."
        )

    # Explicit scenario flags (preserve existing `status` contract for backward compatibility)
    inference_ready = (not bool(ambiguous)) and (len(missing_features) == 0)
    training_ready = (not bool(ambiguous)) and (len(available_targets) >= 1) and (len(available_features) >= 3)
    if training_ready:
        scenario_detected = "A_TRAINING_AND_EVALUATION"
    elif inference_ready:
        scenario_detected = "B_INFERENCE_ONLY"
    else:
        scenario_detected = "C_INCOMPATIBLE_SCHEMA"

    report = {
        "dataset_name": dataset_name,
        "source_type": source_type,
        "shape": {"rows": num_rows, "columns": num_cols},
        "raw_columns": raw_columns,
        "mapping": std_to_raw,
        "available_features": available_features,
        "missing_features": missing_features,
        "available_targets": available_targets,
        "missing_targets": missing_targets,
        "ambiguous_columns": ambiguous,
        "inference_ready": inference_ready,
        "training_ready": training_ready,
        "scenario_detected": scenario_detected,
        "data_quality": {
            "missing_values_count": null_counts,
            "duplicate_rows_count": num_duplicates,
            "infinite_values_count": num_infs,
        },
        "unit_validation": unit_res,
        "status": status,
        "recommendation": recommendation,
    }
    return report


def get_mapping_report(report: Dict[str, Any]) -> str:
    """Format compatibility report as human-readable markdown text.

    Parameters
    ----------
    report : dict
        Report dictionary returned by generate_compatibility_report.

    Returns
    -------
    str
        Markdown formatted string.
    """
    text = f"""# LAPORAN KOMPATIBILITAS DATASET: {report['dataset_name']}

- **Sumber Dataset**: `{report['source_type']}`
- **Dimensi**: {report['shape']['rows']} baris x {report['shape']['columns']} kolom
- **Status Kompatibilitas**: **{report['status']}**
- **Rekomendasi Tindakan**: {report['recommendation']}

---

### 1. Hasil Pemetaan Skema Kolom
| Standar Proyek | Kolom Sumber Asli | Status / Catatan |
|:---|:---|:---|
"""
    for std_col in ALL_STANDARD_COLUMNS:
        if std_col in report["mapping"]:
            raw_col = report["mapping"][std_col]
            text += f"| `{std_col}` | `{raw_col}` | TERPETAKAN (OK) |\n"
        elif std_col in report.get("ambiguous_columns", {}):
            cands = report["ambiguous_columns"][std_col]
            text += f"| `{std_col}` | `{cands}` | AMBIGU (Perlu Konfirmasi) |\n"
        else:
            is_target = std_col in STANDARD_TARGET_COLUMNS
            tag = "TARGET TIDAK TERSEDIA" if is_target else "FITUR TIDAK TERSEDIA"
            text += f"| `{std_col}` | - | {tag} |\n"

    text += f"""
---

### 2. Kualitas Data Awal
- **Missing Values**: {report['data_quality']['missing_values_count']} sel
- **Baris Duplikat**: {report['data_quality']['duplicate_rows_count']} baris
- **Nilai Infinite (inf/-inf)**: {report['data_quality']['infinite_values_count']} nilai

---

### 3. Pemeriksaan Satuan (Unit Validation)
"""
    for warning in report["unit_validation"]["warnings"]:
        text += f"- [!] {warning}\n"

    return text
