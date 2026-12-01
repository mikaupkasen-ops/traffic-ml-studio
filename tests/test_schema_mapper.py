"""Unit tests for Schema Mapper and Compatibility Analyzer (v1.2.0)."""

import pytest
import pandas as pd

from dataset.schema_mapper import (
    apply_mapping,
    generate_compatibility_report,
    normalize_column_name,
    suggest_column_mapping,
    validate_mapping,
    validate_units,
)


def test_06_detect_matching_columns():
    """6. Test detecting matching standard columns via exact and known aliases."""
    raw_cols = [
        "traffic_flow",
        "c",
        "degree_of_saturation",
        "cycle_length",
        "effective_green",
        "red",
        "green_ratio",
        "lanes",
        "control_delay",
        "queue_distance",
    ]
    res = suggest_column_mapping(raw_cols)
    mapping = res["standard_to_raw"]

    assert mapping["Traffic_Volume"] == "traffic_flow"
    assert mapping["Capacity"] == "c"
    assert mapping["Degree_of_Saturation"] == "degree_of_saturation"
    assert mapping["Cycle_Time"] == "cycle_length"
    assert mapping["Effective_Green_Time"] == "effective_green"
    assert mapping["Red_Time"] == "red"
    assert mapping["Green_Ratio"] == "green_ratio"
    assert mapping["Approach_Lanes"] == "lanes"
    assert mapping["Delay"] == "control_delay"
    assert mapping["Queue_Length"] == "queue_distance"
    assert len(res["unmatched_standard_features"]) == 0
    assert len(res["unmatched_standard_targets"]) == 0


def test_07_detect_unmatched_columns():
    """7. Test detecting unmatched columns and reporting missing schema requirements."""
    raw_cols = ["unrelated_id", "timestamp", "sensor_name"]
    res = suggest_column_mapping(raw_cols)

    assert len(res["standard_to_raw"]) == 0
    assert len(res["unmatched_standard_features"]) == 8
    assert len(res["unmatched_standard_targets"]) == 2
    assert "unrelated_id" in res["unmapped_raw_columns"]


def test_08_handle_ambiguous_columns():
    """8. Test handling ambiguous columns when multiple candidates match same standard concept."""
    raw_cols = ["traffic_volume", "volume", "q"]
    res = suggest_column_mapping(raw_cols)

    assert "Traffic_Volume" in res["ambiguous_columns"]
    assert len(res["ambiguous_columns"]["Traffic_Volume"]) > 1


def test_09_run_manual_mapping():
    """9. Test manual mapping override."""
    raw_cols = ["custom_col_A", "custom_col_B", "delay_obs"]
    manual = {"Traffic_Volume": "custom_col_A", "Capacity": "custom_col_B", "Delay": "delay_obs"}
    res = suggest_column_mapping(raw_cols, manual_mapping=manual)

    assert res["standard_to_raw"]["Traffic_Volume"] == "custom_col_A"
    assert res["standard_to_raw"]["Capacity"] == "custom_col_B"
    assert res["standard_to_raw"]["Delay"] == "delay_obs"
    assert res["confidence"]["Traffic_Volume"] == "MANUAL"


def test_10_validate_units():
    """10. Test unit validation and alert on potential discrepancies."""
    # Standard compatible units
    units_ok = {"Traffic_Volume": "smp/jam", "Delay": "detik/smp", "Cycle_Time": "detik"}
    audit_ok = validate_units(units_ok)
    assert not audit_ok["has_critical_mismatch"]
    assert audit_ok["unit_audit"]["Traffic_Volume"]["status"] == "COMPATIBLE"

    # Incompatible unit: kendaraan/jam instead of smp/jam
    units_mismatch = {"Traffic_Volume": "kendaraan/jam", "Cycle_Time": "menit"}
    audit_mismatch = validate_units(units_mismatch)
    assert audit_mismatch["has_critical_mismatch"]
    assert audit_mismatch["unit_audit"]["Traffic_Volume"]["status"] == "POTENTIAL_MISMATCH"
    assert audit_mismatch["unit_audit"]["Cycle_Time"]["status"] == "POTENTIAL_MISMATCH"


def test_14_dataset_with_only_delay_target(sample_valid_df):
    """14. Test handling dataset with only Delay target (Queue_Length missing)."""
    df_delay_only = sample_valid_df.drop(columns=["Queue_Length"]).copy()
    report = generate_compatibility_report(df_delay_only, dataset_name="delay_only.csv")

    assert report["status"] == "PARTIALLY COMPATIBLE"
    assert "Delay" in report["available_targets"]
    assert "Queue_Length" in report["missing_targets"]


def test_15_dataset_with_only_queue_target(sample_valid_df):
    """15. Test handling dataset with only Queue_Length target (Delay missing)."""
    df_queue_only = sample_valid_df.drop(columns=["Delay"]).copy()
    report = generate_compatibility_report(df_queue_only, dataset_name="queue_only.csv")

    assert report["status"] == "PARTIALLY COMPATIBLE"
    assert "Queue_Length" in report["available_targets"]
    assert "Delay" in report["missing_targets"]


def test_16_reject_dataset_without_targets(sample_valid_df):
    """16. Test rejecting dataset without any valid targets for supervised learning."""
    df_no_targets = sample_valid_df.drop(columns=["Delay", "Queue_Length"]).copy()
    report = generate_compatibility_report(df_no_targets, dataset_name="unlabeled_traffic.csv")

    assert report["status"] == "NOT COMPATIBLE"
    assert len(report["available_targets"]) == 0
    assert "zero supervised learning targets" in report["recommendation"].lower()
