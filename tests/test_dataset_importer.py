"""Unit tests for Dataset Importer module (v1.2.0)."""

from pathlib import Path
import pytest
import numpy as np
import pandas as pd

from dataset.dataset_importer import (
    detect_file_format,
    get_dataset_metadata,
    inspect_dataset,
    load_csv,
    load_dataset,
    load_excel,
)


def test_01_read_valid_csv(temp_csv_file):
    """1. Test reading valid CSV file."""
    df = load_csv(temp_csv_file)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 25
    assert "Traffic_Volume" in df.columns
    assert "Delay" in df.columns


def test_02_read_valid_xlsx(temp_excel_file):
    """2. Test reading valid Excel XLSX file."""
    df = load_excel(temp_excel_file)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 25
    assert "Traffic_Volume" in df.columns


def test_03_select_excel_sheet(temp_excel_file):
    """3. Test selecting specific Excel sheets (PeakHour vs OffPeak)."""
    df_peak = load_excel(temp_excel_file, sheet_name="PeakHour")
    assert len(df_peak) == 25

    df_offpeak = load_excel(temp_excel_file, sheet_name="OffPeak")
    assert len(df_offpeak) == 5

    # Test invalid sheet name raises ValueError
    with pytest.raises(ValueError, match="Sheet 'NonExistent' not found"):
        load_excel(temp_excel_file, sheet_name="NonExistent")


def test_04_file_not_found():
    """4. Test handling of non-existent files."""
    with pytest.raises(FileNotFoundError, match="not found"):
        detect_file_format("dataset/does_not_exist.csv")

    with pytest.raises(FileNotFoundError, match="not found"):
        load_csv("dataset/does_not_exist.csv")

    with pytest.raises(FileNotFoundError, match="not found"):
        load_excel("dataset/does_not_exist.xlsx")


def test_05_unsupported_file_format(tmp_path):
    """5. Test handling of unsupported file formats."""
    dummy_json = tmp_path / "traffic.json"
    dummy_json.write_text('{"key": "value"}')

    with pytest.raises(ValueError, match="Unsupported file format"):
        detect_file_format(dummy_json)

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_dataset(dummy_json)


def test_11_detect_missing_values():
    """11. Test detecting missing / null values."""
    df = pd.DataFrame(
        {
            "col1": [1.0, np.nan, 3.0],
            "col2": ["A", "B", None],
        }
    )
    res = inspect_dataset(df)
    assert res["total_missing_values"] == 2
    assert res["missing_by_column"]["col1"] == 1
    assert res["missing_by_column"]["col2"] == 1


def test_12_detect_duplicate_rows():
    """12. Test detecting duplicate rows in dataset."""
    df = pd.DataFrame(
        {
            "col1": [1.0, 2.0, 1.0, 1.0],
            "col2": [10.0, 20.0, 10.0, 10.0],
        }
    )
    res = inspect_dataset(df)
    assert res["num_duplicates"] == 2


def test_13_detect_infinite_values():
    """13. Test detecting infinite (inf / -inf) numerical values."""
    df = pd.DataFrame(
        {
            "vol": [100.0, np.inf, 300.0],
            "delay": [-np.inf, 20.0, 30.0],
            "normal": [1.0, 2.0, 3.0],
        }
    )
    res = inspect_dataset(df)
    assert res["total_infinite_values"] == 2
    assert res["infinite_by_column"]["vol"] == 1
    assert res["infinite_by_column"]["delay"] == 1
    assert "normal" not in res["infinite_by_column"]
