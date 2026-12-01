"""Pytest configuration and fixtures for Traffic Intersection Prediction."""

from pathlib import Path
import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def sample_valid_df():
    """Create a valid dataframe of 25 rows conforming to standard schema."""
    base_dict = {
        "Traffic_Volume": [850.0, 1200.0, 600.0, 1500.0, 950.0] * 5,
        "Capacity": [1000.0, 1500.0, 800.0, 1400.0, 1100.0] * 5,
        "Degree_of_Saturation": [0.85, 0.80, 0.75, 1.07, 0.86] * 5,
        "Cycle_Time": [90.0, 100.0, 80.0, 110.0, 95.0] * 5,
        "Effective_Green_Time": [35.0, 45.0, 30.0, 50.0, 40.0] * 5,
        "Red_Time": [51.0, 50.0, 46.0, 55.0, 50.0] * 5,
        "Green_Ratio": [0.389, 0.450, 0.375, 0.455, 0.421] * 5,
        "Approach_Lanes": [2, 3, 2, 3, 2] * 5,
        "Delay": [28.5, 22.0, 18.4, 65.2, 31.0] * 5,
        "Queue_Length": [65.0, 48.0, 35.0, 140.0, 72.0] * 5,
    }
    return pd.DataFrame(base_dict)


@pytest.fixture
def temp_csv_file(tmp_path, sample_valid_df):
    """Save valid dataframe to a temporary CSV file."""
    csv_path = tmp_path / "valid_traffic.csv"
    sample_valid_df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def temp_excel_file(tmp_path, sample_valid_df):
    """Save valid dataframe to a temporary multi-sheet Excel file."""
    excel_path = tmp_path / "valid_traffic.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        sample_valid_df.to_excel(writer, sheet_name="PeakHour", index=False)
        sample_valid_df.iloc[:5].to_excel(writer, sheet_name="OffPeak", index=False)
    return excel_path


@pytest.fixture
def sample_single_input():
    """Return a single valid intersection input record (without target columns)."""
    return {
        "Traffic_Volume": 1200.0,
        "Capacity": 1500.0,
        "Degree_of_Saturation": 0.80,
        "Cycle_Time": 90.0,
        "Effective_Green_Time": 40.0,
        "Red_Time": 46.0,
        "Green_Ratio": 0.444,
        "Approach_Lanes": 2,
    }

