"""Integration tests for Pipeline execution, dataset isolation, and backward compatibility (v1.2.0)."""

from pathlib import Path
import pytest
import pandas as pd

from experiments.experiment_runner import ExperimentRunner


def test_17_pipeline_runs_default_synthetic(tmp_path):
    """17. Test that default pipeline executes with synthetic dataset without breaking or overwriting production models."""
    runner = ExperimentRunner(
        dataset_path="dataset/dummy_traffic.csv",
        source_type="synthetic",
        output_dir="results/synthetic",
        models_dir=tmp_path / "models",
        random_state=42,
    )
    results = runner.run_pipeline()

    assert results["source_type"] == "synthetic"
    assert "df_comparison" in results
    assert len(results["df_comparison"]) >= 2
    assert (Path("results/synthetic/metrics/model_comparison.csv")).exists()
    assert (Path("results/synthetic/reports/EXPERIMENT_REPORT.md")).exists()
    assert (Path("results/synthetic/reports/experiment_metadata.json")).exists()


def test_18_old_results_not_overwritten():
    """18. Test that legacy root results/ v1.1.0 baseline files remain untouched."""
    legacy_comparison = Path("results/metrics/model_comparison.csv")
    legacy_report = Path("results/reports/EXPERIMENT_REPORT.md")

    # The legacy baseline files must exist and not be removed
    assert legacy_comparison.exists(), "Legacy v1.1.0 comparison metrics file should be preserved."
    assert legacy_report.exists(), "Legacy v1.1.0 experiment report should be preserved."

    # New synthetic experiment output is properly isolated
    synthetic_comparison = Path("results/synthetic/metrics/model_comparison.csv")
    assert synthetic_comparison.exists(), "Synthetic experiment output must be isolated under results/synthetic/."


def test_external_csv_pipeline_execution(tmp_path, sample_valid_df):
    """Test running external CSV dataset through ExperimentRunner with source isolation."""
    # Create external dataset with renamed columns to simulate external research data
    ext_df = sample_valid_df.rename(
        columns={
            "Traffic_Volume": "traffic_flow",
            "Capacity": "traffic_capacity",
            "Delay": "control_delay",
            "Queue_Length": "queue_distance",
        }
    )
    ext_path = tmp_path / "external_research_data.csv"
    ext_df.to_csv(ext_path, index=False)

    out_dir = tmp_path / "results_ext"

    runner = ExperimentRunner(
        dataset_path=ext_path,
        source_type="external",
        output_dir=out_dir,
        models_dir=tmp_path / "models_ext",
        random_state=42,
    )
    results = runner.run_pipeline()

    assert results["source_type"] == "external"
    assert (out_dir / "reports" / "COMPATIBILITY_REPORT.md").exists()
    assert (out_dir / "reports" / "experiment_metadata.json").exists()
    assert (out_dir / "metrics" / "model_comparison.csv").exists()
