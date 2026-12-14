"""Automated Tests for Menu 12 — Dynamic Decision Tree Visualizer (RF & XGBoost).

Verifies:
1. Random Forest tree extraction, summary table, PNG rendering, and IF-THEN text rules.
2. XGBoost pure-Python Matplotlib tree extraction, summary table, PNG rendering (zero Graphviz),
   and IF-THEN text rules.
3. Dynamic tree updates when different datasets (Low vs Medium vs High traffic) are uploaded:
   proving tree fingerprints, root split thresholds, leaf values, and rendered PNGs change.
4. Multiuser isolation between two independent workspaces' decision trees.
5. Menu 12 UI import, sidebar wiring, app.py routing, and zero mutation to saved_models/.
"""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from dataset.user_dataset_pipeline import UserDatasetPipeline, UserSessionWorkspace
from prediction.prediction_engine import TrafficPredictionEngine
from ui.decision_tree_view import _compute_dataset_signature, render_decision_tree_page
from visualization.decision_tree_visualizer import (
    compute_tree_structure_fingerprint,
    explain_rf_tree,
    explain_root_split_chart,
    explain_xgb_tree,
    export_all_rf_rules_text,
    export_all_xgb_rules_text,
    export_rf_tree_rules,
    export_xgb_tree_rules,
    extract_rf_trees_summary,
    extract_xgb_trees_summary,
    get_rf_tree_count,
    get_xgb_tree_count,
    render_rf_tree_png,
    render_xgb_tree_png,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_regime_df(n: int = 60, seed: int = 10, ds_range=(0.2, 0.5), delay_base: float = 10.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cycle = rng.choice([70.0, 80.0, 90.0, 100.0, 120.0], size=n)
    green = np.round(cycle * rng.uniform(0.32, 0.54, size=n), 1)
    red = np.round(cycle - green - 8.0, 1)
    gr = np.round(green / cycle, 4)
    lanes = rng.choice([2, 3], size=n)
    cap = np.round(lanes * 1700.0 * gr, 1)
    ds = np.round(rng.uniform(ds_range[0], ds_range[1], size=n), 4)
    vol = np.round(cap * ds, 1)
    delay = np.clip(np.round(delay_base + 42.0 * (ds ** 2) + 0.16 * red + rng.normal(0, 1.1, size=n), 2), 2.0, None)
    queue = np.clip(np.round(delay_base * 1.4 + 95.0 * (ds ** 2) + 0.02 * vol + rng.normal(0, 2.0, size=n), 2), 2.0, None)
    return pd.DataFrame({
        "ID_Uji": [f"T{seed}_{i:03d}" for i in range(n)],
        "Traffic_Volume": vol,
        "Capacity": cap,
        "Degree_of_Saturation": ds,
        "Cycle_Time": cycle,
        "Effective_Green_Time": green,
        "Red_Time": red,
        "Green_Ratio": gr,
        "Approach_Lanes": lanes,
        "Delay": delay,
        "Queue_Length": queue,
    })


@pytest.fixture(scope="module")
def pipeline() -> UserDatasetPipeline:
    engine = TrafficPredictionEngine(
        models_dir=PROJECT_ROOT / "saved_models",
        output_dir=PROJECT_ROOT / "results" / "predictions_output",
    )
    return UserDatasetPipeline(pretrained_engine=engine, n_estimators=15, random_state=42)


def test_01_rf_tree_extraction_and_png_rendering(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _make_regime_df(n=60, seed=101), dataset_name="rf_trees.xlsx")
    tr = pipeline.run_scenario_a_training(ws)

    rf_delay = tr.models[("random_forest", "Delay")]
    assert get_rf_tree_count(rf_delay) == 15

    df_sum = extract_rf_trees_summary(rf_delay, tr.feature_names)
    assert len(df_sum) == 15
    assert {"Pohon_Ke", "Fitur_Akar", "Ambang_Akar", "Kedalaman", "Jumlah_Daun"}.issubset(df_sum.columns)

    png_bytes = render_rf_tree_png(rf_delay, tr.feature_names, tree_idx=0, max_depth=3, title="RF Test")
    assert png_bytes.startswith(PNG_MAGIC)
    assert len(png_bytes) > 5_000


def test_02_xgb_pure_python_tree_extraction_and_png_rendering(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _make_regime_df(n=60, seed=102), dataset_name="xgb_trees.xlsx")
    tr = pipeline.run_scenario_a_training(ws)

    xgb_queue = tr.models[("xgboost", "Queue_Length")]
    assert get_xgb_tree_count(xgb_queue) == 15

    df_sum = extract_xgb_trees_summary(xgb_queue)
    assert len(df_sum) == 15
    assert {"Pohon_Ke", "Fitur_Akar", "Ambang_Akar", "Kedalaman", "Total_Gain_Split"}.issubset(df_sum.columns)

    png_bytes = render_xgb_tree_png(xgb_queue, tree_idx=0, max_depth=3, title="XGB Test")
    assert png_bytes.startswith(PNG_MAGIC)
    assert len(png_bytes) > 5_000


def test_03_rf_and_xgb_text_rules_export_complete(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _make_regime_df(n=55, seed=103), dataset_name="rules_test.xlsx")
    tr = pipeline.run_scenario_a_training(ws)

    rf_delay = tr.models[("random_forest", "Delay")]
    xgb_delay = tr.models[("xgboost", "Delay")]

    single_rf = export_rf_tree_rules(rf_delay, tr.feature_names, tree_idx=0, max_depth=3)
    assert "value:" in single_rf
    all_rf = export_all_rf_rules_text(rf_delay, tr.feature_names, dataset_name="rules_test.xlsx", target_name="Delay", max_depth=3)
    assert "POHON #15 (dari 15)" in all_rf

    single_xgb = export_xgb_tree_rules(xgb_delay, tree_idx=0, max_depth=4)
    assert "leaf weight" in single_xgb
    all_xgb = export_all_xgb_rules_text(xgb_delay, dataset_name="rules_test.xlsx", target_name="Delay", max_depth=4)
    assert "POHON BOOSTING #15 (dari 15)" in all_xgb


def test_04_trees_change_dynamically_when_new_dataset_uploaded(pipeline: UserDatasetPipeline):
    """Core thesis requirement: uploading Dataset A vs B vs C MUST produce distinct decision trees."""
    df_low = _make_regime_df(n=70, seed=201, ds_range=(0.20, 0.48), delay_base=8.0)
    df_med = _make_regime_df(n=70, seed=202, ds_range=(0.58, 0.84), delay_base=32.0)
    df_high = _make_regime_df(n=70, seed=203, ds_range=(0.92, 1.24), delay_base=115.0)

    fps = []
    rf_root_vals = []
    png_hashes = []

    for name, df in [("low.xlsx", df_low), ("med.xlsx", df_med), ("high.xlsx", df_high)]:
        ws = UserSessionWorkspace()
        pipeline.load_into_workspace(ws, df, dataset_name=name)
        tr = pipeline.run_scenario_a_training(ws)

        fp = compute_tree_structure_fingerprint(tr.models, tr.feature_names)
        fps.append(fp)

        rf_sum = extract_rf_trees_summary(tr.models[("random_forest", "Delay")], tr.feature_names)
        rf_root_vals.append(float(rf_sum.iloc[0]["Nilai_Rata2_Akar"]))

        png_b = render_rf_tree_png(tr.models[("random_forest", "Delay")], tr.feature_names, tree_idx=0, max_depth=3)
        png_hashes.append(hashlib.sha256(png_b).hexdigest())

    assert len(set(fps)) == 3, f"Expected 3 distinct tree fingerprints, got {fps}"
    assert len(set(png_hashes)) == 3, "Rendered tree PNG diagrams must differ across datasets"
    assert rf_root_vals[0] < rf_root_vals[1] < rf_root_vals[2], (
        f"Expected monotonically increasing root Delay averages across Low/Med/High, got {rf_root_vals}"
    )


def test_05_same_workspace_updates_trees_when_new_file_replaces_old(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    df_1 = _make_regime_df(n=60, seed=301, ds_range=(0.20, 0.45), delay_base=6.0)
    df_2 = _make_regime_df(n=60, seed=302, ds_range=(0.90, 1.20), delay_base=120.0)

    pipeline.load_into_workspace(ws, df_1, dataset_name="file_1.xlsx")
    sig_1 = _compute_dataset_signature(ws)
    tr_1 = pipeline.run_scenario_a_training(ws)
    fp_1 = compute_tree_structure_fingerprint(tr_1.models, tr_1.feature_names)

    # User uploads a new file into the same session
    pipeline.load_into_workspace(ws, df_2, dataset_name="file_2.xlsx")
    sig_2 = _compute_dataset_signature(ws)
    assert sig_1 != sig_2

    tr_2 = pipeline.run_scenario_a_training(ws)
    fp_2 = compute_tree_structure_fingerprint(tr_2.models, tr_2.feature_names)
    assert fp_1 != fp_2
    assert tr_2.dataset_name == "file_2.xlsx"


def test_06_multiuser_decision_tree_isolation(pipeline: UserDatasetPipeline):
    ws_a = UserSessionWorkspace()
    ws_b = UserSessionWorkspace()
    pipeline.load_into_workspace(ws_a, _make_regime_df(n=55, seed=401, delay_base=10.0), dataset_name="userA.xlsx")
    pipeline.load_into_workspace(ws_b, _make_regime_df(n=55, seed=402, delay_base=130.0), dataset_name="userB.xlsx")
    tr_a = pipeline.run_scenario_a_training(ws_a)
    tr_b = pipeline.run_scenario_a_training(ws_b)

    fp_a = compute_tree_structure_fingerprint(tr_a.models, tr_a.feature_names)
    fp_b = compute_tree_structure_fingerprint(tr_b.models, tr_b.feature_names)
    assert fp_a != fp_b

    ws_a.clear()
    assert ws_a.training_result is None
    assert ws_b.training_result is tr_b
    assert compute_tree_structure_fingerprint(ws_b.training_result.models, ws_b.training_result.feature_names) == fp_b


def test_07_invalid_tree_index_raises_clean_index_error(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _make_regime_df(n=50, seed=501), dataset_name="bounds.xlsx")
    tr = pipeline.run_scenario_a_training(ws)

    with pytest.raises(IndexError):
        render_rf_tree_png(tr.models[("random_forest", "Delay")], tr.feature_names, tree_idx=999)
    with pytest.raises(IndexError):
        render_xgb_tree_png(tr.models[("xgboost", "Delay")], tree_idx=999)


def test_08_full_depth_and_truncated_depth_rendering(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _make_regime_df(n=55, seed=601), dataset_name="depth.xlsx")
    tr = pipeline.run_scenario_a_training(ws)

    png_rf_full = render_rf_tree_png(tr.models[("random_forest", "Delay")], tr.feature_names, tree_idx=2, max_depth=None)
    png_xgb_full = render_xgb_tree_png(tr.models[("xgboost", "Delay")], tree_idx=2, max_depth=None)
    assert png_rf_full.startswith(PNG_MAGIC)
    assert png_xgb_full.startswith(PNG_MAGIC)


def test_09_menu12_wired_in_sidebar_and_app_routing():
    assert callable(render_decision_tree_page)
    comp_src = (PROJECT_ROOT / "ui" / "components.py").read_text(encoding="utf-8")
    app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    assert "12. Diagram Pohon Keputusan" in comp_src
    assert "render_decision_tree_page" in app_src
    assert 'selected_page.startswith("12.")' in app_src


def test_10_saved_models_zero_mutation_during_tree_visualization(pipeline: UserDatasetPipeline):
    models_dir = PROJECT_ROOT / "saved_models"
    before = {
        str(p.relative_to(models_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(models_dir.rglob("*"))
        if p.is_file()
    }
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _make_regime_df(n=55, seed=701), dataset_name="no_mutate_tree.xlsx")
    tr = pipeline.run_scenario_a_training(ws)
    _ = render_rf_tree_png(tr.models[("random_forest", "Delay")], tr.feature_names, tree_idx=0, max_depth=3)
    _ = render_xgb_tree_png(tr.models[("xgboost", "Queue_Length")], tree_idx=0, max_depth=3)
    after = {
        str(p.relative_to(models_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(models_dir.rglob("*"))
        if p.is_file()
    }
    assert before == after


def test_11_rf_tree_explanation_matches_actual_tree_and_changes_with_dataset(pipeline: UserDatasetPipeline):
    ws_low = UserSessionWorkspace()
    ws_high = UserSessionWorkspace()
    pipeline.load_into_workspace(ws_low, _make_regime_df(n=60, seed=801, ds_range=(0.20, 0.45), delay_base=8.0), dataset_name="low.xlsx")
    pipeline.load_into_workspace(ws_high, _make_regime_df(n=60, seed=802, ds_range=(0.90, 1.25), delay_base=120.0), dataset_name="high.xlsx")
    tr_low = pipeline.run_scenario_a_training(ws_low)
    tr_high = pipeline.run_scenario_a_training(ws_high)

    exp_low = explain_rf_tree(tr_low.models[("random_forest", "Delay")], tr_low.feature_names, target_name="Delay", tree_idx=0, max_depth=3)
    exp_high = explain_rf_tree(tr_high.models[("random_forest", "Delay")], tr_high.feature_names, target_name="Delay", tree_idx=0, max_depth=3)

    assert exp_low["root_feature"] in exp_low["short_summary"]
    assert "detik/smp" in exp_low["short_summary"]
    assert len(exp_low["detail_bullets"]) >= 4
    assert exp_low["short_summary"] != exp_high["short_summary"]
    assert exp_low["max_leaf"] < exp_high["min_leaf"]


def test_12_xgb_tree_explanation_matches_actual_tree_and_explains_delta_y(pipeline: UserDatasetPipeline):
    ws = UserSessionWorkspace()
    pipeline.load_into_workspace(ws, _make_regime_df(n=60, seed=803, ds_range=(0.55, 0.85), delay_base=35.0), dataset_name="med_xgb.xlsx")
    tr = pipeline.run_scenario_a_training(ws)

    exp_q = explain_xgb_tree(tr.models[("xgboost", "Queue_Length")], target_name="Queue_Length", tree_idx=0, max_depth=3)
    assert exp_q["algorithm"] == "XGBoost"
    assert exp_q["root_feature"] in exp_q["short_summary"]
    assert "Δŷ" in exp_q["short_summary"]
    assert "meter" in exp_q["short_summary"]
    assert len(exp_q["detail_bullets"]) >= 4


def test_13_root_split_chart_explanation_identifies_dominant_features():
    df_root = pd.DataFrame([
        {"Fitur_Akar": "Degree_of_Saturation", "Jumlah_Pohon": 140, "Model_Target": "RF — Delay"},
        {"Fitur_Akar": "Red_Time", "Jumlah_Pohon": 60, "Model_Target": "RF — Delay"},
        {"Fitur_Akar": "Traffic_Volume", "Jumlah_Pohon": 120, "Model_Target": "XGB — Queue_Length"},
        {"Fitur_Akar": "Degree_of_Saturation", "Jumlah_Pohon": 80, "Model_Target": "XGB — Queue_Length"},
    ])
    txt = explain_root_split_chart(df_root, dataset_name="uji_kupang.xlsx")
    assert "uji_kupang.xlsx" in txt
    assert "Degree_of_Saturation" in txt and "70.0%" in txt
    assert "Traffic_Volume" in txt and "60.0%" in txt

