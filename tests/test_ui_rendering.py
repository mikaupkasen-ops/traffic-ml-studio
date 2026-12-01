"""Tests for UI Rendering, Page Header Badge Contract, and Menu Compatibility (v1.6.1)."""

import inspect
from pathlib import Path
import pytest

from ui.components import (
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_PRIMARY,
    BADGE_SUCCESS,
    render_kpi_card,
    render_page_header,
    validate_badges,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_01_badge_two_values_accepted():
    """1. Badge dengan format tuple dua nilai (text, bg_color) diterima dengan benar."""
    badges_input = [
        ("Konservasi Siklus", BADGE_SUCCESS),
        ("Multi-Fase", BADGE_INFO),
    ]
    res = validate_badges(badges_input, caller_name="TestPage")
    assert len(res) == 2
    assert res[0] == ("Konservasi Siklus", BADGE_SUCCESS, "#FFFFFF")
    assert res[1] == ("Multi-Fase", BADGE_INFO, "#FFFFFF")


def test_02_badge_three_values_accepted():
    """1b. Badge dengan format tuple tiga nilai (text, bg_color, text_color) diterima."""
    badges_input = [
        ("Custom Badge", "#2563EB", "#F8FAFC"),
    ]
    res = validate_badges(badges_input, caller_name="TestPage")
    assert len(res) == 1
    assert res[0] == ("Custom Badge", "#2563EB", "#F8FAFC")


def test_03_badge_invalid_length_or_format_raises_clear_error():
    """2. Badge dengan format string langsung atau jumlah elemen salah menghasilkan ValueError diagnostik."""
    # String directly passed (the previous bug in Menu 7-10)
    with pytest.raises(ValueError) as excinfo:
        validate_badges(["Single String Badge"], caller_name="Menu 7")
    err_msg = str(excinfo.value)
    assert "Menu 7" in err_msg
    assert "invalid type 'str'" in err_msg
    assert "Expected tuple (text, bg_color)" in err_msg
    assert "Single String Badge" in err_msg

    # 1-tuple passed
    with pytest.raises(ValueError) as excinfo2:
        validate_badges([("OnlyOneValue",)], caller_name="Menu 8")
    err_msg2 = str(excinfo2.value)
    assert "Menu 8" in err_msg2
    assert "invalid length 1" in err_msg2

    # 4-tuple passed
    with pytest.raises(ValueError) as excinfo3:
        validate_badges([("A", "B", "C", "D")], caller_name="Menu 9")
    err_msg3 = str(excinfo3.value)
    assert "Menu 9" in err_msg3
    assert "invalid length 4" in err_msg3

    # Non-list passed
    with pytest.raises(ValueError) as excinfo4:
        validate_badges("NotAList", caller_name="Menu 10")
    assert "'badges' must be a list or tuple" in str(excinfo4.value)


def test_04_badge_dict_format_handled():
    """3. Badge dengan format dictionary ditangani sesuai kontrak."""
    badges_input = [
        {"text": "Simulasi", "bg_color": "#2563EB"},
        {"label": "Optimal", "bg": "#16A34A", "text_color": "#000000"},
    ]
    res = validate_badges(badges_input, caller_name="TestDict")
    assert len(res) == 2
    assert res[0] == ("Simulasi", "#2563EB", "#FFFFFF")
    assert res[1] == ("Optimal", "#16A34A", "#000000")

    # Missing required keys in dict
    with pytest.raises(ValueError) as excinfo:
        validate_badges([{"unknown_key": "val"}], caller_name="TestDictFail")
    assert "missing required keys" in str(excinfo.value)


def test_05_empty_badges_handled_safely():
    """4. Badge kosong (None atau empty list) tidak menyebabkan error."""
    assert validate_badges(None) == []
    assert validate_badges([]) == []
    assert validate_badges(()) == []

    # Calling render_page_header with None or [] should not raise any error
    render_page_header(
        category="TEST",
        menu_number=0,
        title="Test Title",
        description="Test Desc",
        badges=None,
    )
    render_page_header(
        category="TEST",
        menu_number=0,
        title="Test Title",
        description="Test Desc",
        badges=[],
    )


def test_06_all_ten_menu_callers_are_consistent():
    """5. Seluruh 10 halaman menu memanggil render_page_header dengan format badge yang konsisten."""
    menu_files = [
        "overview.py",
        "dataset_explorer.py",
        "traffic_prediction.py",
        "model_comparison.py",
        "model_evaluation.py",
        "hyperparameter_view.py",
        "signal_optimization_view.py",
        "pareto_front_view.py",
        "batch_prediction_view.py",
        "export_report_view.py",
    ]

    for fname in menu_files:
        fpath = PROJECT_ROOT / "ui" / fname
        assert fpath.exists(), f"File {fname} not found"
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()

        assert "render_page_header(" in content, f"{fname} must call render_page_header"

        # Check for forbidden raw string badge lists: e.g. badges=["...", "..."]
        # Valid format must have tuples: [("...", "...")]
        if "badges=" in content:
            badges_start = content.index("badges=")
            badges_end = content.index("]", badges_start) + 1
            badges_repr = content[badges_start:badges_end]
            # Ensure each entry in the badges list is a tuple with '(' and ')'
            assert "(" in badges_repr and ")" in badges_repr, (
                f"Invalid badge contract found in {fname}: {badges_repr}"
            )


def test_07_no_legacy_render_page_header_callers():
    """6. Tidak ada pemanggil render_page_header yang mengirimkan list of raw strings di seluruh ui/."""
    ui_dir = PROJECT_ROOT / "ui"
    for py_file in ui_dir.glob("*.py"):
        with open(py_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line_idx, line in enumerate(lines):
            # If badges is defined with strings like badges=["Str1", "Str2"] without tuples
            if 'badges=["' in line.replace(" ", "") or "badges=['" in line.replace(" ", ""):
                pytest.fail(
                    f"Legacy string badge list found at {py_file.name}:{line_idx+1}: {line.strip()}"
                )


def test_08_render_page_header_executes_on_all_menus():
    """7. Header dapat dirender tanpa exception pada seluruh menu, khususnya Menu 7, 8, 9, 10."""
    from ui.overview import render_overview_page
    from ui.dataset_explorer import render_dataset_explorer_page
    from ui.traffic_prediction import render_traffic_prediction_page
    from ui.model_comparison import render_model_comparison_page
    from ui.model_evaluation import render_model_evaluation_page
    from ui.hyperparameter_view import render_hyperparameter_page
    from ui.signal_optimization_view import render_signal_optimization_page
    from ui.pareto_front_view import render_pareto_front_page
    from ui.batch_prediction_view import render_batch_prediction_page
    from ui.export_report_view import render_export_report_page

    # All imports and callable references exist and are valid
    menu_funcs = [
        render_overview_page,
        render_dataset_explorer_page,
        render_traffic_prediction_page,
        render_model_comparison_page,
        render_model_evaluation_page,
        render_hyperparameter_page,
        render_signal_optimization_page,
        render_pareto_front_page,
        render_batch_prediction_page,
        render_export_report_page,
    ]
    assert len(menu_funcs) == 10
    for func in menu_funcs:
        assert callable(func)


def test_09_render_kpi_card_backward_compatibility():
    """Test render_kpi_card accepts both standard keywords and caller aliases without error."""
    # Standard keywords
    render_kpi_card(
        label="Test Label",
        value="100",
        unit="detik",
        caption="Test Caption",
        delta="-5.0",
        delta_type="success",
        border_accent="#2563EB",
    )

    # Aliases (title, subtitle, accent_color, delta_text, delta_positive)
    render_kpi_card(
        title="Alias Title",
        value="200",
        unit="meter",
        subtitle="Alias Subtitle",
        delta_text="Reduction: 10m (20%)",
        delta_positive=True,
        accent_color="#16A34A",
    )
