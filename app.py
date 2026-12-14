"""Entry Point for Traffic ML Studio (v1.6.5).

Clean & User-Friendly Traffic Analytics Dashboard (12 Interactive Menus):
Run with:
    streamlit run app.py
"""

import streamlit as st

from ui.components import APP_VERSION, VERIFIED_TEST_COUNT, apply_custom_css, render_sidebar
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
from ui.simulation_view import render_simulation_page
from ui.decision_tree_view import render_decision_tree_page


# Page configuration
st.set_page_config(
    page_title=f"Traffic ML Studio {APP_VERSION}",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": f"Traffic ML Studio {APP_VERSION} — 12 Menu Interaktif • {VERIFIED_TEST_COUNT} automated tests passing."
    },
)


def main():
    """Main routing controller for Streamlit dashboard."""
    # Apply global modern CSS rules
    apply_custom_css()

    # Render sidebar and get user's selected menu
    selected_page = render_sidebar()

    # Robust routing across all 12 interactive menus (v1.6.5)
    if selected_page.startswith("1.") or "Gambaran Umum" in selected_page or "Overview" in selected_page:
        render_overview_page()

    elif selected_page.startswith("2.") or "Penjelajah" in selected_page or "Dataset Explorer" in selected_page:
        render_dataset_explorer_page()

    elif selected_page.startswith("3.") or "Prediksi Lalu Lintas" in selected_page or "Traffic Prediction" in selected_page:
        render_traffic_prediction_page()

    elif selected_page.startswith("4.") or "Perbandingan" in selected_page or "Model Comparison" in selected_page:
        render_model_comparison_page()

    elif selected_page.startswith("5.") or "Evaluasi" in selected_page or "Model Evaluation" in selected_page:
        render_model_evaluation_page()

    elif selected_page.startswith("6.") or "Penyetelan" in selected_page or "Hyperparameter" in selected_page:
        render_hyperparameter_page()

    elif selected_page.startswith("7.") or "Optimasi Sinyal" in selected_page or "Signal Optimization" in selected_page:
        render_signal_optimization_page()

    elif selected_page.startswith("8.") or "Garis Depan Pareto" in selected_page or "Pareto Front" in selected_page:
        render_pareto_front_page()

    elif selected_page.startswith("9.") or "Prediksi Batch" in selected_page or "Batch Prediction" in selected_page:
        render_batch_prediction_page()

    elif selected_page.startswith("10.") or "Laporan Ekspor" in selected_page or "Export Report" in selected_page:
        render_export_report_page()

    elif selected_page.startswith("11.") or "Simulasi" in selected_page or "SUMO" in selected_page:
        render_simulation_page()

    elif selected_page.startswith("12.") or "Pohon Keputusan" in selected_page or "Decision Tree" in selected_page:
        render_decision_tree_page()


if __name__ == "__main__":
    main()


