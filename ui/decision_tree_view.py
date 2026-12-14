"""Dynamic Decision Tree Visualizer View for Traffic ML Studio (Menu 12).

Displays all Random Forest and XGBoost decision tree diagrams (for Delay and Queue_Length)
dynamically synchronized with the user's active uploaded dataset in UserSessionWorkspace.
When a new dataset is uploaded, the models retrain in-memory for that session and all
decision tree diagrams, split thresholds, text rules, and tree fingerprints update automatically.
"""

from datetime import datetime
import io
import math
from pathlib import Path
import textwrap
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

from dataset.user_dataset_pipeline import UserDatasetPipeline, UserSessionWorkspace
from ui.components import (
    BADGE_INFO,
    BADGE_NAVY,
    BADGE_PRIMARY,
    BADGE_SUCCESS,
    COLOR_BLUE_PRIMARY,
    COLOR_NAVY,
    COLOR_SUCCESS,
    COLOR_TEAL,
    MAX_UPLOAD_SIZE_MB,
    apply_plotly_theme,
    get_shared_prediction_engine,
    get_user_session_workspace,
    inspect_excel_sheets,
    render_disclaimer_banner,
    render_kpi_card,
    render_page_header,
    reset_user_session_workspace,
    validate_and_load_uploaded_dataframe,
)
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


def _compute_dataset_signature(workspace: UserSessionWorkspace) -> Optional[Tuple[Any, ...]]:
    """Return an immutable signature representing the active uploaded dataset + manual mapping."""
    if workspace.active_raw_df is None or workspace.active_dataset_name is None:
        return None
    return (
        workspace.active_dataset_name,
        workspace.active_raw_df.shape,
        tuple(str(c) for c in workspace.active_raw_df.columns),
        tuple(sorted((str(k), str(v)) for k, v in workspace.manual_mapping.items())),
    )


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _render_tree_explanation_box(
    exp: Dict[str, Any],
    compact: bool = False,
    expander_label: Optional[str] = None,
) -> None:
    """Render a calm, easy-to-read data-driven explanation card beneath a rendered tree diagram."""
    if compact:
        with st.container(border=True):
            st.markdown(f"**Penjelasan Diagram:** {exp['short_summary']}")
        if expander_label:
            with st.expander(expander_label, expanded=False):
                for bullet in exp.get("detail_bullets", []):
                    st.markdown(f"- {bullet}")
    else:
        st.markdown(
            f"##### 📖 Penjelasan Diagram — {exp['algorithm']} (`{exp['target']}`) • Pohon #{exp['tree_num']}"
        )
        with st.container(border=True):
            st.markdown(exp["short_summary"])
            for bullet in exp.get("detail_bullets", []):
                st.markdown(f"- {bullet}")


def _render_single_model_tree_tab(
    algo: str,
    target: str,
    model_obj: Any,
    feature_names: List[str],
    dataset_name: str,
    source_tag: str,
    key_prefix: str,
) -> None:
    """Render full tree inspection (1-tree detail, paginated all-trees gallery, text rules, and summary table)."""
    is_rf = algo == "random_forest"
    algo_label = "Random Forest" if is_rf else "XGBoost"
    unit_label = "detik/smp" if "delay" in target.lower() else "meter"

    n_trees = get_rf_tree_count(model_obj) if is_rf else get_xgb_tree_count(model_obj)
    if n_trees <= 0:
        st.warning(f"Model {algo_label} ({target}) tidak memiliki pohon yang dapat ditampilkan.")
        return

    df_summary = (
        extract_rf_trees_summary(model_obj, feature_names)
        if is_rf
        else extract_xgb_trees_summary(model_obj)
    )

    st.markdown(
        f"#### {'🌲' if is_rf else '⚡'} {algo_label} — Target `{target}` ({unit_label}) • "
        f"**{n_trees} Pohon** (`{dataset_name}`)"
    )

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1.5, 1.5])
    with col_ctrl1:
        view_mode = st.radio(
            "Mode Tampilan Diagram:",
            ["Inspeksi Detail 1 Pohon", "Galeri Semua Pohon (4 Pohon / Halaman)"],
            horizontal=True,
            key=f"{key_prefix}_view_mode",
        )
    with col_ctrl2:
        depth_choice = st.selectbox(
            "Kedalaman Tampilan (Max Depth):",
            [2, 3, 4, 5, "Penuh"],
            index=1 if is_rf else 2,
            key=f"{key_prefix}_depth",
        )
        max_depth_val: Optional[int] = None if depth_choice == "Penuh" else int(depth_choice)
    with col_ctrl3:
        st.metric("Total Pohon Ensemble", f"{n_trees} pohon")

    ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_ds = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in dataset_name)[:40]

    if view_mode == "Inspeksi Detail 1 Pohon":
        tree_num = st.number_input(
            f"Pilih Nomor Pohon (1 sampai {n_trees}):",
            min_value=1,
            max_value=n_trees,
            value=1,
            step=1,
            key=f"{key_prefix}_tree_num",
        )
        tree_idx = int(tree_num) - 1
        chart_title = (
            f"{algo_label} — Target {target} | Pohon #{tree_num}/{n_trees} "
            f"| Dataset: {dataset_name} ({source_tag})"
        )

        try:
            png_bytes = (
                render_rf_tree_png(
                    model_obj,
                    feature_names=feature_names,
                    tree_idx=tree_idx,
                    max_depth=max_depth_val,
                    title=chart_title,
                    dpi=150,
                )
                if is_rf
                else render_xgb_tree_png(
                    model_obj,
                    tree_idx=tree_idx,
                    max_depth=max_depth_val,
                    title=chart_title,
                    dpi=150,
                )
            )
            st.image(png_bytes, use_container_width=True)

            # Penjelasan otomatis berdasarkan struktur aktual pohon yang sedang ditampilkan
            exp_single = (
                explain_rf_tree(
                    model_obj,
                    feature_names=feature_names,
                    target_name=target,
                    tree_idx=tree_idx,
                    max_depth=max_depth_val,
                )
                if is_rf
                else explain_xgb_tree(
                    model_obj,
                    target_name=target,
                    tree_idx=tree_idx,
                    max_depth=max_depth_val,
                )
            )
            _render_tree_explanation_box(exp_single, compact=False)

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    label=f"📥 Unduh Diagram Pohon #{tree_num} (.PNG)",
                    data=png_bytes,
                    file_name=f"tree_{algo}_{target}_pohon{tree_num}_{safe_ds}_{ts_slug}.png",
                    mime="image/png",
                    use_container_width=True,
                    key=f"{key_prefix}_dl_png_{tree_num}",
                )
            with col_dl2:
                all_rules_txt = (
                    export_all_rf_rules_text(
                        model_obj,
                        feature_names=feature_names,
                        dataset_name=dataset_name,
                        target_name=target,
                        max_depth=max_depth_val or 6,
                    )
                    if is_rf
                    else export_all_xgb_rules_text(
                        model_obj,
                        dataset_name=dataset_name,
                        target_name=target,
                        max_depth=max_depth_val or 6,
                    )
                )
                st.download_button(
                    label=f"📜 Unduh Aturan SEMUA {n_trees} Pohon (.TXT)",
                    data=all_rules_txt.encode("utf-8"),
                    file_name=f"all_trees_rules_{algo}_{target}_{safe_ds}_{ts_slug}.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key=f"{key_prefix}_dl_all_txt",
                )
        except Exception as render_err:
            st.error(f"Gagal merender diagram pohon #{tree_num}: {render_err}")

        with st.expander(f"📜 Lihat Aturan Teks IF-THEN — Pohon #{tree_num}", expanded=False):
            rules_txt = (
                export_rf_tree_rules(model_obj, feature_names, tree_idx=tree_idx, max_depth=max_depth_val or 6)
                if is_rf
                else export_xgb_tree_rules(model_obj, tree_idx=tree_idx, max_depth=max_depth_val or 6)
            )
            st.code(rules_txt, language="text")

    else:
        # Galeri Multi-Pohon (4 pohon per halaman untuk menelusuri seluruh ensemble)
        per_page = 4
        total_pages = max(1, math.ceil(n_trees / per_page))
        page_num = st.number_input(
            f"Halaman Galeri (1 sampai {total_pages} • menampilkan {per_page} pohon/halaman):",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
            key=f"{key_prefix}_gallery_page",
        )
        start_idx = (int(page_num) - 1) * per_page
        end_idx = min(n_trees, start_idx + per_page)
        st.caption(f"Menampilkan **Pohon #{start_idx + 1}** sampai **Pohon #{end_idx}** dari total **{n_trees}** pohon.")

        for pair_start in range(start_idx, end_idx, 2):
            g_cols = st.columns(2)
            for offset in range(2):
                idx = pair_start + offset
                if idx >= end_idx:
                    continue
                with g_cols[offset]:
                    sub_title = f"{algo_label} ({target}) — Pohon #{idx + 1}"
                    try:
                        img_b = (
                            render_rf_tree_png(
                                model_obj,
                                feature_names=feature_names,
                                tree_idx=idx,
                                max_depth=min(max_depth_val or 3, 4),
                                title=sub_title,
                                dpi=120,
                            )
                            if is_rf
                            else render_xgb_tree_png(
                                model_obj,
                                tree_idx=idx,
                                max_depth=min(max_depth_val or 3, 4),
                                title=sub_title,
                                dpi=120,
                            )
                        )
                        st.image(img_b, use_container_width=True)
                        exp_g = (
                            explain_rf_tree(
                                model_obj,
                                feature_names=feature_names,
                                target_name=target,
                                tree_idx=idx,
                                max_depth=min(max_depth_val or 3, 4),
                            )
                            if is_rf
                            else explain_xgb_tree(
                                model_obj,
                                target_name=target,
                                tree_idx=idx,
                                max_depth=min(max_depth_val or 3, 4),
                            )
                        )
                        _render_tree_explanation_box(
                            exp_g,
                            compact=True,
                            expander_label=f"Rincian Pohon #{idx + 1}",
                        )
                    except Exception as err_g:
                        st.warning(f"Gagal merender Pohon #{idx + 1}: {err_g}")

    # Tabel Ringkasan Seluruh Pohon Ensemble
    with st.expander(f"📋 Tabel Ringkasan Struktur Seluruh {n_trees} Pohon ({algo_label} — {target})", expanded=False):
        st.dataframe(df_summary, use_container_width=True, hide_index=True)
        st.download_button(
            label=f"📥 Unduh Ringkasan {n_trees} Pohon (.CSV)",
            data=_df_to_csv_bytes(df_summary),
            file_name=f"tree_summary_{algo}_{target}_{safe_ds}_{ts_slug}.csv",
            mime="text/csv",
            key=f"{key_prefix}_dl_summary_csv",
        )


def _render_overview_all_trees_tab(
    models_map: Dict[Tuple[str, str], Any],
    feature_names: List[str],
    dataset_name: str,
    source_tag: str,
    key_prefix: str,
) -> None:
    """Render a unified 2x2 grid showing ALL 4 models' decision trees + root-split distribution chart."""
    st.markdown(
        f"#### 📊 Tampilan Serentak Semua Model (Random Forest & XGBoost) — `{dataset_name}`"
    )
    st.caption(
        "Seluruh diagram pohon di bawah ini dibentuk langsung dari model yang dilatih pada dataset aktif. "
        "Unggah berkas baru untuk melihat struktur percabangan, ambang batas split, dan nilai daun berubah secara otomatis."
    )

    col_o1, col_o2 = st.columns(2)
    with col_o1:
        overview_tree_num = st.number_input(
            "Nomor Pohon yang Ditampilkan Serentak:",
            min_value=1,
            max_value=200,
            value=1,
            step=1,
            key=f"{key_prefix}_overview_tree_num",
        )
    with col_o2:
        overview_depth = st.selectbox(
            "Kedalaman Tampilan Grid:",
            [2, 3, 4],
            index=1,
            key=f"{key_prefix}_overview_depth",
        )

    ordered_keys = [
        k for k in [
            ("random_forest", "Delay"),
            ("random_forest", "Queue_Length"),
            ("xgboost", "Delay"),
            ("xgboost", "Queue_Length"),
        ]
        if k in models_map
    ]

    for row_start in range(0, len(ordered_keys), 2):
        row_cols = st.columns(2)
        for offset in range(2):
            pos = row_start + offset
            if pos >= len(ordered_keys):
                continue
            algo, tgt = ordered_keys[pos]
            model_obj = models_map[(algo, tgt)]
            is_rf = algo == "random_forest"
            algo_lbl = "Random Forest" if is_rf else "XGBoost"
            n_t = get_rf_tree_count(model_obj) if is_rf else get_xgb_tree_count(model_obj)
            t_idx = min(int(overview_tree_num) - 1, max(0, n_t - 1))

            with row_cols[offset]:
                st.markdown(f"**{'🌲' if is_rf else '⚡'} {algo_lbl} — Target `{tgt}` (Pohon #{t_idx + 1}/{n_t})**")
                try:
                    png_b = (
                        render_rf_tree_png(
                            model_obj,
                            feature_names=feature_names,
                            tree_idx=t_idx,
                            max_depth=int(overview_depth),
                            title=f"{algo_lbl} ({tgt}) • Pohon #{t_idx + 1}",
                            dpi=125,
                        )
                        if is_rf
                        else render_xgb_tree_png(
                            model_obj,
                            tree_idx=t_idx,
                            max_depth=int(overview_depth),
                            title=f"{algo_lbl} ({tgt}) • Pohon #{t_idx + 1}",
                            dpi=125,
                        )
                    )
                    st.image(png_b, use_container_width=True)
                    exp_ov = (
                        explain_rf_tree(
                            model_obj,
                            feature_names=feature_names,
                            target_name=tgt,
                            tree_idx=t_idx,
                            max_depth=int(overview_depth),
                        )
                        if is_rf
                        else explain_xgb_tree(
                            model_obj,
                            target_name=tgt,
                            tree_idx=t_idx,
                            max_depth=int(overview_depth),
                        )
                    )
                    _render_tree_explanation_box(
                        exp_ov,
                        compact=True,
                        expander_label=f"🔍 Rincian Penjelasan {algo_lbl} ({tgt}) Pohon #{t_idx + 1}",
                    )
                except Exception as err:
                    st.warning(f"Gagal merender {algo_lbl} ({tgt}): {err}")

    st.markdown("---")
    st.markdown("#### 🧭 Distribusi Fitur Akar (Root Split) Lintas Seluruh Pohon")
    st.caption(
        "Grafik berikut menghitung fitur mana yang paling sering dipilih sebagai percabangan teratas (Root Node) "
        "di seluruh pohon Random Forest & XGBoost pada dataset aktif."
    )

    root_records: List[Dict[str, Any]] = []
    for algo, tgt in ordered_keys:
        model_obj = models_map[(algo, tgt)]
        df_s = (
            extract_rf_trees_summary(model_obj, feature_names)
            if algo == "random_forest"
            else extract_xgb_trees_summary(model_obj)
        )
        if not df_s.empty and "Fitur_Akar" in df_s.columns:
            vc = df_s["Fitur_Akar"].value_counts()
            for feat_name, cnt in vc.items():
                root_records.append({
                    "Fitur_Akar": str(feat_name),
                    "Jumlah_Pohon": int(cnt),
                    "Model_Target": f"{'RF' if algo == 'random_forest' else 'XGB'} — {tgt}",
                })

    if root_records:
        df_root = pd.DataFrame(root_records)
        fig_root = px.bar(
            df_root,
            x="Fitur_Akar",
            y="Jumlah_Pohon",
            color="Model_Target",
            barmode="group",
            color_discrete_sequence=[COLOR_BLUE_PRIMARY, COLOR_NAVY, COLOR_TEAL, "#6366F1"],
        )
        fig_root = apply_plotly_theme(
            fig_root,
            title=f"Frekuensi Fitur Akar Lintas Semua Pohon ({dataset_name})",
            xaxis_title="Fitur Fisik (Root Split)",
            yaxis_title="Jumlah Pohon",
            height=380,
        )
        st.plotly_chart(fig_root, use_container_width=True, key=f"{key_prefix}_root_freq_chart")
        with st.container(border=True):
            st.markdown(explain_root_split_chart(df_root, dataset_name=dataset_name))


def render_decision_tree_page():
    """Render Menu 12 — Dynamic Decision Tree Visualizer synchronized with uploaded dataset."""
    render_page_header(
        category="INTERPRETABILITAS MODEL",
        menu_number=12,
        title="Diagram Pohon Keputusan (Decision Tree Visualizer)",
        description="Visualisasi lengkap diagram pohon keputusan Random Forest & XGBoost (Delay & Queue Length) yang otomatis berubah menyesuaikan berkas dataset yang Anda unggah.",
        badges=[
            ("Dinamis per Upload", BADGE_PRIMARY),
            ("RF & XGBoost Trees", BADGE_NAVY),
            ("Semua Pohon + Ekspor PNG", BADGE_INFO),
            ("Isolasi Sesi", BADGE_SUCCESS),
        ],
    )

    render_disclaimer_banner()

    engine = get_shared_prediction_engine()
    pipeline = UserDatasetPipeline(pretrained_engine=engine)
    workspace = get_user_session_workspace()

    # 1. Sumber Data & Unggah Berkas Langsung (Sinkron dengan Menu 2, 5, 9, 10)
    st.markdown(
        '<div class="traffic-section-header">1. Dataset Sumber Pohon Keputusan (Unggah Baru atau Pakai Sesi Aktif)</div>',
        unsafe_allow_html=True,
    )

    banner_slot = st.empty()

    col_up1, col_up2 = st.columns([4, 1])
    with col_up1:
        uploaded_file = st.file_uploader(
            f"Unggah Berkas Baru (.csv / .xlsx berlabel Delay & Queue_Length • Maks. {MAX_UPLOAD_SIZE_MB} MB) — Pohon Keputusan Otomatis Berubah:",
            type=["csv", "xlsx", "xls"],
            help="Anda juga dapat mengunggah di Menu 2 atau Menu 9. Setiap kali berkas baru berlabel diunggah, seluruh diagram pohon Random Forest & XGBoost langsung dibangun ulang sesuai data baru tersebut.",
            key="menu12_file_uploader",
        )
    with col_up2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Reset Sesi", use_container_width=True, key="menu12_reset_btn"):
            reset_user_session_workspace()
            st.rerun()

    if uploaded_file is not None:
        selected_sheet: Any = 0
        ext_up = Path(uploaded_file.name).suffix.lower()
        ds_name = uploaded_file.name

        if ext_up in (".xlsx", ".xls"):
            sheets, sheet_err = inspect_excel_sheets(uploaded_file)
            if sheet_err:
                st.error(sheet_err)
                return
            if len(sheets) > 1:
                selected_sheet = st.selectbox(
                    f"📑 Berkas Excel `{uploaded_file.name}` memiliki {len(sheets)} sheet — pilih sheet:",
                    options=sheets,
                    key="menu12_excel_sheet",
                )
                ds_name = f"{uploaded_file.name} [{selected_sheet}]"
            elif len(sheets) == 1:
                selected_sheet = sheets[0]

        df_loaded, load_err = validate_and_load_uploaded_dataframe(
            uploaded_file,
            allowed_extensions=(".csv", ".xlsx", ".xls"),
            sheet_name=selected_sheet,
        )
        if load_err:
            st.error(load_err)
            return

        preserved_manual = (
            dict(workspace.manual_mapping)
            if (
                workspace.active_dataset_name == ds_name
                and workspace.active_raw_df is not None
                and workspace.active_raw_df.shape == df_loaded.shape
                and list(workspace.active_raw_df.columns) == list(df_loaded.columns)
            )
            else None
        )
        pipeline.load_into_workspace(
            workspace,
            df_loaded,
            dataset_name=ds_name,
            manual_mapping=preserved_manual,
            source_label="Eksternal (Unggahan Menu 12)",
        )

    # Tentukan apakah pohon berasal dari dataset pengguna atau mode referensi sintetis bawaan
    active_sig = _compute_dataset_signature(workspace)
    analysis = workspace.active_analysis

    models_map: Dict[Tuple[str, str], Any] = {}
    feature_names: List[str] = []
    display_dataset_name = ""
    display_source_tag = ""
    n_train_disp = 0
    n_test_disp = 0
    trained_at_disp = "-"
    is_user_trees = False

    if active_sig is not None and analysis is not None:
        if analysis.scenario == "A_TRAINING_AND_EVALUATION":
            if not analysis.can_train_new_models:
                st.warning(
                    f"⚠️ Dataset aktif `{workspace.active_dataset_name}` memiliki jumlah baris terlalu kecil "
                    f"({analysis.row_count} baris) untuk membangun pohon keputusan yang valid. "
                    f"Minimal dibutuhkan {pipeline.trainer.min_rows} baris."
                )
            else:
                # Periksa apakah model sesi sudah dilatih tepat untuk dataset aktif ini
                already_trained_for_sig = (
                    workspace.training_result is not None
                    and st.session_state.get("tree_trained_dataset_sig") == active_sig
                    and workspace.training_result.dataset_name == workspace.active_dataset_name
                )
                # Juga terima hasil training dari Menu 9 bila nama dataset & jumlah baris awal cocok
                trained_from_menu9 = (
                    workspace.training_result is not None
                    and workspace.training_result.dataset_name == workspace.active_dataset_name
                    and workspace.training_result.cleaning_report.initial_rows == len(workspace.active_raw_df)
                )

                if not (already_trained_for_sig or trained_from_menu9):
                    try:
                        with st.status(
                            f"Dataset baru `{workspace.active_dataset_name}` terdeteksi — melatih RF & XGBoost untuk memperbarui semua diagram pohon keputusan...",
                            expanded=True,
                        ) as tree_status:
                            st.write("1. Membersihkan data & melakukan split anti-leakage 80:20...")
                            tr_new = pipeline.run_scenario_a_training(
                                workspace=workspace,
                                missing_strategy="drop",
                                test_size=0.20,
                                chronological=False,
                            )
                            st.session_state["tree_trained_dataset_sig"] = active_sig
                            st.write(
                                f"2. Selesai! Pohon keputusan RF & XGBoost untuk target "
                                f"`{', '.join(tr_new.target_names)}` berhasil dibangun dari `{tr_new.dataset_name}`."
                            )
                            tree_status.update(
                                label=f"✅ Diagram pohon keputusan berhasil diperbarui sesuai berkas `{tr_new.dataset_name}`!",
                                state="complete",
                                expanded=False,
                            )
                    except Exception as exc:
                        st.error(f"Gagal membangun pohon keputusan dari dataset `{workspace.active_dataset_name}`: {exc}")

                # Pengaturan pelatihan ulang opsional (misal strategi missing / split kronologis)
                with st.expander("⚙️ Pengaturan Ulang Pelatihan Pohon (Opsional: Strategi Missing / Chronological Split)"):
                    col_rt1, col_rt2, col_rt3 = st.columns([2, 2, 1.5])
                    with col_rt1:
                        retrain_missing = st.selectbox(
                            "Strategi Missing Values:",
                            ["drop", "median", "mean"],
                            key="menu12_retrain_missing",
                        )
                    with col_rt2:
                        retrain_split = st.selectbox(
                            "Strategi Split (80:20):",
                            ["random", "chronological"],
                            key="menu12_retrain_split",
                        )
                    with col_rt3:
                        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                        if st.button("🔄 Latih Ulang Pohon", type="primary", use_container_width=True, key="menu12_retrain_btn"):
                            try:
                                with st.status("Melatih ulang model & memperbarui diagram pohon...", expanded=True) as rt_status:
                                    time_col = analysis.time_columns_detected[0] if analysis.time_columns_detected else None
                                    pipeline.run_scenario_a_training(
                                        workspace=workspace,
                                        missing_strategy=retrain_missing,
                                        test_size=0.20,
                                        chronological=(retrain_split == "chronological"),
                                        time_column=time_col,
                                    )
                                    st.session_state["tree_trained_dataset_sig"] = active_sig
                                    rt_status.update(label="✅ Pohon keputusan berhasil dilatih ulang!", state="complete", expanded=False)
                            except Exception as exc:
                                st.error(f"Gagal melatih ulang pohon: {exc}")

                if workspace.training_result is not None:
                    tr = workspace.training_result
                    models_map = dict(tr.models)
                    feature_names = list(tr.feature_names)
                    display_dataset_name = tr.dataset_name
                    display_source_tag = f"Dataset Pengguna • Sesi {workspace.session_id}"
                    n_train_disp = tr.n_train
                    n_test_disp = tr.n_test
                    trained_at_disp = tr.trained_at
                    is_user_trees = True
                    banner_slot.success(
                        f"🌳 **Pohon Keputusan Aktif dari Dataset Unggahan (`{workspace.session_id}`):** "
                        f"**`{tr.dataset_name}`** (Train={tr.n_train}, Test={tr.n_test}, dilatih pada `{tr.trained_at}`). "
                        "Unggah berkas baru di atas kapan saja untuk melihat seluruh diagram pohon berubah otomatis."
                    )

        elif analysis.scenario == "B_INFERENCE_ONLY":
            banner_slot.info(
                f"ℹ️ Dataset aktif **`{workspace.active_dataset_name}`** berstatus **Skenario B (Tanpa Target Aktual `Delay`/`Queue_Length`)**. "
                "Untuk membentuk pohon keputusan baru langsung dari data unggahan, diperlukan kolom target aktual (`Delay` dan/atau `Queue_Length`). "
                "Anda dapat mengunggah dataset berlabel di atas atau mengaktifkan pratinjau pohon **Model Bawaan Sintetis** di bawah."
            )
        else:
            banner_slot.error(
                f"❌ Dataset aktif **`{workspace.active_dataset_name}`** berstatus **Skenario C (Skema Tidak Kompatibel)**. "
                "Silakan lengkapi pemetaan kolom pada **Menu 2 (Penjelajah Kumpulan Data)** atau unggah berkas berlabel yang kompatibel."
            )
    else:
        banner_slot.info(
            "📂 **Belum Ada Dataset Unggahan pada Sesi Ini.** "
            "Unggah berkas CSV/Excel berlabel (`Delay` dan/atau `Queue_Length`) di atas atau melalui **Menu 2** untuk menghasilkan diagram pohon keputusan langsung dari data Anda."
        )

    # Opsi transparan untuk meninjau pohon Model Bawaan Sintetis bila belum ada pohon pengguna
    if not is_user_trees:
        show_builtin = st.checkbox(
            "🔬 Tampilkan Diagram Pohon Model Bawaan Sintetis (`dataset/dummy_traffic.csv` — Hanya Referensi Sintetis)",
            value=False,
            key="menu12_show_builtin_ref",
        )
        if not show_builtin:
            return

        # Muat 4 model baseline sintetis dari engine read-only bersama
        for algo_key in ("random_forest", "xgboost"):
            for tgt in ("Delay", "Queue_Length"):
                try:
                    m_obj = engine._load_model(model_name=algo_key, target=tgt, source_type="synthetic")
                    models_map[(algo_key, tgt)] = m_obj
                except Exception:
                    continue
        feature_names = [
            "Traffic_Volume",
            "Capacity",
            "Degree_of_Saturation",
            "Cycle_Time",
            "Effective_Green_Time",
            "Red_Time",
            "Green_Ratio",
            "Approach_Lanes",
        ]
        display_dataset_name = "dummy_traffic.csv (Bawaan Sintetis)"
        display_source_tag = "Model Bawaan Sintetis (Referensi)"
        n_train_disp = 1200
        n_test_disp = 300
        trained_at_disp = "Artefak Bawaan"
        st.warning(
            "🔬 **Mode Referensi Model Bawaan Sintetis:** Diagram di bawah berasal dari `saved_models/synthetic_*.joblib` "
            "(`dataset/dummy_traffic.csv`), bukan dari data unggahan pengguna."
        )

    if not models_map:
        st.warning("Belum ada model terlatih yang tersedia untuk divisualisasikan.")
        return

    # 2. Ringkasan Identitas & Sidik Jari Struktur Pohon (Membuktikan Perubahan Data)
    total_trees_all = sum(
        get_rf_tree_count(m) if algo == "random_forest" else get_xgb_tree_count(m)
        for (algo, _), m in models_map.items()
    )
    tree_fp = compute_tree_structure_fingerprint(models_map, feature_names)
    targets_present = sorted({tgt for _, tgt in models_map.keys()})

    st.markdown(
        '<div class="traffic-section-header">2. Identitas Dataset & Sidik Jari Struktur Pohon Keputusan</div>',
        unsafe_allow_html=True,
    )
    col_k1, col_k2, col_k3, col_k4 = st.columns(4)
    with col_k1:
        render_kpi_card(
            label="Dataset Sumber Pohon",
            value=f"{n_train_disp + n_test_disp:,}",
            unit="baris",
            caption=f"{display_dataset_name}",
            border_accent=COLOR_NAVY,
        )
    with col_k2:
        render_kpi_card(
            label="Total Pohon Dihasilkan",
            value=f"{total_trees_all:,}",
            unit="pohon",
            caption=f"{len(models_map)} model ({', '.join(targets_present)})",
            border_accent=COLOR_BLUE_PRIMARY,
        )
    with col_k3:
        render_kpi_card(
            label="Partisi Latih / Uji",
            value=f"{n_train_disp} / {n_test_disp}",
            unit="sampel",
            caption=f"Waktu: {trained_at_disp}",
            border_accent=COLOR_TEAL,
        )
    with col_k4:
        render_kpi_card(
            label="Sidik Jari Pohon",
            value=f"{tree_fp}",
            unit="",
            caption="Hash struktur split (berubah tiap data baru)",
            border_accent=COLOR_SUCCESS,
        )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # 3. Tab Lengkap Seluruh Diagram Pohon Keputusan
    st.markdown(
        '<div class="traffic-section-header">3. Eksplorasi Semua Diagram Pohon Keputusan (Random Forest & XGBoost)</div>',
        unsafe_allow_html=True,
    )

    ordered_pairs = [
        p for p in [
            ("random_forest", "Delay"),
            ("random_forest", "Queue_Length"),
            ("xgboost", "Delay"),
            ("xgboost", "Queue_Length"),
        ]
        if p in models_map
    ]

    tab_labels = ["📊 Semua Model (Grid 4 Pohon)"] + [
        f"{'🌲 RF' if algo == 'random_forest' else '⚡ XGB'} — {tgt}"
        for algo, tgt in ordered_pairs
    ]
    tabs = st.tabs(tab_labels)

    safe_key_base = f"m12_{tree_fp}"
    with tabs[0]:
        _render_overview_all_trees_tab(
            models_map=models_map,
            feature_names=feature_names,
            dataset_name=display_dataset_name,
            source_tag=display_source_tag,
            key_prefix=f"{safe_key_base}_ov",
        )

    for idx_p, (algo, tgt) in enumerate(ordered_pairs, start=1):
        with tabs[idx_p]:
            _render_single_model_tree_tab(
                algo=algo,
                target=tgt,
                model_obj=models_map[(algo, tgt)],
                feature_names=feature_names,
                dataset_name=display_dataset_name,
                source_tag=display_source_tag,
                key_prefix=f"{safe_key_base}_{algo}_{tgt}",
            )
