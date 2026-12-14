"""Decision Tree Extraction & Headless Visualization Module for Traffic ML Studio.

Supports both:
- Random Forest Regressor (sklearn DecisionTreeRegressor estimators)
- XGBoost Regressor (pure-Python Matplotlib layout from booster.trees_to_dataframe(),
  requiring ZERO external Graphviz system binary for full Linux cloud compatibility).

All figures are rendered in headless Agg mode and explicitly closed to keep RAM flat
in multiuser cloud deployments.
"""

from __future__ import annotations

import hashlib
import io
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.tree import export_text, plot_tree


# Modern Traffic Analytics Palette
_NAVY = "#142D4E"
_BLUE = "#2563EB"
_BLUE_LIGHT = "#EFF6FF"
_TEAL = "#0F9D91"
_TEAL_LIGHT = "#F0FDFA"
_BORDER = "#94A3B8"
_TEXT = "#172B4D"
_MUTED = "#475569"

_FEATURE_LABELS_ID: Dict[str, Tuple[str, str]] = {
    "Traffic_Volume": ("Volume Lalu Lintas", "smp/jam"),
    "Capacity": ("Kapasitas Pendekat", "smp/jam"),
    "Degree_of_Saturation": ("Derajat Kejenuhan (DS)", "rasio"),
    "Cycle_Time": ("Waktu Siklus", "detik"),
    "Effective_Green_Time": ("Waktu Hijau Efektif", "detik"),
    "Red_Time": ("Waktu Merah", "detik"),
    "Green_Ratio": ("Rasio Waktu Hijau (g/C)", "rasio"),
    "Approach_Lanes": ("Jumlah Lajur Pendekat", "lajur"),
}


def _describe_feature(feat_name: str) -> str:
    """Return human-readable Indonesian label with unit for a feature name."""
    info = _FEATURE_LABELS_ID.get(feat_name)
    if info is None:
        return f"`{feat_name}`"
    label, unit = info
    return f"`{feat_name}` ({label}, {unit})"


def _target_unit(target_name: str) -> str:
    return "detik/smp" if "delay" in str(target_name).lower() else "meter"


def _unwrap_sklearn_rf(model_obj: Any) -> Any:
    """Return underlying sklearn RandomForestRegressor from wrapper or raw estimator."""
    return getattr(model_obj, "model", model_obj)


def _unwrap_xgb(model_obj: Any) -> Any:
    """Return underlying XGBRegressor from wrapper or raw estimator."""
    return getattr(model_obj, "model", model_obj)


# =============================================================================
# RANDOM FOREST TREE EXTRACTION & RENDERING
# =============================================================================

def get_rf_tree_count(rf_model: Any) -> int:
    """Return number of trees in a fitted Random Forest model."""
    est = _unwrap_sklearn_rf(rf_model)
    estimators = getattr(est, "estimators_", None)
    return len(estimators) if estimators is not None else 0


def extract_rf_trees_summary(
    rf_model: Any,
    feature_names: List[str],
) -> pd.DataFrame:
    """Summarize all decision trees in a fitted Random Forest Regressor."""
    est = _unwrap_sklearn_rf(rf_model)
    estimators = getattr(est, "estimators_", [])
    rows: List[Dict[str, Any]] = []

    for idx, dt in enumerate(estimators):
        tree_ = dt.tree_
        root_feat_idx = int(tree_.feature[0])
        if root_feat_idx >= 0 and root_feat_idx < len(feature_names):
            root_feat = feature_names[root_feat_idx]
            root_thresh = round(float(tree_.threshold[0]), 4)
        else:
            root_feat = "Leaf"
            root_thresh = np.nan

        rows.append({
            "Pohon_Ke": idx + 1,
            "Fitur_Akar": root_feat,
            "Ambang_Akar": root_thresh,
            "Kedalaman": int(tree_.max_depth),
            "Total_Node": int(tree_.node_count),
            "Jumlah_Daun": int(dt.get_n_leaves()),
            "Sampel_Akar": int(tree_.n_node_samples[0]),
            "Nilai_Rata2_Akar": round(float(tree_.value[0].ravel()[0]), 4),
        })

    return pd.DataFrame(rows)


def render_rf_tree_png(
    rf_model: Any,
    feature_names: List[str],
    tree_idx: int = 0,
    max_depth: Optional[int] = 3,
    title: str = "",
    dpi: int = 150,
) -> bytes:
    """Render a single Random Forest DecisionTreeRegressor as a crisp PNG byte buffer."""
    est = _unwrap_sklearn_rf(rf_model)
    estimators = getattr(est, "estimators_", [])
    if not estimators:
        raise ValueError("Model Random Forest belum dilatih atau tidak memiliki pohon.")
    if tree_idx < 0 or tree_idx >= len(estimators):
        raise IndexError(f"Indeks pohon Random Forest ({tree_idx}) di luar rentang 0..{len(estimators) - 1}.")

    dt = estimators[tree_idx]
    eff_depth = min(int(dt.tree_.max_depth), int(max_depth)) if max_depth is not None else int(dt.tree_.max_depth)
    eff_depth = max(1, min(eff_depth, 6))

    fig_w = max(12.0, min(26.0, 4.2 * (2 ** min(eff_depth, 3))))
    fig_h = max(5.5, 2.1 * (eff_depth + 1))
    fontsize = 9 if eff_depth <= 3 else (8 if eff_depth == 4 else 7)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    plot_tree(
        dt,
        max_depth=max_depth,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        impurity=True,
        precision=3,
        fontsize=fontsize,
        ax=ax,
    )

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", color=_NAVY, pad=12)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return buf.getvalue()


def export_rf_tree_rules(
    rf_model: Any,
    feature_names: List[str],
    tree_idx: int = 0,
    max_depth: int = 4,
) -> str:
    """Return human-readable IF-THEN decision rules for a single Random Forest tree."""
    est = _unwrap_sklearn_rf(rf_model)
    estimators = getattr(est, "estimators_", [])
    if tree_idx < 0 or tree_idx >= len(estimators):
        raise IndexError(f"Indeks pohon Random Forest ({tree_idx}) di luar rentang.")
    return export_text(
        estimators[tree_idx],
        feature_names=list(feature_names),
        max_depth=max_depth,
        decimals=3,
    )


def export_all_rf_rules_text(
    rf_model: Any,
    feature_names: List[str],
    dataset_name: str = "",
    target_name: str = "",
    max_depth: int = 4,
) -> str:
    """Export IF-THEN text rules for every tree in a Random Forest ensemble."""
    n_trees = get_rf_tree_count(rf_model)
    lines = [
        f"ATURAN POHON KEPUTUSAN RANDOM FOREST — Target: {target_name}",
        f"Dataset Sumber: {dataset_name}",
        f"Total Pohon: {n_trees} | Kedalaman Ekspor Maksimal: {max_depth}",
        "=" * 76,
        "",
    ]
    for i in range(n_trees):
        lines.append(f"--- POHON #{i + 1} (dari {n_trees}) ---")
        lines.append(export_rf_tree_rules(rf_model, feature_names, tree_idx=i, max_depth=max_depth))
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# XGBOOST TREE EXTRACTION & PURE-PYTHON RENDERING (ZERO GRAPHVIZ DEPENDENCY)
# =============================================================================

def get_xgb_trees_dataframe(xgb_model: Any) -> pd.DataFrame:
    """Extract all boosting trees as a structured DataFrame from XGBRegressor."""
    est = _unwrap_xgb(xgb_model)
    booster = est.get_booster()
    return booster.trees_to_dataframe()


def get_xgb_tree_count(xgb_model: Any) -> int:
    """Return total number of boosting trees in a fitted XGBRegressor."""
    df = get_xgb_trees_dataframe(xgb_model)
    if df.empty:
        return 0
    return int(df["Tree"].nunique())


def _compute_xgb_tree_depth(tree_df: pd.DataFrame) -> int:
    """Compute maximum depth of a single XGBoost tree DataFrame."""
    if tree_df.empty:
        return 0
    nodes = {str(r["ID"]): r for _, r in tree_df.iterrows()}
    root_id = str(tree_df.iloc[0]["ID"])

    def _depth(nid: str) -> int:
        row = nodes.get(nid)
        if row is None or str(row["Feature"]) == "Leaf":
            return 0
        left_d = _depth(str(row["Yes"])) if pd.notna(row["Yes"]) else 0
        right_d = _depth(str(row["No"])) if pd.notna(row["No"]) else 0
        return 1 + max(left_d, right_d)

    return _depth(root_id)


def extract_xgb_trees_summary(xgb_model: Any) -> pd.DataFrame:
    """Summarize all boosting trees in a fitted XGBRegressor."""
    df_all = get_xgb_trees_dataframe(xgb_model)
    if df_all.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for tree_id, grp in df_all.groupby("Tree", sort=True):
        grp_sorted = grp.sort_values("Node")
        root = grp_sorted.iloc[0]
        is_leaf_root = str(root["Feature"]) == "Leaf"
        leaves_mask = grp_sorted["Feature"].astype(str) == "Leaf"
        internal_mask = ~leaves_mask

        rows.append({
            "Pohon_Ke": int(tree_id) + 1,
            "Fitur_Akar": str(root["Feature"]),
            "Ambang_Akar": np.nan if is_leaf_root else round(float(root["Split"]), 4),
            "Kedalaman": _compute_xgb_tree_depth(grp_sorted),
            "Total_Node": int(len(grp_sorted)),
            "Jumlah_Daun": int(leaves_mask.sum()),
            "Gain_Akar": round(float(root["Gain"]), 4),
            "Total_Gain_Split": round(float(grp_sorted.loc[internal_mask, "Gain"].sum()), 4) if internal_mask.any() else 0.0,
            "Cover_Akar": round(float(root["Cover"]), 2),
        })

    return pd.DataFrame(rows)


def render_xgb_tree_png(
    xgb_model: Any,
    tree_idx: int = 0,
    max_depth: Optional[int] = 4,
    title: str = "",
    dpi: int = 150,
) -> bytes:
    """Render a single XGBoost boosting tree to PNG using pure Matplotlib (no Graphviz required)."""
    df_all = get_xgb_trees_dataframe(xgb_model)
    if df_all.empty:
        raise ValueError("Model XGBoost belum dilatih atau tidak memiliki pohon.")
    tree_df = df_all[df_all["Tree"] == tree_idx].sort_values("Node")
    if tree_df.empty:
        raise IndexError(f"Indeks pohon XGBoost ({tree_idx}) tidak ditemukan.")

    nodes: Dict[str, Any] = {str(r["ID"]): r for _, r in tree_df.iterrows()}
    root_id = str(tree_df.iloc[0]["ID"])

    # Assign clean horizontal leaf positions (in-order traversal) and vertical depth coordinates
    positions: Dict[str, Tuple[float, float]] = {}
    visible_edges: List[Tuple[str, str, str]] = []
    truncated_nodes: set = set()
    leaf_cursor = [0]

    def _layout(nid: str, depth: int) -> float:
        row = nodes[nid]
        is_leaf = str(row["Feature"]) == "Leaf"
        at_cutoff = (max_depth is not None) and (depth >= max_depth) and (not is_leaf)
        if is_leaf or at_cutoff:
            x = float(leaf_cursor[0])
            leaf_cursor[0] += 1
            positions[nid] = (x, float(-depth))
            if at_cutoff:
                truncated_nodes.add(nid)
            return x

        left_id = str(row["Yes"])
        right_id = str(row["No"])
        lx = _layout(left_id, depth + 1)
        rx = _layout(right_id, depth + 1)
        cx = (lx + rx) / 2.0
        positions[nid] = (cx, float(-depth))
        visible_edges.append((nid, left_id, "Ya (<)"))
        visible_edges.append((nid, right_id, "Tidak (>=)"))
        return cx

    _layout(root_id, 0)

    n_leaves_vis = max(1, leaf_cursor[0])
    actual_depth_vis = int(max(abs(y) for _, y in positions.values())) if positions else 0

    fig_w = max(11.0, min(26.0, n_leaves_vis * 2.55))
    fig_h = max(4.8, (actual_depth_vis + 1) * 2.15)
    fontsize = 8.5 if n_leaves_vis <= 8 else (7.3 if n_leaves_vis <= 16 else 6.2)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.axis("off")

    box_w = 0.84
    box_h = 0.46

    # Draw directed edges first
    for parent_id, child_id, edge_lbl in visible_edges:
        px, py = positions[parent_id]
        cx, cy = positions[child_id]
        ax.annotate(
            "",
            xy=(cx, cy + box_h / 2.0),
            xytext=(px, py - box_h / 2.0),
            arrowprops=dict(arrowstyle="-|>", color=_BORDER, lw=1.35, shrinkA=2, shrinkB=2),
            zorder=1,
        )
        mx = (px + cx) / 2.0
        my = (py + cy) / 2.0 + 0.04
        lbl_color = _BLUE if edge_lbl.startswith("Ya") else "#B45309"
        ax.text(
            mx,
            my,
            edge_lbl,
            ha="center",
            va="center",
            fontsize=max(6.0, fontsize - 1.1),
            fontweight="bold",
            color=lbl_color,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
            zorder=2,
        )

    # Draw decision & leaf boxes
    for nid, (x, y) in positions.items():
        row = nodes[nid]
        is_leaf = str(row["Feature"]) == "Leaf"
        if is_leaf:
            fc = _TEAL_LIGHT
            ec = _TEAL
            label_txt = (
                f"Leaf (Δŷ)\n"
                f"{float(row['Gain']):+.4f}\n"
                f"cover={float(row['Cover']):.1f}"
            )
        else:
            fc = _BLUE_LIGHT
            ec = _BLUE
            feat_str = str(row["Feature"])
            split_val = float(row["Split"])
            suffix = "\n[...cabang dipangkas]" if nid in truncated_nodes else ""
            label_txt = (
                f"{feat_str}\n"
                f"< {split_val:.3f}\n"
                f"gain={float(row['Gain']):.2f} | cov={float(row['Cover']):.0f}{suffix}"
            )

        patch = FancyBboxPatch(
            (x - box_w / 2.0, y - box_h / 2.0),
            box_w,
            box_h,
            boxstyle="round,pad=0.05,rounding_size=0.08",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
            zorder=3,
        )
        ax.add_patch(patch)
        ax.text(
            x,
            y,
            label_txt,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=_TEXT,
            fontweight="semibold" if not is_leaf else "normal",
            zorder=4,
        )

    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    ax.set_xlim(min(xs) - 0.75, max(xs) + 0.75)
    ax.set_ylim(min(ys) - 0.55, max(ys) + 0.55)

    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", color=_NAVY, pad=10)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return buf.getvalue()


def export_xgb_tree_rules(
    xgb_model: Any,
    tree_idx: int = 0,
    max_depth: int = 5,
) -> str:
    """Export readable IF-THEN text rules for a single XGBoost boosting tree."""
    df_all = get_xgb_trees_dataframe(xgb_model)
    tree_df = df_all[df_all["Tree"] == tree_idx].sort_values("Node")
    if tree_df.empty:
        raise IndexError(f"Indeks pohon XGBoost ({tree_idx}) tidak ditemukan.")

    nodes = {str(r["ID"]): r for _, r in tree_df.iterrows()}
    root_id = str(tree_df.iloc[0]["ID"])
    out_lines: List[str] = []

    def _walk(nid: str, depth: int, prefix: str) -> None:
        row = nodes[nid]
        if str(row["Feature"]) == "Leaf":
            out_lines.append(f"{prefix}leaf weight (Δŷ) = {float(row['Gain']):+.4f} (cover={float(row['Cover']):.1f})")
            return
        if depth >= max_depth:
            out_lines.append(f"{prefix}{row['Feature']} < {float(row['Split']):.3f} [...]")
            return
        feat = str(row["Feature"])
        sp = float(row["Split"])
        out_lines.append(f"{prefix}if {feat} < {sp:.3f} (gain={float(row['Gain']):.2f}):")
        _walk(str(row["Yes"]), depth + 1, prefix + "|   ")
        out_lines.append(f"{prefix}else ({feat} >= {sp:.3f}):")
        _walk(str(row["No"]), depth + 1, prefix + "|   ")

    _walk(root_id, 0, "")
    return "\n".join(out_lines)


def export_all_xgb_rules_text(
    xgb_model: Any,
    dataset_name: str = "",
    target_name: str = "",
    max_depth: int = 5,
) -> str:
    """Export IF-THEN text rules for every boosting tree in an XGBoost ensemble."""
    n_trees = get_xgb_tree_count(xgb_model)
    lines = [
        f"ATURAN POHON KEPUTUSAN XGBOOST — Target: {target_name}",
        f"Dataset Sumber: {dataset_name}",
        f"Total Pohon Boosting: {n_trees} | Kedalaman Ekspor Maksimal: {max_depth}",
        "=" * 76,
        "",
    ]
    for i in range(n_trees):
        lines.append(f"--- POHON BOOSTING #{i + 1} (dari {n_trees}) ---")
        lines.append(export_xgb_tree_rules(xgb_model, tree_idx=i, max_depth=max_depth))
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# TREE STRUCTURE FINGERPRINT (PROVES TREES CHANGE DYNAMICALLY WITH NEW DATA)
# =============================================================================

def compute_tree_structure_fingerprint(
    models_map: Dict[Tuple[str, str], Any],
    feature_names: List[str],
) -> str:
    """Compute a deterministic short SHA-256 fingerprint of trained RF & XGBoost tree structures.

    Changes immediately whenever a new dataset produces different split features,
    thresholds, or leaf prediction values.
    """
    h = hashlib.sha256()
    for key in sorted(models_map.keys()):
        algo, target = key
        model_obj = models_map[key]
        h.update(f"{algo}|{target}|".encode("utf-8"))
        if algo == "random_forest":
            summ = extract_rf_trees_summary(model_obj, feature_names)
            sample_str = summ.head(20).to_csv(index=False)
            h.update(sample_str.encode("utf-8"))
        elif algo == "xgboost":
            summ = extract_xgb_trees_summary(model_obj)
            sample_str = summ.head(20).to_csv(index=False)
            h.update(sample_str.encode("utf-8"))
    return h.hexdigest()[:12]


# =============================================================================
# DATA-DRIVEN TREE & CHART EXPLANATION GENERATORS (READ DIRECTLY FROM MODEL)
# =============================================================================

def explain_rf_tree(
    rf_model: Any,
    feature_names: List[str],
    target_name: str,
    tree_idx: int = 0,
    max_depth: Optional[int] = 3,
) -> Dict[str, Any]:
    """Generate an accurate, data-driven Indonesian explanation directly from a single RF tree."""
    est = _unwrap_sklearn_rf(rf_model)
    estimators = getattr(est, "estimators_", [])
    if not estimators or tree_idx < 0 or tree_idx >= len(estimators):
        raise IndexError(f"Indeks pohon Random Forest ({tree_idx}) tidak valid.")

    dt = estimators[tree_idx]
    tree_ = dt.tree_
    unit = _target_unit(target_name)
    actual_depth = int(tree_.max_depth)
    n_leaves = int(dt.get_n_leaves())
    n_nodes = int(tree_.node_count)
    root_samples = int(tree_.n_node_samples[0])
    root_val = float(tree_.value[0].ravel()[0])
    root_mse = float(tree_.impurity[0])

    # Leaf values across the entire tree
    is_leaf_arr = (tree_.children_left == -1) & (tree_.children_right == -1)
    leaf_vals = tree_.value[is_leaf_arr].ravel()
    min_leaf = float(np.min(leaf_vals)) if len(leaf_vals) else root_val
    max_leaf = float(np.max(leaf_vals)) if len(leaf_vals) else root_val

    root_feat_idx = int(tree_.feature[0])
    if root_feat_idx >= 0 and root_feat_idx < len(feature_names):
        root_feat = feature_names[root_feat_idx]
        root_thresh = float(tree_.threshold[0])
        left_id = int(tree_.children_left[0])
        right_id = int(tree_.children_right[0])
        left_val = float(tree_.value[left_id].ravel()[0])
        right_val = float(tree_.value[right_id].ravel()[0])
        left_n = int(tree_.n_node_samples[left_id])
        right_n = int(tree_.n_node_samples[right_id])

        left_next_idx = int(tree_.feature[left_id])
        right_next_idx = int(tree_.feature[right_id])
        left_next = (
            f"dilanjutkan pemecahan pada `{feature_names[left_next_idx]}`"
            if 0 <= left_next_idx < len(feature_names)
            else "langsung menuju daun akhir"
        )
        right_next = (
            f"dilanjutkan pemecahan pada `{feature_names[right_next_idx]}`"
            if 0 <= right_next_idx < len(feature_names)
            else "langsung menuju daun akhir"
        )

        direction_note = (
            f"nilai `{target_name}` cenderung **lebih tinggi** di sisi kanan (`{right_val:.2f}` vs `{left_val:.2f}` {unit})"
            if right_val >= left_val
            else f"nilai `{target_name}` cenderung **lebih tinggi** di sisi kiri (`{left_val:.2f}` vs `{right_val:.2f}` {unit})"
        )

        short_summary = (
            f"Pohon #{tree_idx + 1} memulai pemisahan pada {_describe_feature(root_feat)} dengan ambang **`<= {root_thresh:.3f}`** "
            f"(rata-rata akar `{root_val:.2f}` {unit}, {root_samples} sampel bootstrap). "
            f"Cabang kiri (`<= {root_thresh:.3f}`, {left_n} sampel) memiliki rata-rata **`{left_val:.2f}` {unit}**, "
            f"sedangkan cabang kanan (`> {root_thresh:.3f}`, {right_n} sampel) rata-rata **`{right_val:.2f}` {unit}**. "
            f"Rentang prediksi daun pada pohon ini adalah **`{min_leaf:.2f}` – `{max_leaf:.2f}` {unit}** "
            f"(kedalaman asli {actual_depth}, {n_leaves} daun)."
        )
        detail_bullets = [
            f"**Akar Keputusan (Root Node):** Fitur paling menentukan di puncak pohon ini adalah {_describe_feature(root_feat)} dengan batas **`<= {root_thresh:.3f}`** (rata-rata target `{root_val:.2f}` {unit}, `squared_error` = `{root_mse:.2f}`, jumlah sampel bootstrap = `{root_samples}`).",
            f"**Cabang Kiri (Kondisi Terpenuhi: `{root_feat} <= {root_thresh:.3f}`):** Mencakup `{left_n}` sampel dengan rata-rata estimasi `{target_name}` sebesar **`{left_val:.2f}` {unit}**, lalu {left_next}.",
            f"**Cabang Kanan (Kondisi Tidak Terpenuhi: `{root_feat} > {root_thresh:.3f}`):** Mencakup `{right_n}` sampel dengan rata-rata estimasi `{target_name}` sebesar **`{right_val:.2f}` {unit}**, lalu {right_next}. Secara umum, {direction_note}.",
            f"**Struktur & Rentang Prediksi Daun:** Pohon memiliki kedalaman total `{actual_depth}` tingkat (`{n_nodes}` node, `{n_leaves}` daun) dengan estimasi `{target_name}` berkisar dari **`{min_leaf:.2f}`** hingga **`{max_leaf:.2f}` {unit}**. Pada Random Forest, prediksi akhir merupakan rata-rata keluaran seluruh pohon ensemble.",
            "**Cara Membaca Kotak Diagram:** Baris 1 = syarat pemisahan fitur; `squared_error` = galat kuadrat dalam simpul (semakin kecil semakin homogen); `samples` = jumlah data latih di simpul; `value` = estimasi nilai target langsung; warna kotak semakin gelap menandakan nilai `value` semakin besar.",
        ]
    else:
        root_feat = "Leaf"
        root_thresh = float("nan")
        short_summary = (
            f"Pohon #{tree_idx + 1} hanya terdiri dari 1 simpul daun dengan estimasi konstan **`{root_val:.2f}` {unit}** "
            f"dari `{root_samples}` sampel."
        )
        detail_bullets = [short_summary]

    if max_depth is not None and actual_depth > max_depth:
        detail_bullets.append(
            f"**Catatan Tampilan:** Diagram ditampilkan hingga kedalaman `{max_depth}` dari kedalaman asli `{actual_depth}` agar teks tetap terbaca jelas (ubah *Max Depth* ke `Penuh` untuk melihat seluruh percabangan)."
        )

    return {
        "algorithm": "Random Forest",
        "target": target_name,
        "tree_num": tree_idx + 1,
        "root_feature": root_feat,
        "root_threshold": root_thresh,
        "actual_depth": actual_depth,
        "n_leaves": n_leaves,
        "min_leaf": min_leaf,
        "max_leaf": max_leaf,
        "short_summary": short_summary,
        "detail_bullets": detail_bullets,
    }


def explain_xgb_tree(
    xgb_model: Any,
    target_name: str,
    tree_idx: int = 0,
    max_depth: Optional[int] = 4,
) -> Dict[str, Any]:
    """Generate an accurate, data-driven Indonesian explanation directly from a single XGBoost boosting tree."""
    df_all = get_xgb_trees_dataframe(xgb_model)
    tree_df = df_all[df_all["Tree"] == tree_idx].sort_values("Node")
    if tree_df.empty:
        raise IndexError(f"Indeks pohon XGBoost ({tree_idx}) tidak ditemukan.")

    unit = _target_unit(target_name)
    nodes = {str(r["ID"]): r for _, r in tree_df.iterrows()}
    root = tree_df.iloc[0]
    actual_depth = _compute_xgb_tree_depth(tree_df)
    leaves_df = tree_df[tree_df["Feature"].astype(str) == "Leaf"]
    internal_df = tree_df[tree_df["Feature"].astype(str) != "Leaf"]
    n_leaves = int(len(leaves_df))
    n_nodes = int(len(tree_df))
    min_leaf = float(leaves_df["Gain"].min()) if not leaves_df.empty else 0.0
    max_leaf = float(leaves_df["Gain"].max()) if not leaves_df.empty else 0.0
    total_gain = float(internal_df["Gain"].sum()) if not internal_df.empty else 0.0

    root_feat = str(root["Feature"])
    if root_feat != "Leaf":
        root_split = float(root["Split"])
        root_gain = float(root["Gain"])
        root_cover = float(root["Cover"])
        left_row = nodes.get(str(root["Yes"]))
        right_row = nodes.get(str(root["No"]))

        def _describe_child(child_row: Any) -> str:
            if child_row is None:
                return "tidak tersedia"
            if str(child_row["Feature"]) == "Leaf":
                return f"langsung ke daun koreksi **`Δŷ = {float(child_row['Gain']):+.4f}` {unit}** (`cover={float(child_row['Cover']):.1f}`)"
            return (
                f"berlanjut ke fitur `{child_row['Feature']} < {float(child_row['Split']):.3f}` "
                f"(`gain={float(child_row['Gain']):.2f}`, `cover={float(child_row['Cover']):.0f}`)"
            )

        left_desc = _describe_child(left_row)
        right_desc = _describe_child(right_row)

        short_summary = (
            f"Pohon Boosting #{tree_idx + 1} memecah data pertama kali pada {_describe_feature(root_feat)} "
            f"dengan batas **`< {root_split:.3f}`** (`gain = {root_gain:.2f}`, `cover = {root_cover:.0f}`). "
            f"Bobot koreksi daun (`Δŷ`) pada pohon ini berkisar antara **`{min_leaf:+.4f}`** hingga **`{max_leaf:+.4f}` {unit}** "
            f"(kedalaman asli {actual_depth}, {n_leaves} daun, total gain `{total_gain:.2f}`)."
        )
        detail_bullets = [
            f"**Akar Percabangan (Root Split):** Pohon boosting ke-{tree_idx + 1} memilih {_describe_feature(root_feat)} pada ambang **`< {root_split:.3f}`** karena menghasilkan penurunan fungsi kerugian terbesar (`gain = {root_gain:.2f}`, `cover = {root_cover:.0f}`).",
            f"**Cabang Kiri (`Ya: {root_feat} < {root_split:.3f}`):** Jalur ini {left_desc}.",
            f"**Cabang Kanan (`Tidak: {root_feat} >= {root_split:.3f}`):** Jalur ini {right_desc}.",
            f"**Makna Daun Koreksi (`Leaf Δŷ`):** Berbeda dari Random Forest yang langsung menampilkan nilai target, setiap daun pada XGBoost adalah **bobot koreksi residu (`Δŷ`)** yang dijumlahkan bertahap dari pohon #1 sampai pohon terakhir. Pada pohon ini, `Δŷ` bernilai antara **`{min_leaf:+.4f}`** (menurunkan prediksi) hingga **`{max_leaf:+.4f}` {unit}** (menaikkan prediksi), dengan `{n_leaves}` daun dan total `gain = {total_gain:.2f}`.",
            "**Cara Membaca Warna Kotak:** Kotak **biru** = simpul keputusan (`fitur < ambang`, nilai `gain` & `cover`); kotak **hijau/teal** = daun akhir (`Leaf Δŷ` & `cover`); panah biru (`Ya <`) diikuti bila nilai fitur lebih kecil dari ambang, panah oranye (`Tidak >=`) sebaliknya.",
        ]
    else:
        root_split = float("nan")
        val_leaf = float(root["Gain"])
        short_summary = (
            f"Pohon Boosting #{tree_idx + 1} berupa 1 simpul daun dengan bobot koreksi konstan "
            f"**`Δŷ = {val_leaf:+.4f}` {unit}** (`cover = {float(root['Cover']):.1f}`)."
        )
        detail_bullets = [short_summary]

    if max_depth is not None and actual_depth > max_depth:
        detail_bullets.append(
            f"**Catatan Tampilan:** Diagram ditampilkan hingga kedalaman `{max_depth}` dari kedalaman asli `{actual_depth}` agar simpul tetap terbaca rapi (pilih *Max Depth* = `Penuh` untuk melihat seluruh cabang)."
        )

    return {
        "algorithm": "XGBoost",
        "target": target_name,
        "tree_num": tree_idx + 1,
        "root_feature": root_feat,
        "root_threshold": root_split,
        "actual_depth": actual_depth,
        "n_leaves": n_leaves,
        "min_leaf": min_leaf,
        "max_leaf": max_leaf,
        "total_gain": total_gain,
        "short_summary": short_summary,
        "detail_bullets": detail_bullets,
    }


def explain_root_split_chart(df_root: pd.DataFrame, dataset_name: str) -> str:
    """Generate a data-driven Indonesian explanation of the Root Split frequency bar chart."""
    if df_root.empty:
        return "Belum ada data frekuensi fitur akar untuk dianalisis."

    lines = [
        f"**Penjelasan Grafik Frekuensi Fitur Akar (`{dataset_name}`):** "
        "Grafik batang di atas menunjukkan fitur fisik yang paling sering dipilih sebagai **simpul akar (percabangan paling atas)** di seluruh pohon ensemble. "
        "Semakin tinggi batang suatu fitur, semakin kuat pengaruh fitur tersebut sebagai faktor pembeda utama pada dataset yang sedang dianalisis:"
    ]
    for model_tgt, grp in df_root.groupby("Model_Target", sort=False):
        total = int(grp["Jumlah_Pohon"].sum())
        top_row = grp.sort_values("Jumlah_Pohon", ascending=False).iloc[0]
        top_feat = str(top_row["Fitur_Akar"])
        top_cnt = int(top_row["Jumlah_Pohon"])
        pct = (top_cnt / total * 100.0) if total > 0 else 0.0
        second_part = ""
        if len(grp) > 1:
            sec_row = grp.sort_values("Jumlah_Pohon", ascending=False).iloc[1]
            sec_pct = (int(sec_row["Jumlah_Pohon"]) / total * 100.0) if total > 0 else 0.0
            second_part = f", diikuti `{sec_row['Fitur_Akar']}` ({int(sec_row['Jumlah_Pohon'])} pohon / {sec_pct:.1f}%)"
        lines.append(
            f"- **{model_tgt}:** Fitur akar paling dominan adalah {_describe_feature(top_feat)} "
            f"pada **{top_cnt} dari {total} pohon ({pct:.1f}%)**{second_part}."
        )
    return "\n".join(lines)
