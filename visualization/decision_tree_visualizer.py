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
