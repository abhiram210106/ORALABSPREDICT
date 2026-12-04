"""
performance.py
--------------
Model Performance and Benchmarking page for OralAbsPredict.
Reads all displayed figures dynamically from models/metadata/*.json and renders
paper-styled metrics strips, aligned tables, grouped benchmark bars, and
square single-hue confusion matrices.
"""

from typing import Any, Dict, List, Optional
import json
import os
import numpy as np
import plotly.graph_objects as go
import streamlit as st

try:
    from app.components.theme import (
        PALETTE,
        render_html_block,
        render_scientific_table,
        style_plotly_figure,
    )
except (ModuleNotFoundError, ImportError):
    from components.theme import (
        PALETTE,
        render_html_block,
        render_scientific_table,
        style_plotly_figure,
    )


@st.cache_data(show_spinner=False)
def load_metadata(filepath: str) -> Optional[Dict[str, Any]]:
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _select_endpoint() -> str:
    options = ["Human Intestinal Absorption (HIA)", "Human Oral Bioavailability (HOB)"]
    if hasattr(st, "segmented_control"):
        choice = st.segmented_control(
            "Target endpoint",
            options=options,
            default=options[0],
            key="perf_endpoint_ctrl",
        )
        return choice or options[0]
    return st.radio(
        "Target endpoint",
        options=options,
        horizontal=True,
        key="perf_endpoint_radio",
    )


def render_performance_page() -> None:
    """Renders the Model Performance page with all metrics read from metadata JSONs."""
    st.markdown("## Model Performance & Benchmarking")
    st.markdown(
        "Six candidate classification algorithms were evaluated under stratified splits using "
        "class balancing, with final model selection governed by Balanced Accuracy and F1-Score."
    )

    endpoint_tab = _select_endpoint()
    is_hia = "Intestinal" in endpoint_tab
    tag = "HIA" if is_hia else "HOB"
    meta = load_metadata(
        "models/metadata/hia_metadata.json" if is_hia else "models/metadata/hob_metadata.json"
    )

    if meta is None:
        st.warning(f"Metadata for {endpoint_tab} not found. Run the training pipeline first.")
        return

    test_metrics = meta.get("test_metrics", {})
    test_samples = int(meta.get("test_samples", 0))
    val_samples = int(meta.get("val_samples", 0))
    selected_model = str(meta.get("model_name", "CatBoost"))
    raw_dist = meta.get("class_distribution_raw", {})
    pos_count = int(raw_dist.get("1", 0))
    neg_count = int(raw_dist.get("0", 0))
    total_raw = pos_count + neg_count
    high_pct = (pos_count / total_raw * 100.0) if total_raw else 0.0

    # Section 1: Final test set (N=...)
    st.markdown(f"### Final test set (N={test_samples})")
    st.caption(
        f"Selected model: {selected_model} · Retrained on train + validation data and evaluated once on the untouched test set."
    )

    kpi_items = [
        ("Test Acc.", f"{test_metrics.get('accuracy', 0.0) * 100:.2f}%"),
        ("Bal. Acc.", f"{test_metrics.get('balanced_accuracy', 0.0) * 100:.2f}%"),
        ("F1-Score", f"{test_metrics.get('f1', 0.0):.4f}"),
        ("ROC-AUC", f"{test_metrics.get('roc_auc', 0.0):.4f}"),
        ("PR-AUC", f"{test_metrics.get('pr_auc', 0.0):.4f}"),
        ("Precision", f"{test_metrics.get('precision', 0.0):.4f}"),
        ("Recall", f"{test_metrics.get('recall', 0.0):.4f}"),
        ("Features", f"{meta.get('feature_count', 0)}"),
    ]
    strip_cells = "".join(
        f'<div class="oap-stat-cell"><div class="oap-label">{lbl}</div><div class="oap-stat-val">{val}</div></div>'
        for lbl, val in kpi_items
    )
    render_html_block(f'<div class="oap-stat-strip oap-stat-strip--eight">{strip_cells}</div>')

    if tag == "HOB":
        cm_hob = test_metrics.get("confusion_matrix") or [[0, 0], [0, 0]]
        test_high = int(cm_hob[1][0] + cm_hob[1][1]) if len(cm_hob) == 2 else 0
        test_base_pct = (test_high / test_samples * 100.0) if test_samples else high_pct
        render_html_block(
            '<div class="oap-note">'
            '<span class="oap-note-title">HOB Class Balance Note:</span>'
            f'{pos_count} of {total_raw} compounds ({high_pct:.1f}%, about {round(high_pct)}% High) belong to the '
            f'High class across the full dataset ({test_high} of {test_samples}, or {test_base_pct:.2f}%, on the test split). '
            'Because raw accuracy alone is dominated by the majority class, compare raw accuracy against Balanced Accuracy and F1-Score.'
            '</div>'
        )

    st.markdown("---")

    # Section 2: Validation benchmark (N=..., used for model selection)
    val_records: List[Dict[str, Any]] = meta.get("validation_comparison", [])
    st.markdown(f"### Validation benchmark (N={val_samples}, used for model selection)")
    st.caption(
        f"Comparison of {len(val_records)} candidate architectures on the validation split (N={val_samples}) prior to final retraining."
    )

    if val_records:
        table_rows = []
        for rec in val_records:
            raw_name = str(rec.get("Model", ""))
            display_name = f"{raw_name} (selected)" if raw_name == selected_model else raw_name
            table_rows.append({
                "model_raw": raw_name,
                "model": display_name,
                "bal_acc": rec.get("Balanced Accuracy", 0.0),
                "f1": rec.get("F1-Score", 0.0),
                "roc_auc": rec.get("ROC-AUC", 0.0),
                "pr_auc": rec.get("PR-AUC", 0.0),
                "recall": rec.get("Recall (Sensitivity)", 0.0),
                "precision": rec.get("Precision", 0.0),
                "accuracy": rec.get("Accuracy", 0.0),
            })

        columns = [
            {"key": "model", "label": "Architecture", "width": "24%", "align": "left", "fmt": "text"},
            {"key": "bal_acc", "label": "Bal. Acc.", "width": "11%", "align": "right", "fmt": "score4"},
            {"key": "f1", "label": "F1", "width": "10%", "align": "right", "fmt": "score4"},
            {"key": "roc_auc", "label": "ROC-AUC", "width": "11%", "align": "right", "fmt": "score4"},
            {"key": "pr_auc", "label": "PR-AUC", "width": "11%", "align": "right", "fmt": "score4"},
            {"key": "recall", "label": "Recall", "width": "11%", "align": "right", "fmt": "score4"},
            {"key": "precision", "label": "Prec.", "width": "11%", "align": "right", "fmt": "score4"},
            {"key": "accuracy", "label": "Acc.", "width": "11%", "align": "right", "fmt": "score4"},
        ]
        render_scientific_table(
            table_rows,
            columns,
            selected_row_key="model_raw",
            selected_row_value=selected_model,
            highlight_best_cols=["bal_acc", "f1", "roc_auc", "pr_auc", "recall", "precision", "accuracy"],
        )

        # Grouped bar chart starting at 0
        x_labels = [
            f"{r['model_raw']} (selected)" if r["model_raw"] == selected_model else r["model_raw"]
            for r in table_rows
        ]
        bal_vals = [float(r["bal_acc"]) for r in table_rows]
        f1_vals = [float(r["f1"]) for r in table_rows]

        bal_colors = [
            PALETTE["accent"] if r["model_raw"] == selected_model else "#8AB3B3"
            for r in table_rows
        ]
        f1_colors = [
            "#5E6670" if r["model_raw"] == selected_model else PALETTE["muted_bar"]
            for r in table_rows
        ]

        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(
            name="Balanced Accuracy",
            x=x_labels,
            y=bal_vals,
            marker=dict(color=bal_colors, line=dict(width=0)),
            text=[f"{v:.4f}" for v in bal_vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(family="IBM Plex Sans, sans-serif", size=11, color=PALETTE["ink"]),
            hovertemplate="<b>%{x}</b><br>Bal. Acc.: %{y:.4f}<extra></extra>",
        ))
        fig_comp.add_trace(go.Bar(
            name="F1-Score",
            x=x_labels,
            y=f1_vals,
            marker=dict(color=f1_colors, line=dict(width=0)),
            text=[f"{v:.4f}" for v in f1_vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(family="IBM Plex Sans, sans-serif", size=11, color=PALETTE["muted"]),
            hovertemplate="<b>%{x}</b><br>F1-Score: %{y:.4f}<extra></extra>",
        ))

        style_plotly_figure(fig_comp, height=390, margin=dict(l=24, r=20, t=58, b=52))
        fig_comp.update_layout(
            barmode="group",
            title=dict(
                text=f"Validation benchmark (N={val_samples}, used for model selection)",
                font=dict(family="Source Serif 4, Georgia, serif", size=17, color=PALETTE["ink"]),
                x=0.0,
            ),
            xaxis=dict(
                showgrid=False,
                tickfont=dict(size=11.5, color=PALETTE["ink"]),
            ),
            yaxis=dict(
                title=dict(text="Score", font=dict(size=12, color=PALETTE["muted"])),
                range=[0, 1.14],
                gridcolor="#E6E2D8",
                zeroline=True,
                zerolinecolor=PALETTE["border"],
                tickfont=dict(family="IBM Plex Sans, sans-serif", size=11, color=PALETTE["muted"]),
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1.0,
                font=dict(size=12, color=PALETTE["ink"]),
            ),
        )
        st.plotly_chart(fig_comp, use_container_width=True, config={"displayModeBar": False})

    st.markdown("---")

    # Section 3: Equal-height 2-column Confusion Matrix & Selection Rationale
    col_cm, col_rat = st.columns([1, 1], gap="large")

    with col_cm:
        st.markdown("#### Test Set Confusion Matrix")
        st.caption(f"Evaluated on held-out Test Set (N={test_samples} compounds).")
        cm = test_metrics.get("confusion_matrix")
        if cm and len(cm) == 2:
            z = np.asarray(cm, dtype=float)
            row_sums = z.sum(axis=1, keepdims=True)
            row_pcts = np.divide(z, row_sums, out=np.zeros_like(z), where=row_sums > 0) * 100.0

            x_labels = ["Predicted Low", "Predicted High"]
            y_labels = ["Actual Low", "Actual High"]
            z_max = float(z.max()) if float(z.max()) > 0 else 1.0

            fig_cm = go.Figure(data=go.Heatmap(
                z=z,
                x=x_labels,
                y=y_labels,
                colorscale=[[0.0, "#EFECE4"], [0.5, "#6E9C9C"], [1.0, PALETTE["accent"]]],
                zmin=0,
                zmax=z_max,
                showscale=False,
                xgap=3,
                ygap=3,
                hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
            ))

            annotations = []
            for r_idx, y_lbl in enumerate(y_labels):
                for c_idx, x_lbl in enumerate(x_labels):
                    cnt = int(z[r_idx, c_idx])
                    pct = float(row_pcts[r_idx, c_idx])
                    text_color = "#FFFFFF" if (z[r_idx, c_idx] / z_max) >= 0.52 else PALETTE["ink"]
                    annotations.append(dict(
                        x=x_lbl,
                        y=y_lbl,
                        text=f"<b>{cnt}</b><br><span style='font-size:12px'>{pct:.1f}%</span>",
                        showarrow=False,
                        font=dict(family="IBM Plex Sans, sans-serif", size=16, color=text_color),
                    ))

            style_plotly_figure(fig_cm, height=360, margin=dict(l=90, r=24, t=24, b=64))
            fig_cm.update_layout(
                annotations=annotations,
                xaxis=dict(
                    title=dict(text="Predicted Class", font=dict(size=12, color=PALETTE["muted"])),
                    side="bottom",
                    scaleanchor="y",
                    scaleratio=1,
                    constrain="domain",
                    showgrid=False,
                    tickfont=dict(size=12, color=PALETTE["ink"]),
                ),
                yaxis=dict(
                    title=dict(text="Actual Class", font=dict(size=12, color=PALETTE["muted"])),
                    autorange="reversed",
                    constrain="domain",
                    showgrid=False,
                    tickfont=dict(size=12, color=PALETTE["ink"]),
                ),
            )
            st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

    with col_rat:
        st.markdown("#### Selection Rationale")
        st.caption(f"Model selection notes for {endpoint_tab}.")
        cm_arr = test_metrics.get("confusion_matrix") or [[0, 0], [0, 0]]
        tn, fp = int(cm_arr[0][0]), int(cm_arr[0][1])
        fn, tp = int(cm_arr[1][0]), int(cm_arr[1][1])
        bal_pct = test_metrics.get("balanced_accuracy", 0.0) * 100.0
        acc_pct = test_metrics.get("accuracy", 0.0) * 100.0

        endpoint_note = (
            "In HIA, passive and epithelial transport signals generalize strongly on unseen compounds, "
            f"yielding {bal_pct:.2f}% Balanced Accuracy and {test_metrics.get('roc_auc', 0.0):.4f} ROC-AUC."
            if tag == "HIA"
            else (
                "In HOB, first-pass hepatic clearance and metabolism limit predictability from 2D structure alone: "
                f"despite leading the validation benchmark, test Balanced Accuracy is {bal_pct:.2f}% ({tn} of {tn + fp} "
                f"Low compounds correctly rejected) and raw accuracy ({acc_pct:.2f}%) trails the test majority-class baseline."
            )
        )

        rationale_html = (
            '<div class="oap-panel-box">'
            '<div>'
            f'<div style="margin-bottom: 12px;"><strong>Class Distribution:</strong> <span class="oap-num">{pos_count}</span> High '
            f'vs <span class="oap-num">{neg_count}</span> Low across <span class="oap-num">{total_raw}</span> curated compounds.</div>'
            '<div style="margin-bottom: 12px;"><strong>Imbalance-Aware Ranking:</strong> All six models were trained with balanced class '
            'weights or balanced subsampling and ranked on validation Balanced Accuracy rather than raw accuracy.</div>'
            f'<div style="margin-bottom: 12px;"><strong>Selected Model ({selected_model}):</strong> Ranked #1 on the {tag} validation '
            f'benchmark, retrained on train + validation (<span class="oap-num">{int(meta.get("train_samples", 0)) + val_samples}</span> '
            f'compounds), and evaluated once on <span class="oap-num">{test_samples}</span> test compounds '
            f'(TN=<span class="oap-num">{tn}</span>, FP=<span class="oap-num">{fp}</span>, FN=<span class="oap-num">{fn}</span>, TP=<span class="oap-num">{tp}</span>).</div>'
            f'<div style="color: {PALETTE["muted"]}; font-size: 0.9rem;">{endpoint_note}</div>'
            '</div>'
            '</div>'
        )
        render_html_block(rationale_html)
