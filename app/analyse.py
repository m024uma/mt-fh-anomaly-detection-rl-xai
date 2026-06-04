"""
tabs/analyse.py — Tab 1: Analyse Traffic.

Allows the user to select a contiguous row range from the pre-processed
test set, or upload a raw UNSW-NB15-formatted CSV for live inference.
"""

import sys
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ACTION_COLORS, ACTION_BG
from inference import predict_batch
from preprocessing import preprocess_uploaded_csv, validate_csv_schema
from shap_explainer import get_explainer, explain_flow, shap_waterfall_chart


def _action_badge(action: str) -> str:
    c  = ACTION_COLORS.get(action, "#94a3b8")
    bg = ACTION_BG.get(action, "rgba(148,163,184,0.1)")
    return (f"<span style='color:{c};background:{bg};border:1px solid {c};"
            f"border-radius:4px;padding:2px 8px;font-size:12px;"
            f"font-family:monospace;font-weight:600'>{action}</span>")

_LABEL_MAP = {0: "Normal", 1: "Attack"}


def render_analyse(art: dict) -> None:
    n_available = len(art["X_test"])

    # ── Input section ─────────────────────────────────────────────────────────
    st.markdown("### Input")

    input_mode = st.radio(
        "Data source", ["Test Set", "Upload CSV"],
        horizontal=True, label_visibility="collapsed")

    X_input = y_input = cats_input = None
    source_label = ""

    if input_mode == "Test Set":
        st.markdown(f"""
<div style="background:#0f172a;border:1px solid #1e293b;border-radius:6px;
padding:10px 14px;font-family:monospace;font-size:11px;color:#64748b;margin-bottom:12px">
Selecting from <span style="color:#60a5fa">UNSW-NB15 evaluation partition</span>
— {n_available:,} pre-processed flows from the held-out test split.
Each row is already feature-engineered (base features + rolling-60 + rolling-300 + rolling attack rate).
</div>""", unsafe_allow_html=True)

        col_a, col_b = st.columns([4, 1])
        with col_a:
            row_range = st.slider("Row range", 0, n_available - 1,
                                  (0, min(49, n_available - 1)), step=1)
        with col_b:
            n_sel = row_range[1] - row_range[0] + 1
            st.metric("Selected", n_sel)

        start, end = row_range
        X_input    = art["X_test"][start : end + 1]
        y_input    = art["y_test"][start : end + 1]
        cats_input = art["attack_cat"][start : end + 1]
        source_label = f"Test rows {start}–{end}"

    else:
        uploaded = st.file_uploader(
            "Upload a UNSW-NB15 formatted CSV", type=["csv"],
            help="The file should follow the UNSW-NB15 column schema. "
                 "label and attack_cat columns are optional.")

        if uploaded is not None:
            raw_df = pd.read_csv(uploaded)
            st.caption(f"Loaded {len(raw_df):,} rows, {raw_df.shape[1]} columns.")
            warnings = validate_csv_schema(raw_df, art["base_feat"])
            for w in warnings:
                st.warning(w)

            # Row range slider over the uploaded file
            if len(raw_df) > 1:
                row_range = st.slider("Select row range to analyse",
                                      0, len(raw_df) - 1,
                                      (0, min(99, len(raw_df) - 1)))
                raw_df = raw_df.iloc[row_range[0] : row_range[1] + 1].reset_index(drop=True)

            with st.spinner("Preprocessing..."):
                X_input, y_input, cats_input = preprocess_uploaded_csv(
                    raw_df, art["base_feat"], art["scaler"])
            source_label = f"Uploaded CSV ({len(X_input):,} rows)"
        else:
            st.info("Upload a CSV file or switch to the test set selector.")

    # ── Context callout ───────────────────────────────────────────────────────
    st.markdown("""
<div style="background:rgba(59,130,246,0.05);border:1px solid rgba(59,130,246,0.2);
border-radius:6px;padding:12px 16px;font-family:monospace;font-size:11px;
color:#94a3b8;line-height:1.7;margin:8px 0 14px 0">
<span style="color:#60a5fa;font-weight:600">How the agent decides —</span>
each row is not evaluated in isolation.
The agent's state vector for every flow already encodes statistics from the preceding context window:
connection counts, byte volumes, protocol diversity, and attack rate over the last 60 and 300 flows.
Selecting row 500 means the agent has already "seen" the traffic pattern of rows 200–499
before making its decision.
</div>""", unsafe_allow_html=True)

    st.divider()
    if X_input is None:
        return

    # ── Run inference ─────────────────────────────────────────────────────────
    run_col, _ = st.columns([1, 5])
    with run_col:
        run = st.button("Run Analysis", type="primary", use_container_width=True)

    if not run and "last_results" not in st.session_state:
        st.caption("Select your input above and click Run Analysis.")
        return

    if run:
        with st.spinner(f"Running inference on {len(X_input):,} flow(s)..."):
            preds = predict_batch(X_input, art["net"], art["device"], art["last_k"])
        st.session_state["last_results"]  = preds
        st.session_state["last_y"]        = y_input
        st.session_state["last_cats"]     = cats_input
        st.session_state["last_source"]   = source_label
        for k in list(st.session_state.keys()):
            if k.startswith("shap_"):
                del st.session_state[k]

    preds        = st.session_state.get("last_results", [])
    y_display    = st.session_state.get("last_y")
    cats_display = st.session_state.get("last_cats")

    if not preds:
        return

    total   = len(preds)
    n_block = sum(1 for p in preds if p["action_id"] == 1)
    n_allow = sum(1 for p in preds if p["action_id"] == 0)
    n_esc   = sum(1 for p in preds if p["action_id"] == 2)
    avg_lat = np.mean([p["latency_ms"] for p in preds])

    st.markdown(f"**Results — {st.session_state.get('last_source', '')}**")
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Total flows", f"{total:,}")
    mc2.metric("ALLOW",    f"{n_allow:,}", f"{n_allow/total*100:.1f}%")
    mc3.metric("BLOCK",    f"{n_block:,}", f"{n_block/total*100:.1f}%")
    mc4.metric("ESCALATE", f"{n_esc:,}",  f"{n_esc/total*100:.1f}%")
    mc5.metric("Avg latency", f"{avg_lat:.2f} ms")

    st.divider()

    # ── ESCALATE callout (only if any exist) ──────────────────────────────────
    if n_esc > 0:
        st.markdown(f"""
<div style="background:rgba(245,158,11,0.06);border:1px solid rgba(245,158,11,0.25);
border-radius:6px;padding:10px 16px;font-family:monospace;font-size:11px;
color:#94a3b8;line-height:1.7;margin-bottom:12px">
<span style="color:#f59e0b;font-weight:600">ESCALATE — {n_esc} flow(s) deferred to analyst.</span>
These are flows where the gap between the agent's top two Q-values fell below the uncertainty threshold.
The agent is not confident enough to ALLOW or BLOCK autonomously, so it flags the decision for human review.
This is intentional — in a real deployment, these would route to a security analyst queue.
</div>""", unsafe_allow_html=True)

    # ── Results table with filter ─────────────────────────────────────────────
    st.markdown("**Flow-level decisions**")

    filter_col, _ = st.columns([2, 4])
    with filter_col:
        show_filter = st.selectbox(
            "Filter by decision",
            ["All", "ALLOW only", "BLOCK only", "ESCALATE only"],
            label_visibility="collapsed",
        )

    filter_map = {
        "All": None, "ALLOW only": 0, "BLOCK only": 1, "ESCALATE only": 2
    }
    active_filter = filter_map[show_filter]

    table_rows = []
    for p in preds:
        if active_filter is not None and p["action_id"] != active_filter:
            continue

        true_str = cat_str = outcome = "—"
        if y_display is not None:
            lbl      = int(y_display[p["row_index"]])
            true_str = _LABEL_MAP.get(lbl, "?")
            act      = p["action_id"]
            if   act == 0 and lbl == 0: outcome = "Correct — allowed normal"
            elif act == 1 and lbl == 1: outcome = "Correct — blocked attack"
            elif act == 0 and lbl == 1: outcome = "Missed attack (FN)"
            elif act == 1 and lbl == 0: outcome = "False alarm (FP)"
            else:                        outcome = "Escalated"
        if cats_display is not None:
            cat_str = str(cats_display[p["row_index"]])

        table_rows.append({
            "Row":        p["row_index"],
            "Decision":   p["action"],
            "Conf. gap":  round(p["confidence_gap"], 3),
            "Atk score":  round(p["attack_score"],   3),
            "True label": true_str,
            "Category":   cat_str,
            "Outcome":    outcome,
            "Latency ms": p["latency_ms"],
        })

    if not table_rows:
        st.info(f"No {show_filter.split()[0]} decisions in this selection.")
    else:
        table_df = pd.DataFrame(table_rows)

        def _row_bg(row):
            bg = ACTION_BG.get(row["Decision"], "")
            return [f"background-color:{bg}" if bg else "" for _ in row]

        styled = table_df.style.apply(_row_bg, axis=1)
        st.dataframe(styled, use_container_width=True, height=300, hide_index=True)

    # ── SHAP explanation ──────────────────────────────────────────────────────
    st.divider()
    st.markdown("**Explain a decision**")
    st.caption(
        "Enter any row index from the table above. "
        "The waterfall chart shows which features drove the agent's decision "
        "and by how much — bars to the right push toward BLOCK, bars to the left toward ALLOW."
    )

    visible_rows = [r["Row"] for r in table_rows]
    if not visible_rows:
        return

    default_row = visible_rows[0]

    # Pre-select first ESCALATE row if filter is ESCALATE
    if active_filter == 2 and visible_rows:
        default_row = visible_rows[0]

    sel = st.number_input(
        "Row index to explain",
        min_value=0, max_value=len(preds) - 1,
        value=default_row, step=1)

    if st.button("Explain", type="secondary"):
        selected_pred = preds[sel]

        explainer = get_explainer(
            art["net"], art["device"], art["shap_bg"], art["base_dim"])

        cache_key = f"shap_{sel}_{st.session_state.get('last_source','')}"

        with st.spinner(f"Computing SHAP attribution for row {sel}..."):
            attributions = explain_flow(
                explainer, selected_pred["base_features"],
                art["all_feat"], art["base_dim"],
                cache_key=cache_key, n_top=10, nsamples=150)

        fig = shap_waterfall_chart(
            attributions, selected_pred["action"], selected_pred["attack_score"])
        st.plotly_chart(fig, use_container_width=True)

        # Action badge + Q-values
        st.markdown(
            f"Decision: {_action_badge(selected_pred['action'])} "
            f"&nbsp;&nbsp; Confidence gap: **{selected_pred['confidence_gap']:.4f}**",
            unsafe_allow_html=True)

        qc1, qc2, qc3 = st.columns(3)
        qc1.metric("Q(ALLOW)",    f"{selected_pred['q_allow']:.4f}")
        qc2.metric("Q(BLOCK)",    f"{selected_pred['q_block']:.4f}")
        qc3.metric("Q(ESCALATE)", f"{selected_pred['q_escalate']:.4f}")

        # ESCALATE explanation
        if selected_pred["action"] == "ESCALATE":
            st.markdown(f"""
<div style="background:rgba(245,158,11,0.06);border:1px solid rgba(245,158,11,0.25);
border-radius:6px;padding:10px 14px;font-family:monospace;font-size:11px;color:#94a3b8;margin-top:8px">
<span style="color:#f59e0b;font-weight:600">Why ESCALATE?</span>
The confidence gap between this agent's top two Q-values is
<span style="color:#f59e0b">{selected_pred['confidence_gap']:.4f}</span>,
which is below the uncertainty threshold configured during training.
The agent has seen conflicting signals in this flow's feature context and cannot confidently
classify it as normal or malicious. In a deployed system, this row would be routed to
a security analyst for manual inspection.
</div>""", unsafe_allow_html=True)

        with st.expander("Raw attribution values"):
            attr_df = pd.DataFrame(
                attributions, columns=["Feature", "SHAP Value", "Raw Feature Value"])
            attr_df["SHAP Value"]        = attr_df["SHAP Value"].map("{:+.5f}".format)
            attr_df["Raw Feature Value"] = attr_df["Raw Feature Value"].map("{:.5f}".format)
            st.dataframe(attr_df, use_container_width=True, hide_index=True)
