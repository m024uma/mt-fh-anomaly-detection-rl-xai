"""
shap_explainer.py — KernelSHAP explainer for the D3QN model.

The SHAP wrapper exposes Q(BLOCK) - Q(ALLOW) as the scalar attack score,
matching the same wrapper used in the notebook (Step 4.2). Memory slots
are zero-padded so that only the base feature dimensions are explained.

The explainer is initialised once per session (@st.cache_resource).
Individual flow explanations are computed on demand and cached in
st.session_state to avoid recomputation when the user revisits a row.
"""

import numpy as np
import torch
import shap
import streamlit as st
import plotly.graph_objects as go
from config import translate_feature, ACTION_COLORS


# ── Explainer initialisation (cached per session) ─────────────────────────────

@st.cache_resource(show_spinner="Initialising SHAP explainer...")
def get_explainer(_net, _device, shap_bg: np.ndarray, base_dim: int):
    """
    Build a KernelSHAP explainer around the D3QN attack score function.
    shap_bg must be shape (N, base_dim) — training background samples.
    """
    def _attack_score_fn(X_base: np.ndarray) -> np.ndarray:
        pad    = np.zeros((len(X_base), _net.shared[0].in_features - base_dim),
                          dtype=np.float32)
        X_full = np.concatenate([X_base.astype(np.float32), pad], axis=1)
        t      = torch.from_numpy(X_full).to(_device)
        with torch.no_grad():
            q = _net(t).cpu().numpy()
        return q[:, 1] - q[:, 0]   # Q(BLOCK) - Q(ALLOW)

    explainer = shap.KernelExplainer(_attack_score_fn, shap_bg)
    return explainer


# ── Per-flow explanation ───────────────────────────────────────────────────────

def explain_flow(
    explainer,
    base_features: np.ndarray,
    all_feat: list,
    base_dim: int,
    cache_key: str,
    n_top: int = 10,
    nsamples: int = 100,
) -> list[tuple[str, float, float]]:
    """
    Compute SHAP values for a single flow.

    Returns top-n list of (feature_label, shap_value, raw_feature_value)
    sorted by |shap_value| descending.

    Results are cached in st.session_state[cache_key] so the user can
    switch between rows without recomputing.
    """
    if cache_key in st.session_state:
        return st.session_state[cache_key]

    feat_slice = base_features[:base_dim]
    shap_vals  = explainer.shap_values(
        feat_slice.reshape(1, -1),
        nsamples=nsamples,
        silent=True,
    )[0]

    feat_names = all_feat[:base_dim]
    pairs = sorted(
        zip(feat_names, shap_vals, feat_slice),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:n_top]

    result = [(translate_feature(n), float(v), float(rv)) for n, v, rv in pairs]
    st.session_state[cache_key] = result
    return result


# ── Plotly waterfall chart ─────────────────────────────────────────────────────

def shap_waterfall_chart(
    attributions: list[tuple[str, float, float]],
    action: str,
    attack_score: float,
) -> go.Figure:
    """
    Render a horizontal SHAP bar chart using Plotly.

    Bars pointing right (positive) push the decision toward BLOCK.
    Bars pointing left (negative) push toward ALLOW.
    """
    labels  = [a[0] for a in attributions][::-1]
    values  = [a[1] for a in attributions][::-1]
    raw_vals = [a[2] for a in attributions][::-1]

    colors = [
        "rgba(239,68,68,0.85)"  if v > 0 else "rgba(34,197,94,0.85)"
        for v in values
    ]
    hover = [
        f"<b>{l}</b><br>SHAP: {v:+.4f}<br>Raw value: {r:.4f}"
        for l, v, r in zip(labels, values, raw_vals)
    ]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        hovertemplate=hover,
        text=[f"{v:+.3f}" for v in values],
        textposition="outside",
        textfont=dict(size=11, color="#e2e8f0"),
    ))

    action_color = ACTION_COLORS.get(action, "#94a3b8")

    fig.update_layout(
        title=dict(
            text=f"Decision: <span style='color:{action_color}'><b>{action}</b></span>"
                 f"  |  Attack score: {attack_score:+.3f}",
            font=dict(size=14, color="#e2e8f0"),
            x=0,
        ),
        xaxis=dict(
            title="SHAP value  (→ toward BLOCK  |  ← toward ALLOW)",
            title_font=dict(size=11, color="#94a3b8"),
            tickfont=dict(size=10, color="#94a3b8"),
            zeroline=True,
            zerolinecolor="#334155",
            zerolinewidth=1.5,
            gridcolor="#1e293b",
        ),
        yaxis=dict(
            tickfont=dict(size=11, color="#cbd5e1"),
            automargin=True,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0f172a",
        height=420,
        margin=dict(l=20, r=60, t=50, b=30),
        font=dict(family="monospace"),
    )

    # Zero reference line annotation
    fig.add_vline(x=0, line_width=1, line_color="#334155")

    return fig
