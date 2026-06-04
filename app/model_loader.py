"""
model_loader.py — load all artefacts once per Streamlit session.

Uses @st.cache_resource so the model and data are loaded exactly once
regardless of how many times the page rerenders.
"""

import sys
import pickle
import numpy as np
import torch
import streamlit as st
from pathlib import Path

# Ensure the project root is on the Python path so we can import
# the production module (production/d3qn_per_system.py).
_root = Path(__file__).parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from production.d3qn_per_system import DuelingQNetwork
from config import (
    MODEL_WEIGHTS, MODEL_CONFIG,
    ALL_FEATURE_NAMES, BASE_FEATURE_NAMES,
    SCALER_PATH, SHAP_BACKGROUND,
    X_TEST_PATH, Y_TEST_PATH, ATTACK_CAT_PATH,
    DRIFT_RESULTS_PATH,
)


@st.cache_resource(show_spinner="Loading model and artefacts...")
def load_all() -> dict:
    """
    Load the D3QN model, feature metadata, test data, drift results, and
    the SHAP background dataset. Returns a single dict used by both tabs.
    """
    # ── Model config ──────────────────────────────────────────────────────────
    with open(MODEL_CONFIG, "rb") as f:
        cfg: dict = pickle.load(f)

    state_dim  = cfg["state_dim"]
    action_dim = cfg["action_dim"]
    last_k     = cfg["last_k"]
    base_dim   = cfg["base_feature_dim"]

    # ── Network ───────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DuelingQNetwork(state_dim, num_actions=action_dim)
    net.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device, weights_only=True))
    net.eval()
    net.to(device)

    # ── Feature names ─────────────────────────────────────────────────────────
    with open(ALL_FEATURE_NAMES, "rb") as f:
        all_feat: list = pickle.load(f)

    with open(BASE_FEATURE_NAMES, "rb") as f:
        base_feat: list = pickle.load(f)

    # ── Preprocessing scaler ──────────────────────────────────────────────────
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    # ── Test set sample (already fully preprocessed) ──────────────────────────
    X_test     = np.load(X_TEST_PATH).astype(np.float32)
    y_test     = np.load(Y_TEST_PATH)
    attack_cat = np.load(ATTACK_CAT_PATH, allow_pickle=True)

    # ── Drift experiment results ───────────────────────────────────────────────
    with open(DRIFT_RESULTS_PATH, "rb") as f:
        drift: dict = pickle.load(f)

    # ── SHAP background (200 training samples) ────────────────────────────────
    shap_bg = np.load(SHAP_BACKGROUND).astype(np.float32)

    return {
        "net":        net,
        "device":     device,
        "cfg":        cfg,
        "state_dim":  state_dim,
        "action_dim": action_dim,
        "last_k":     last_k,
        "base_dim":   base_dim,
        "all_feat":   all_feat,
        "base_feat":  base_feat,
        "scaler":     scaler,
        "X_test":     X_test,
        "y_test":     y_test,
        "attack_cat": attack_cat,
        "drift":      drift,
        "shap_bg":    shap_bg[:, :base_dim],  # base features only for SHAP
    }
