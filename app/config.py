"""
config.py — centralised paths and constants for the IDS demo app.

The app is launched from the project root:
    streamlit run app/app.py

All paths resolve relative to the project root (parent of this file's parent).
"""

from pathlib import Path

# ── Directory roots ───────────────────────────────────────────────────────────
APP_DIR  = Path(__file__).parent
ROOT     = APP_DIR.parent
ARTEFACT_DIR = ROOT / "phase3-output-files"
MODELS_DIR   = ROOT / "models"

# ── Model artefacts ───────────────────────────────────────────────────────────
MODEL_WEIGHTS    = MODELS_DIR   / "d3qn_model.pth"
MODEL_CONFIG     = ARTEFACT_DIR / "model_config.pkl"

# ── Feature artefacts ─────────────────────────────────────────────────────────
ALL_FEATURE_NAMES  = ARTEFACT_DIR / "all_feature_names.pkl"
BASE_FEATURE_NAMES = ARTEFACT_DIR / "base_feature_names.pkl"
SCALER_PATH        = ARTEFACT_DIR / "scaler.pkl"
SHAP_BACKGROUND    = ARTEFACT_DIR / "shap_background.npy"

# ── Evaluation data ───────────────────────────────────────────────────────────
X_TEST_PATH          = ARTEFACT_DIR / "X_test_sample.npy"
Y_TEST_PATH          = ARTEFACT_DIR / "y_test_sample.npy"
ATTACK_CAT_PATH      = ARTEFACT_DIR / "attack_cat_sample.npy"
DRIFT_RESULTS_PATH   = ARTEFACT_DIR / "drift_results.pkl"

# ── Chart PNGs saved by the notebook ─────────────────────────────────────────
CHART_DRIFT          = ARTEFACT_DIR / "drift_experiment_results.png"
CHART_TRAINING       = ARTEFACT_DIR / "training_curves.png"
CHART_CONFUSION      = ARTEFACT_DIR / "confusion_matrix.png"
CHART_ROC            = ARTEFACT_DIR / "roc_curve.png"
CHART_PER_CATEGORY   = ARTEFACT_DIR / "per_category_detection.png"
CHART_ACTION_DIST    = ARTEFACT_DIR / "action_distribution.png"
CHART_UNCERTAINTY    = ARTEFACT_DIR / "agent_uncertainty.png"

# ── Action constants ──────────────────────────────────────────────────────────
ALLOW    = 0
BLOCK    = 1
ESCALATE = 2

ACTION_NAMES = {ALLOW: "ALLOW", BLOCK: "BLOCK", ESCALATE: "ESCALATE"}

ACTION_COLORS = {
    "ALLOW":    "#22c55e",
    "BLOCK":    "#ef4444",
    "ESCALATE": "#f59e0b",
}

ACTION_BG = {
    "ALLOW":    "rgba(34,197,94,0.12)",
    "BLOCK":    "rgba(239,68,68,0.12)",
    "ESCALATE": "rgba(245,158,11,0.12)",
}

# ── Human-readable feature label map ─────────────────────────────────────────
# Covers base UNSW-NB15 columns and all derived features.
# One-hot encoded columns (proto_*, service_*, state_*) are handled by
# translate_feature() pattern matching and do not need entries here.
FEATURE_LABELS = {
    # Derived rolling features
    "conn_count_60":       "Connection count (last 60 flows)",
    "avg_sbytes_60":       "Mean outbound bytes (last 60 flows)",
    "avg_spkts_60":        "Mean outbound packets (last 60 flows)",
    "avg_duration_60":     "Mean connection duration (last 60 flows)",
    "proto_diversity_60":  "Protocol variety (last 60 flows)",
    "conn_count_300":      "Connection count (last 300 flows)",
    "avg_sbytes_300":      "Mean outbound bytes (last 300 flows)",
    "avg_spkts_300":       "Mean outbound packets (last 300 flows)",
    "avg_duration_300":    "Mean connection duration (last 300 flows)",
    "proto_diversity_300": "Protocol variety (last 300 flows)",
    "rolling_attack_rate": "Recent attack proportion (last 50 flows)",
    # Base UNSW-NB15 features
    "dur":          "Connection duration (s)",
    "sbytes":       "Source bytes sent",
    "dbytes":       "Destination bytes sent",
    "spkts":        "Source packets",
    "dpkts":        "Destination packets",
    "sload":        "Source bits/sec",
    "dload":        "Destination bits/sec",
    "sttl":         "Source TTL",
    "dttl":         "Destination TTL",
    "sloss":        "Source packet loss",
    "dloss":        "Destination packet loss",
    "sinpkt":       "Source inter-packet gap (s)",
    "dinpkt":       "Destination inter-packet gap (s)",
    "sjit":         "Source jitter",
    "djit":         "Destination jitter",
    "smean":        "Mean source packet size",
    "dmean":        "Mean destination packet size",
    "trans_depth":  "Transaction depth",
    "res_bdy_len":  "Response body length",
    "tcprtt":       "TCP round-trip time",
    "synack":       "SYN-ACK time",
    "ackdat":       "ACK-DATA time",
    "ct_src_ltm":   "Prior connections from same source",
    "ct_dst_ltm":   "Prior connections to same destination",
    "ct_dst_src_ltm": "Prior connections to same dst/src pair",
    "ct_src_dport_ltm": "Prior connections same src+dst port",
    "ct_dst_sport_ltm": "Prior connections same dst+src port",
    "is_sm_ips_ports":  "Same src/dst IPs and ports (flag)",
    "is_ftp_login":     "FTP login flag",
    "ct_ftp_cmd":       "FTP commands in session",
    "ct_flw_http_mthd": "HTTP methods in flow",
    "ct_srv_src":       "Connections same service from source",
    "ct_srv_dst":       "Connections same service to destination",
}


def translate_feature(name: str) -> str:
    """Return a human-readable label for any feature name."""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("proto_"):
        return f"Protocol: {name[6:].upper()}"
    if name.startswith("service_"):
        return f"Service: {name[8:]}"
    if name.startswith("state_"):
        return f"Connection state: {name[6:]}"
    return name
