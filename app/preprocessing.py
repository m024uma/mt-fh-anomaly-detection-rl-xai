"""
preprocessing.py — apply the training pipeline to an uploaded CSV.

Replicates the notebook's preprocessing steps in sequence:
  1. Drop housekeeping columns (id, label, attack_cat) if present.
  2. One-hot encode proto, service, state via pd.get_dummies.
  3. Align columns to the saved base_feature_names schema (add missing as 0).
  4. Apply the saved StandardScaler.
  5. Compute rolling-60 and rolling-300 window aggregations.
  6. Compute the rolling attack rate feature (if label is absent, defaults to 0).
  7. Scale rolling features inline (StandardScaler fit on the uploaded batch).
  8. Concatenate into the final feature matrix.

Note on rolling scaling: the rolling scalers from training are not persisted
on disk. Rolling features are therefore normalised against the uploaded batch
itself rather than the original training distribution. For demonstration
purposes this is acceptable; a production deployment would require the training
scalers to be saved and loaded alongside the base scaler.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Optional


def preprocess_uploaded_csv(
    df: pd.DataFrame,
    base_feat: list,
    scaler,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Transform a raw UNSW-NB15-formatted DataFrame into the feature matrix
    expected by the D3QN model.

    Returns:
        X_final       : np.ndarray of shape (N, feature_dim), float32.
        y             : np.ndarray of shape (N,) with binary labels, or None.
        attack_cats   : np.ndarray of shape (N,) with attack category strings, or None.
    """
    df = df.copy()

    # ── Extract labels if present ──────────────────────────────────────────────
    y           = df["label"].values        if "label"      in df.columns else None
    attack_cats = df["attack_cat"].values   if "attack_cat" in df.columns else None

    # Keep a copy of proto (category codes) for rolling computation before encoding
    proto_raw = df["proto"].copy() if "proto" in df.columns else pd.Series(["tcp"] * len(df))

    # ── Drop housekeeping columns ─────────────────────────────────────────────
    drop_cols = [c for c in ["id", "label", "attack_cat"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Keep numeric raw columns we need for rolling features before they are
    # one-hot encoded and disappear.
    _sbytes = df["sbytes"].astype(float) if "sbytes" in df.columns else pd.Series(np.zeros(len(df)))
    _spkts  = df["spkts"].astype(float)  if "spkts"  in df.columns else pd.Series(np.zeros(len(df)))
    _dur    = df["dur"].astype(float)    if "dur"    in df.columns else pd.Series(np.zeros(len(df)))

    # ── One-hot encode categorical columns ────────────────────────────────────
    cat_cols = [c for c in ["proto", "service", "state"] if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols)

    # ── Align to training schema (add missing columns, drop unknown ones) ──────
    for col in base_feat:
        if col not in df.columns:
            df[col] = 0.0
    df = df[base_feat]                          # enforce exact column order

    # ── Apply training scaler ─────────────────────────────────────────────────
    X_scaled = scaler.transform(df.values.astype(np.float32))

    # ── Rolling window features ───────────────────────────────────────────────
    def _rolling(source_df_col, window, agg="mean"):
        s = source_df_col.shift(1)
        r = s.rolling(window=window, min_periods=1)
        return r.mean() if agg == "mean" else r.count()

    def _proto_diversity(proto_col, window):
        codes = proto_col.astype("category").cat.codes.astype(float).shift(1)
        return codes.rolling(window=window, min_periods=1).apply(
            lambda x: float(len(set(x))), raw=True
        )

    roll_src = pd.DataFrame({
        "sbytes": _sbytes.values,
        "spkts":  _spkts.values,
        "dur":    _dur.values,
    })
    proto_series = proto_raw.reset_index(drop=True)

    def _make_rolling_block(window, suffix):
        return pd.DataFrame({
            f"conn_count{suffix}":      _rolling(roll_src["sbytes"], window, "count").values,
            f"avg_sbytes{suffix}":      _rolling(roll_src["sbytes"], window).values,
            f"avg_spkts{suffix}":       _rolling(roll_src["spkts"],  window).values,
            f"avg_duration{suffix}":    _rolling(roll_src["dur"],    window).values,
            f"proto_diversity{suffix}": _proto_diversity(proto_series, window).values,
        }).fillna(0.0)

    r60  = _make_rolling_block(60,  "_60")
    r300 = _make_rolling_block(300, "_300")

    # Rolling attack rate: if labels available use them; otherwise default to 0.
    if y is not None:
        rolling_ar = (
            pd.Series(y.astype(float)).shift(1)
            .rolling(window=50, min_periods=1).mean().fillna(0).values
        )
    else:
        rolling_ar = np.zeros(len(df), dtype=np.float32)

    # ── Scale rolling features inline (batch normalisation) ───────────────────
    sc60  = StandardScaler()
    sc300 = StandardScaler()
    sc_ar = StandardScaler()

    r60_s  = sc60.fit_transform(r60.values)
    r300_s = sc300.fit_transform(r300.values)
    ar_s   = sc_ar.fit_transform(rolling_ar.reshape(-1, 1))

    # ── Concatenate into final feature matrix ─────────────────────────────────
    X_final = np.hstack([X_scaled, r60_s, r300_s, ar_s]).astype(np.float32)

    return X_final, y, attack_cats


def validate_csv_schema(df: pd.DataFrame, base_feat: list) -> list[str]:
    """
    Check that an uploaded CSV has enough columns to produce a useful result.
    Returns a list of warning strings (empty = no issues).
    """
    warnings = []
    required_numeric = ["sbytes", "spkts", "dur"]
    for col in required_numeric:
        if col not in df.columns:
            warnings.append(
                f"Column '{col}' not found. Rolling features will default to 0."
            )
    if "proto" not in df.columns:
        warnings.append(
            "Column 'proto' not found. Protocol diversity features will default to 0."
        )
    n_overlap = len(set(df.columns) & set(base_feat))
    if n_overlap < len(base_feat) * 0.5:
        warnings.append(
            f"Only {n_overlap}/{len(base_feat)} base feature columns found. "
            "Results may be unreliable."
        )
    return warnings
