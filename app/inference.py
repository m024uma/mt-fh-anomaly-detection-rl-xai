"""
inference.py — run D3QN inference on a batch of pre-processed feature rows.

The D3QN state vector = base+rolling features (shape: base_dim) padded with
a 2*LAST_K memory vector encoding the last K actions and last K rewards.
For a fresh batch (no prior context) the memory is initialised to zeros and
updated after each prediction, simulating sequential stream processing.
"""

import time
import numpy as np
import torch
from config import ACTION_NAMES, ALLOW, BLOCK, ESCALATE


def predict_batch(
    X: np.ndarray,
    net,
    device: torch.device,
    last_k: int,
) -> list[dict]:
    """
    Run inference on N rows of pre-processed features (no memory padding yet).

    Args:
        X       : shape (N, base_dim) — fully preprocessed feature matrix.
        net     : DuelingQNetwork in eval mode.
        device  : torch device.
        last_k  : memory window size (LAST_K from training config).

    Returns:
        List of dicts, one per row, containing action, Q-values, confidence,
        latency, and the full state vector needed for SHAP attribution.
    """
    results = []

    # Initialise rolling memory state (zero = no prior history)
    last_actions = [0.0] * last_k
    last_rewards = [0.0] * last_k

    net.eval()
    with torch.no_grad():
        for i, row in enumerate(X):
            t_start = time.perf_counter()

            # Build full state: features || last_k actions || last_k rewards
            memory  = np.array(last_actions + last_rewards, dtype=np.float32)
            state   = np.concatenate([row.astype(np.float32), memory])
            tensor  = torch.from_numpy(state).unsqueeze(0).to(device)
            q_vals  = net(tensor).squeeze(0).cpu().numpy()

            latency_ms = (time.perf_counter() - t_start) * 1000

            action     = int(np.argmax(q_vals))
            sorted_q   = np.sort(q_vals)
            conf_gap   = float(sorted_q[-1] - sorted_q[-2])
            attack_score = float(q_vals[BLOCK] - q_vals[ALLOW])

            results.append({
                "row_index":     i,
                "action":        ACTION_NAMES[action],
                "action_id":     action,
                "q_allow":       float(q_vals[ALLOW]),
                "q_block":       float(q_vals[BLOCK]),
                "q_escalate":    float(q_vals[ESCALATE]),
                "confidence_gap": conf_gap,
                "attack_score":  attack_score,
                "latency_ms":    round(latency_ms, 3),
                # Kept for SHAP — only the base feature part (no memory)
                "base_features": row.astype(np.float32),
            })

            # Update sequential memory state using a simple reward proxy:
            # +1 when the agent blocks (treated as positive signal), 0 otherwise.
            proxy_reward = 1.0 if action == BLOCK else 0.0
            last_actions = last_actions[1:] + [float(action)]
            last_rewards = last_rewards[1:] + [proxy_reward]

    return results
