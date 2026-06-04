from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


ALLOW = 0
BLOCK = 1
ESCALATE = 2
ACTION_NAMES = {ALLOW: "ALLOW", BLOCK: "BLOCK", ESCALATE: "ESCALATE"}


def build_time_features(
	df: pd.DataFrame,
	rolling_base_features: Iterable[str] = ("sbytes", "dbytes", "spkts", "dpkts", "dur"),
	windows: Iterable[int] = (60, 300, 1000),
) -> pd.DataFrame:
	"""Build no-leakage ratio and rolling features for IDS time-series streams.

	Uses shift(1) before rolling aggregations to ensure the current row is never used
	in its own feature values.
	"""
	out = df.copy()

	out["byte_ratio"] = out["sbytes"] / (out["dbytes"] + 1e-5)
	out["packet_ratio"] = out["spkts"] / (out["dpkts"] + 1e-5)

	all_roll_features = list(rolling_base_features) + ["byte_ratio", "packet_ratio"]

	for feature in all_roll_features:
		shifted = out[feature].shift(1)
		for w in windows:
			out[f"{feature}_roll_{w}"] = shifted.rolling(w, min_periods=1).mean()

	return out.fillna(0.0)


class DuelingQNetwork(nn.Module):
	"""Dueling network as required by the D3QN specification."""

	def __init__(self, input_dim: int, num_actions: int = 3):
		super().__init__()
		self.shared = nn.Sequential(
			nn.Linear(input_dim, 256),
			nn.LayerNorm(256),
			nn.ReLU(),
			nn.Dropout(0.2),
			nn.Linear(256, 128),
			nn.LayerNorm(128),
			nn.ReLU(),
		)

		self.value_stream = nn.Sequential(
			nn.Linear(128, 64),
			nn.ReLU(),
			nn.Linear(64, 1),
		)

		self.advantage_stream = nn.Sequential(
			nn.Linear(128, 64),
			nn.ReLU(),
			nn.Linear(64, num_actions),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		h = self.shared(x)
		v = self.value_stream(h)
		a = self.advantage_stream(h)
		return v + (a - a.mean(dim=1, keepdim=True))


class PrioritizedReplayBuffer:
	"""Simplified PER using weighted sampling (no SumTree)."""

	def __init__(
		self,
		capacity: int,
		alpha: float = 0.6,
		beta_start: float = 0.4,
		beta_frames: int = 200_000,
		eps: float = 1e-6,
	):
		self.capacity = int(capacity)
		self.alpha = alpha
		self.beta_start = beta_start
		self.beta_frames = beta_frames
		self.eps = eps

		self.buffer: List[Tuple[np.ndarray, int, float, np.ndarray, bool]] = []
		self.priorities = np.zeros((self.capacity,), dtype=np.float32)
		self.pos = 0
		self.frame = 1

	def __len__(self) -> int:
		return len(self.buffer)

	def _beta(self) -> float:
		return min(1.0, self.beta_start + (1.0 - self.beta_start) * self.frame / self.beta_frames)

	def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
		max_prio = self.priorities.max() if self.buffer else 1.0
		transition = (state, action, reward, next_state, done)
		if len(self.buffer) < self.capacity:
			self.buffer.append(transition)
		else:
			self.buffer[self.pos] = transition

		self.priorities[self.pos] = max_prio
		self.pos = (self.pos + 1) % self.capacity

	def sample(self, batch_size: int) -> Tuple[Tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
		n = len(self.buffer)
		if n == 0:
			raise ValueError("Cannot sample from an empty replay buffer")

		prios = self.priorities[:n]
		probs = np.power(prios + self.eps, self.alpha)
		probs /= probs.sum()

		idx = np.random.choice(n, size=batch_size, replace=n < batch_size, p=probs)
		samples = [self.buffer[i] for i in idx]

		beta = self._beta()
		self.frame += 1
		weights = np.power(n * probs[idx], -beta)
		weights /= weights.max()

		states, actions, rewards, next_states, dones = map(np.array, zip(*samples))
		return (states, actions, rewards, next_states, dones), idx, weights.astype(np.float32)

	def update_priorities(self, idx: np.ndarray, td_abs_errors: np.ndarray) -> None:
		for i, td in zip(idx, td_abs_errors):
			self.priorities[i] = float(abs(td) + self.eps)


class DelayedRewardBuffer:
	"""K-step delayed feedback buffer for analyst-in-the-loop updates."""

	def __init__(self, k: int = 5):
		self.k = k
		self.buffer: Deque[Tuple[np.ndarray, int, int, float, np.ndarray, bool]] = deque(maxlen=k)

	def append(
		self,
		state: np.ndarray,
		action: int,
		label: int,
		severity: float,
		next_state: np.ndarray,
		done: bool,
	) -> Optional[Tuple[np.ndarray, int, int, float, np.ndarray, bool]]:
		self.buffer.append((state, action, label, severity, next_state, done))
		if len(self.buffer) >= self.k:
			return self.buffer.popleft()
		return None


@dataclass
class AgentConfig:
	gamma: float = 0.99
	lr: float = 1e-3
	batch_size: int = 128
	target_update: int = 200
	max_blocks: int = 500
	block_penalty: float = 2.0
	uncertainty_threshold: float = 0.15


class D3QNAgent:
	def __init__(self, state_dim: int, num_actions: int = 3, config: Optional[AgentConfig] = None):
		self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
		self.num_actions = num_actions
		self.cfg = config or AgentConfig()

		self.q_main = DuelingQNetwork(state_dim, num_actions).to(self.device)
		self.q_target = DuelingQNetwork(state_dim, num_actions).to(self.device)
		self.q_target.load_state_dict(self.q_main.state_dict())
		self.optimizer = optim.Adam(self.q_main.parameters(), lr=self.cfg.lr)

		self.replay = PrioritizedReplayBuffer(capacity=100_000)
		self.steps = 0
		self.block_count = 0

	def select_action(self, state: np.ndarray, epsilon: float = 0.05) -> Tuple[int, float, float, np.ndarray]:
		if np.random.rand() < epsilon:
			action = np.random.randint(0, self.num_actions)
			q_vals = np.zeros((self.num_actions,), dtype=np.float32)
			return action, 0.0, 0.0, q_vals

		with torch.no_grad():
			s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
			q_vals = self.q_main(s).squeeze(0).cpu().numpy()

		best_two = np.sort(q_vals)[-2:]
		uncertainty = float(best_two[-1] - best_two[-2])
		confidence = float(np.max(q_vals))
		action = int(np.argmax(q_vals))

		if uncertainty < self.cfg.uncertainty_threshold:
			action = ESCALATE

		return action, confidence, uncertainty, q_vals

	def compute_reward(self, action: int, label: int, severity: float) -> float:
		if action == BLOCK and label == 1:
			reward = 10.0 * severity
		elif action == ALLOW and label == 1:
			reward = -20.0 * severity
		elif action == BLOCK and label == 0:
			reward = -5.0
		elif action == ESCALATE:
			reward = -1.0
		else:
			reward = 2.0

		if action == BLOCK:
			self.block_count += 1
			if self.block_count > self.cfg.max_blocks:
				reward -= self.cfg.block_penalty

		return reward

	def add_transition(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
		self.replay.add(state, action, reward, next_state, done)

	def learn_step(self) -> Optional[float]:
		if len(self.replay) < self.cfg.batch_size:
			return None

		(states, actions, rewards, next_states, dones), idx, is_w = self.replay.sample(self.cfg.batch_size)

		states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
		actions_t = torch.tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
		rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
		next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
		dones_t = torch.tensor(dones.astype(np.float32), dtype=torch.float32, device=self.device)
		is_w_t = torch.tensor(is_w, dtype=torch.float32, device=self.device)

		q_pred = self.q_main(states_t).gather(1, actions_t).squeeze(1)

		# Double DQN target: argmax from main, value from target.
		with torch.no_grad():
			next_action = torch.argmax(self.q_main(next_states_t), dim=1, keepdim=True)
			next_q = self.q_target(next_states_t).gather(1, next_action).squeeze(1)
			q_target = rewards_t + self.cfg.gamma * (1.0 - dones_t) * next_q

		td_error = q_pred - q_target
		loss = (is_w_t * torch.square(td_error)).mean()

		self.optimizer.zero_grad()
		loss.backward()
		torch.nn.utils.clip_grad_norm_(self.q_main.parameters(), max_norm=5.0)
		self.optimizer.step()

		self.replay.update_priorities(idx, td_error.detach().abs().cpu().numpy())

		self.steps += 1
		if self.steps % self.cfg.target_update == 0:
			self.q_target.load_state_dict(self.q_main.state_dict())

		return float(loss.item())


class StatefulSessionManager:
	"""Tracks rolling context for API inference sessions."""

	def __init__(self, action_window: int = 5, reward_window: int = 5):
		self.action_window = action_window
		self.reward_window = reward_window
		self.sessions: Dict[str, Dict[str, Deque[float]]] = {}

	def _init_session(self) -> Dict[str, Deque[float]]:
		return {
			"last_actions": deque([0] * self.action_window, maxlen=self.action_window),
			"last_rewards": deque([0.0] * self.reward_window, maxlen=self.reward_window),
		}

	def get(self, session_id: str) -> Dict[str, Deque[float]]:
		if session_id not in self.sessions:
			self.sessions[session_id] = self._init_session()
		return self.sessions[session_id]

	def reset(self, session_id: str) -> None:
		self.sessions[session_id] = self._init_session()
