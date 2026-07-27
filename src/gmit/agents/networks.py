# src/gmit/agents/networks.py
"""
Neural network architectures for the Discrete SAC facilitator agent.

Exports:
  - MultiHeadObsEncoder  — LSTM-based multi-source observation encoder
  - _QNetwork            — Q-value head wrapping a preprocess backbone
  - _build_networks()    — factory that instantiates actor + 2 critics
  - _infer_dims()        — helper that inspects an env for obs/action dims
"""
from __future__ import annotations

from typing import Any, Dict, Tuple, cast

import numpy as np
import torch
import torch.nn as nn

from tianshou.data import Batch
from tianshou.data.types import RecurrentStateBatch
from tianshou.utils.net.common import MLP, ModuleWithVectorOutput
from tianshou.utils.net.discrete import DiscreteActor
from tianshou.utils.space_info import SpaceInfo


# ---------------------------------------------------------------------------
# Layout constants (must match GroupMIEnv._obs())
# ---------------------------------------------------------------------------
_K = 15          # history window length
_N_STAGES = 5    # NUM_GMI_STAGES

_ACTS_DIM = 3 * _K          # 45  (acts for A, B, T)
_ACTS_OUT = 64
_UTT_OUT = 128               # per-utterance MLP output dim
_META_DIM = 1 + _N_STAGES   # 6   (turn_ptr + stage one-hot)
_FUSED_DIM = _ACTS_OUT + 3 * _UTT_OUT + _META_DIM   # 64 + 384 + 6 = 454


# ---------------------------------------------------------------------------
# Q-Network
# ---------------------------------------------------------------------------
class _QNetwork(nn.Module):
    """Preprocess backbone → MLP head producing Q-values for all actions."""

    def __init__(
        self, preprocess_net: nn.Module, preprocess_dim: int, action_shape: int
    ):
        super().__init__()
        self.preprocess = preprocess_net
        self.head = MLP(
            input_dim=preprocess_dim, hidden_sizes=[256], output_dim=action_shape
        )

    def forward(self, obs: torch.Tensor, state: Any = None, info: Dict | None = None):
        x = obs["obs"] if isinstance(obs, dict) else obs  # ty:ignore[invalid-argument-type]
        feat, new_state = self.preprocess(x, state, info)
        return self.head(feat)


# ---------------------------------------------------------------------------
# Multi-Head Observation Encoder
# ---------------------------------------------------------------------------
class MultiHeadObsEncoder(nn.Module):
    """
    Multi-source observation encoder for GroupMIEnv.

    Sources processed separately:
      - Action history  (45-d)  → MLP → 64
      - Speaker embeddings (K×embed_dim each) → shared MLP + avg-pool → 128 each
      - Turn pointer + Stage one-hot (6-d) → passthrough

    Fused (454-d) → 2-layer LSTM (256-d hidden) → output vector.
    The fused dimension is constant (454) regardless of embed_dim.
    """

    def __init__(
        self,
        n_actions: int,
        embed_dim: int = 768,
        hidden_size: int = 256,
        lstm_layers: int = 2,
    ):
        super().__init__()
        self.output_dim = hidden_size
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.embed_dim = embed_dim

        # Slice offsets (must mirror GroupMIEnv._obs())
        self._acts_end = _ACTS_DIM
        self._emb_a_start = self._acts_end
        self._emb_a_end = self._emb_a_start + _K * embed_dim
        self._emb_b_end = self._emb_a_end + _K * embed_dim
        self._emb_t_end = self._emb_b_end + _K * embed_dim
        self._meta_start = self._emb_t_end
        self._meta_end = self._meta_start + _META_DIM

        self.acts_head = nn.Sequential(nn.Linear(_ACTS_DIM, _ACTS_OUT), nn.ReLU())
        self.utt_mlp = nn.Sequential(nn.Linear(embed_dim, _UTT_OUT), nn.ReLU())

        self.lstm = nn.LSTM(
            input_size=_FUSED_DIM,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
        )

    def get_output_dim(self) -> int:
        return self.output_dim

    def _encode_speaker_embs(self, flat_embs: torch.Tensor) -> torch.Tensor:
        """(..., K*embed_dim) → (..., 128) via shared MLP + average-pool."""
        prefix = flat_embs.shape[:-1]
        flat = flat_embs.reshape(*prefix, _K, self.embed_dim)
        encoded = self.utt_mlp(flat)
        return encoded.mean(dim=-2)

    def forward(
        self,
        obs: torch.Tensor | np.ndarray,
        state: RecurrentStateBatch | None = None,
        info: dict | None = None,
    ) -> Tuple[torch.Tensor, RecurrentStateBatch]:
        """
        obs: [B, dim] (eval) or [B, L, dim] (train).
        Returns (output, rnn_state).
        """
        if state is not None and not {"hidden", "cell"}.issubset(state.keys()):
            raise ValueError(
                f"Expected keys 'hidden' and 'cell' but found {state.keys()}"
            )

        device = next(self.parameters()).device
        obs = torch.as_tensor(obs, device=device, dtype=torch.float32)

        if len(obs.shape) == 2:  # eval: [B, dim] → [B, 1, dim]
            obs = obs.unsqueeze(1)

        acts = obs[..., : self._acts_end]
        emb_A = obs[..., self._emb_a_start : self._emb_a_end]
        emb_B = obs[..., self._emb_a_end : self._emb_b_end]
        emb_T = obs[..., self._emb_b_end : self._emb_t_end]
        meta = obs[..., self._meta_start : self._meta_end]

        h_acts = self.acts_head(acts)
        h_emb_A = self._encode_speaker_embs(emb_A)
        h_emb_B = self._encode_speaker_embs(emb_B)
        h_emb_T = self._encode_speaker_embs(emb_T)

        fused = torch.cat([h_acts, h_emb_A, h_emb_B, h_emb_T, meta], dim=-1)

        self.lstm.flatten_parameters()
        if state is None:
            lstm_out, (hidden, cell) = self.lstm(fused)
        else:
            lstm_out, (hidden, cell) = self.lstm(
                fused,
                (
                    state["hidden"].transpose(0, 1).contiguous(),
                    state["cell"].transpose(0, 1).contiguous(),
                ),
            )

        out = lstm_out[:, -1]
        rnn_state = cast(
            RecurrentStateBatch,
            Batch(
                {
                    "hidden": hidden.transpose(0, 1).detach(),
                    "cell": cell.transpose(0, 1).detach(),
                }
            ),
        )
        return out, rnn_state

    def get_preprocess_net(self):
        return ModuleWithVectorOutput.from_module(nn.Identity(), self.output_dim)


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------
def _infer_dims(make_env_fn) -> Tuple[tuple | Dict, int, Any, int]:
    """Spin up a temporary env to infer obs shape, n_actions, action_space, embed_dim."""
    env = make_env_fn()
    space = SpaceInfo.from_env(env)
    obs_shape = space.observation_info.obs_shape
    n_actions = int(space.action_info.action_dim)
    act_space = env.action_space
    embed_dim = getattr(env, "embed_dim", 768)
    env.close()
    return obs_shape, n_actions, act_space, embed_dim  # type: ignore


def _build_networks(
    obs_shape: tuple | Dict, n_actions: int, device: str, embed_dim: int = 768
) -> Tuple[nn.Module, nn.Module, nn.Module]:
    """
    Build actor + two critics, each backed by an independent MultiHeadObsEncoder.
    Weights initialised with orthogonal init (ReLU gain).
    """
    actor_net = MultiHeadObsEncoder(n_actions=n_actions, embed_dim=embed_dim, hidden_size=256, lstm_layers=2)
    critic1_net = MultiHeadObsEncoder(n_actions=n_actions, embed_dim=embed_dim, hidden_size=256, lstm_layers=2)
    critic2_net = MultiHeadObsEncoder(n_actions=n_actions, embed_dim=embed_dim, hidden_size=256, lstm_layers=2)

    actor = DiscreteActor(
        preprocess_net=actor_net,
        action_shape=n_actions,
        hidden_sizes=[256],
        softmax_output=False,
    )
    critic1 = _QNetwork(
        preprocess_net=critic1_net,
        preprocess_dim=critic1_net.get_output_dim(),
        action_shape=n_actions,
    )
    critic2 = _QNetwork(
        preprocess_net=critic2_net,
        preprocess_dim=critic2_net.get_output_dim(),
        action_shape=n_actions,
    )

    for m in [actor, critic1, critic2]:
        for p in m.modules():
            if isinstance(p, nn.Linear):
                nn.init.orthogonal_(p.weight, gain=nn.init.calculate_gain("relu"))
                nn.init.zeros_(p.bias)

    return actor, critic1, critic2
