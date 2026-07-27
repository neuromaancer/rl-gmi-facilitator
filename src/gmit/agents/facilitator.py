# src/gmit/agents/facilitator.py
"""
Backward-compatible re-export surface for the facilitator agent.

All concrete implementations now live in:
  - gmit.agents.networks  — neural network architectures
  - gmit.agents.trainer   — SAC training loop & config
"""
from gmit.agents.networks import (
    MultiHeadObsEncoder,
    _QNetwork,
    _build_networks,
    _infer_dims,
)
from gmit.agents.trainer import (
    SACDiscreteConfig,
    SafetyEnvWrapper,
    _wrap_safe,
    train_sac_with_trainer_class,
)

__all__ = [
    # Networks
    "MultiHeadObsEncoder",
    "_QNetwork",
    "_build_networks",
    "_infer_dims",
    # Trainer
    "SACDiscreteConfig",
    "SafetyEnvWrapper",
    "_wrap_safe",
    "train_sac_with_trainer_class",
]
