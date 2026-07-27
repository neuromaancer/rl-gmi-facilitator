# src/gmit/agents/trainer.py
"""
SAC training loop and supporting utilities.

Exports:
  - SACDiscreteConfig    — training hyper-parameters dataclass
  - SafetyEnvWrapper     — gymnasium wrapper that sanitises obs/rewards
  - train_sac_with_trainer_class — main training entry-point
"""
from __future__ import annotations

import csv
import itertools
import os
import pathlib
import signal
import sys
import textwrap
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from tianshou.algorithm.modelfree.discrete_sac import DiscreteSAC, DiscreteSACPolicy
from tianshou.algorithm.modelfree.sac import AutoAlpha
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Batch, Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv, SubprocVectorEnv
from tianshou.trainer import OffPolicyTrainerParams
from tianshou.utils.logger.tensorboard import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter

from gmit.agents.networks import _build_networks, _infer_dims
from gmit.agents.taxonomy import ParticipantType


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class SACDiscreteConfig:
    """Hyper-parameters for Discrete SAC training."""

    device: str = "cuda"
    max_epoch: int = 10
    step_per_epoch: int = 2000
    step_per_collect: int = 10
    episode_per_test: int = 5
    batch_size: int = 256
    buffer_size: int = 50000
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.2          # used only when auto_alpha=False
    auto_alpha: bool = True
    n_train_envs: int = 1
    n_test_envs: int = 1
    eval_policy_mode: str = "greedy"
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    update_per_step: float = 0.1
    start_timesteps: int = 1000
    curriculum: bool = True
    curriculum_stages: str = "3,6"  # epoch boundaries for easy→medium→hard
    curriculum_mode: str = "soft"   # "soft" (weighted sampling), "hard" (gate), "off"
    save_interval: int = 1          # epochs between periodic checkpoint saves
    save_epoch_snapshots: bool = False  # if True, also keep epoch-stamped checkpoint copies



# ---------------------------------------------------------------------------
# Safety env wrapper
# ---------------------------------------------------------------------------
class SafetyEnvWrapper(gym.Wrapper):
    """Sanitise obs/reward and validate actions (NumPy 2.0 safe)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert hasattr(self, "observation_space") and hasattr(self, "action_space")

    def _sanitize_obs(self, obs):
        if isinstance(self.observation_space, spaces.Dict):
            assert isinstance(obs, dict), "obs must be dict for Dict space"
            clean = {}
            for k, subspace in self.observation_space.spaces.items():
                arr = np.asarray(obs[k], dtype=np.float32)
                arr = np.nan_to_num(arr)
                if not np.isfinite(arr).all():
                    raise AssertionError(f"non-finite obs['{k}'] after sanitize")
                if subspace.shape is not None:
                    assert arr.shape == subspace.shape, (
                        f"obs['{k}'] shape {arr.shape} != {subspace.shape}"
                    )
                clean[k] = arr
            return clean
        else:
            arr = np.asarray(obs, dtype=np.float32)
            arr = np.nan_to_num(arr)
            if not np.isfinite(arr).all():
                raise AssertionError("non-finite obs after sanitize")
            if self.observation_space.shape is not None:
                assert arr.shape == self.observation_space.shape, (
                    f"obs shape {arr.shape} != {self.observation_space.shape}"
                )
            return arr

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._sanitize_obs(obs), info

    def step(self, action):
        if isinstance(self.action_space, spaces.Discrete):
            action = int(action)
        assert self.action_space.contains(action), f"invalid action: {action}"
        obs, rew, terminated, truncated, info = self.env.step(action)
        try:
            rew = float(rew)
        except Exception:
            rew = float(np.asarray(rew, dtype=np.float32))
        if not np.isfinite(rew):
            rew = 0.0
        obs = self._sanitize_obs(obs)
        assert isinstance(terminated, (bool, np.bool_)), "terminated must be bool"
        assert isinstance(truncated, (bool, np.bool_)), "truncated must be bool"
        return obs, rew, terminated, truncated, info


def _wrap_safe(make_env_fn: Callable[[], gym.Env]) -> Callable[[], gym.Env]:
    def factory():
        return SafetyEnvWrapper(make_env_fn())
    return factory


# ---------------------------------------------------------------------------
# Vectorised env helpers
# ---------------------------------------------------------------------------
def _make_vec_envs(
    make_train_env_fn: Callable[[], Any],
    make_test_env_fn: Callable[[], Any],
    n_train: int,
    n_test: int,
):
    """SubprocVectorEnv for training (parallel), DummyVectorEnv for testing."""
    if n_train > 1:
        train_envs = SubprocVectorEnv([make_train_env_fn for _ in range(n_train)])
    else:
        train_envs = DummyVectorEnv([make_train_env_fn for _ in range(n_train)])
    test_envs = DummyVectorEnv([make_test_env_fn for _ in range(n_test)])
    return train_envs, test_envs


# ---------------------------------------------------------------------------
# Batch sanitation helpers
# ---------------------------------------------------------------------------
_ALLOWED_KEYS = {"obs", "act", "rew", "terminated", "truncated", "obs_next"}


def _nan_paths(x: Any, path: str = "") -> List[str]:
    offenders: List[str] = []
    if isinstance(x, Batch):
        for k, v in x.items():
            offenders.extend(_nan_paths(v, f"{path}.{k}" if path else k))
        return offenders
    if torch.is_tensor(x):
        arr = x.detach().cpu().numpy()
        if not np.isfinite(arr).all():
            where = np.argwhere(~np.isfinite(arr))
            for idx in (where[:5] if where.size else []):
                offenders.append(f"{path}[{','.join(map(str, idx.tolist()))}]")
            if not where.size:
                offenders.append(path or "<tensor>")
        return offenders
    try:
        arr = np.asarray(x)
    except Exception:
        return offenders
    if np.issubdtype(arr.dtype, np.number) and not np.isfinite(arr).all():
        where = np.argwhere(~np.isfinite(arr))
        for idx in (where[:5] if where.size else []):
            offenders.append(f"{path}[{','.join(map(str, idx.tolist()))}]")
        if not where.size:
            offenders.append(path or "<array>")
    return offenders


def _sanitize_numeric_inplace(x: Any) -> Any:
    if isinstance(x, Batch):
        for k in list(x.keys()):
            x[k] = _sanitize_numeric_inplace(x[k])
        return x
    if torch.is_tensor(x):
        return torch.nan_to_num(x)
    try:
        arr = np.asarray(x)
        if np.issubdtype(arr.dtype, np.number):
            return np.nan_to_num(arr)
    except Exception:
        pass
    return x


def _force_drop_key(batch: Batch, key: str) -> None:
    for getter, deleter in [
        (lambda b: key in b.keys(), lambda b: b.__delitem__(key)),
        (lambda b: hasattr(b, key), lambda b: delattr(b, key)),
    ]:
        try:
            if getter(batch):
                try:
                    deleter(batch)
                except Exception:
                    pass
        except Exception:
            pass


def _prune_to_allowed(batch: Batch) -> None:
    _force_drop_key(batch, "info")
    _force_drop_key(batch, "policy")
    for k in list(batch.keys()):
        if k not in _ALLOWED_KEYS:
            try:
                del batch[k]  # ty:ignore
            except Exception:
                try:
                    setattr(batch, k, None)
                except Exception:
                    pass
    _sanitize_numeric_inplace(batch)
    if "rew" in batch:
        try:
            batch.rew = np.nan_to_num(np.asarray(batch.rew, dtype=np.float32))
        except Exception:
            pass


def _strip_buffer_meta(buf: VectorReplayBuffer, keys=("info", "policy")) -> None:
    try:
        meta = getattr(buf, "_meta", None)
        if isinstance(meta, Batch):
            for k in keys:
                try:
                    if k in meta.keys():
                        del meta[k]
                except Exception:
                    pass
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------
def train_sac_with_trainer_class(
    make_env_fn: Callable[[], Any],
    cfg: SACDiscreteConfig,
    render_eval_sec: Optional[float] = None,
    exp_dir: str = "experiments/run",
    run_name: str = "run",
    make_test_env_fn: Optional[Callable[[], Any]] = None,
):
    # 1. Paths
    root_path = pathlib.Path(exp_dir)
    log_path = root_path / "logs"
    results_path = root_path / "results"
    log_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)

    print("\n[Trainer] === LOGGING DEBUG INFO ===")
    print(f"[Trainer] Experiment Dir:    {root_path.resolve()}")
    print(f"[Trainer] Log Path:          {log_path.resolve()}")

    reward_csv_path = results_path / "training_rewards.csv"
    print(f"[Trainer] Rewards CSV Path:  {reward_csv_path.resolve()}")
    print("[Trainer] ============================\n")

    with open(reward_csv_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "step", "total", "r_out", "r_stage", "r_coh", "r_strat", "r_repeat"]
        )
    print("[Trainer] SUCCESS: Initialized CSV header.")

    writer = SummaryWriter(log_dir=str(log_path))
    logger = TensorboardLogger(writer, save_interval=max(1, cfg.save_interval))
    _epoch_tracker = [0]
    _env_step_tracker = [0]
    _grad_step_tracker = [0]

    # 2. Step hook for TensorBoard + CSV logging
    class DetailedSafeLogHook:
        def __init__(self, writer, csv_path):
            self.writer = writer
            self.csv_path = csv_path
            self.collector = None
            self._has_printed_debug = False

        def __call__(self, *args, **kwargs):
            action_batch = kwargs.get("action_batch")
            rollout_batch = kwargs.get("rollout_batch")
            if action_batch is None or rollout_batch is None:
                for arg in args:
                    if hasattr(arg, "obs") or hasattr(arg, "rew"):
                        rollout_batch = arg
                    elif hasattr(arg, "act") or hasattr(arg, "logits") or isinstance(arg, torch.Tensor):
                        action_batch = arg

            if not self._has_printed_debug:
                print(f"[Hook] Hook triggered! Batch found: {rollout_batch is not None}")
                if rollout_batch is not None and hasattr(rollout_batch, "info"):
                    print(f"[Hook] Sample Info Keys: {list(rollout_batch.info.keys())}")
                self._has_printed_debug = True

            if rollout_batch is None:
                return

            step = self.collector.collect_step if self.collector else 0

            if hasattr(rollout_batch, "info") and isinstance(rollout_batch.info, Batch):
                infos = rollout_batch.info

                def _get_val(k):
                    v = infos.get(k, 0.0)
                    return float(np.mean(v)) if hasattr(v, "__len__") else float(v)

                for key in ["r_out", "r_stage", "r_coh", "r_strat", "r_repeat", "total"]:
                    if key in infos:
                        self.writer.add_scalar(f"train/comp_{key}", _get_val(key), step)

                try:
                    with open(self.csv_path, "a", newline="") as f:
                        csv.writer(f).writerow([
                            _epoch_tracker[0], step,
                            _get_val("total"), _get_val("r_out"),
                            _get_val("r_stage"), _get_val("r_coh"), _get_val("r_strat"),
                            _get_val("r_repeat"),
                        ])
                except Exception as io_err:
                    print(f"[Hook] CRITICAL ERROR WRITING CSV: {io_err}")

            if hasattr(action_batch, "act"):
                self.writer.add_histogram("train/action_dist", action_batch.act, step)

            if hasattr(action_batch, "policy"):
                _force_drop_key(action_batch, "policy")
            _force_drop_key(rollout_batch, "info")
            _prune_to_allowed(action_batch)  # ty:ignore[invalid-argument-type]
            _prune_to_allowed(rollout_batch)

    # 3. Build envs
    log_hook = DetailedSafeLogHook(writer, reward_csv_path)

    if make_test_env_fn is None:
        make_test_env_fn = make_env_fn

    safe_make_train = _wrap_safe(make_env_fn)
    safe_make_test = _wrap_safe(make_test_env_fn)

    print("[Trainer] Inferring dimensions...")
    obs_shape, n_actions, action_space, embed_dim = _infer_dims(safe_make_train)
    device = torch.device(cfg.device)

    print("[Trainer] Creating vectorized envs...")
    train_envs, test_envs = _make_vec_envs(safe_make_train, safe_make_test,
                                            n_train=cfg.n_train_envs, n_test=cfg.n_test_envs)

    try:
        test_envs.reset()
    except Exception as e:
        print(f"[Trainer] WARNING: could not pre-reset test envs: {e}")

    try:
        train_envs.set_env_attr("_epoch_idx", 0)
    except Exception as ex:
        print(f"[Trainer] WARNING: could not set epoch on train envs: {ex}")

    try:
        test_envs.set_env_attr("_epoch_idx", 0)
    except Exception as ex:
        print(f"[Trainer] WARNING: could not set epoch on test envs: {ex}")

    # 4. Build networks and algorithm
    print(f"[Trainer] Building networks (embed_dim={embed_dim})...")
    actor, critic1, critic2 = _build_networks(obs_shape, n_actions, device=cfg.device, embed_dim=embed_dim)
    actor.to(device)
    critic1.to(device)
    critic2.to(device)

    eval_policy_mode = str(cfg.eval_policy_mode or "greedy").strip().lower()
    if eval_policy_mode not in {"greedy", "sampled"}:
        raise ValueError(f"Unknown eval_policy_mode: {cfg.eval_policy_mode}")

    policy = DiscreteSACPolicy(
        actor=actor,
        action_space=action_space,
        deterministic_eval=(eval_policy_mode == "greedy"),
    )
    algorithm = DiscreteSAC(
        policy=policy,
        critic=critic1,
        critic_optim=AdamOptimizerFactory(lr=cfg.lr_critic),
        critic2=critic2,
        critic2_optim=AdamOptimizerFactory(lr=cfg.lr_critic),
        policy_optim=AdamOptimizerFactory(lr=cfg.lr_actor),
        gamma=cfg.gamma,
        tau=cfg.tau,
        alpha=(
            AutoAlpha(
                target_entropy=-np.log(n_actions) * 0.98,
                log_alpha=0.0,
                optim=AdamOptimizerFactory(lr=cfg.lr_actor),
            )
            if cfg.auto_alpha
            else cfg.alpha
        ),
    )
    print(f"[Trainer] Auto-alpha: {cfg.auto_alpha} (target_entropy={-np.log(n_actions) * 0.98:.2f})")
    print(f"[Trainer] Eval policy mode: {eval_policy_mode}")

    # 5. Checkpointing & signal handling
    ckpt_dir = root_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _save(
        path: pathlib.Path,
        *,
        epoch: int,
        env_step: int,
        gradient_step: int,
        interrupted: bool = False,
    ) -> None:
        """Save both algorithm state (for resuming) and policy state (for regen)."""
        torch.save(
            {
                "algorithm": algorithm.state_dict(),
                "policy": algorithm.policy.state_dict(),
                "meta": {
                    "run_name": run_name,
                    "epoch": int(epoch),
                    "env_step": int(env_step),
                    "gradient_step": int(gradient_step),
                    "interrupted": bool(interrupted),
                },
            },
            path,
        )

    rolling_ckpt_path = ckpt_dir / f"{run_name}_policy.pt"

    def save_checkpoint_fn(epoch, env_step, gradient_step):
        _epoch_tracker[0] = int(epoch)
        _env_step_tracker[0] = int(env_step)
        _grad_step_tracker[0] = int(gradient_step)
        path = rolling_ckpt_path
        _save(
            path,
            epoch=epoch,
            env_step=env_step,
            gradient_step=gradient_step,
            interrupted=False,
        )
        print(f"[Trainer] Rolling checkpoint updated at epoch {epoch}: {path}")
        if cfg.save_epoch_snapshots:
            snapshot_path = ckpt_dir / f"{run_name}_epoch{int(epoch)}.pt"
            _save(
                snapshot_path,
                epoch=epoch,
                env_step=env_step,
                gradient_step=gradient_step,
                interrupted=False,
            )
            print(f"[Trainer] Epoch snapshot saved at epoch {epoch}: {snapshot_path}")
        return str(path)

    def signal_handler(sig, frame):
        print(f"\n[Trainer] Signal {sig} received. Saving emergency checkpoint...")
        path = rolling_ckpt_path
        _save(
            path,
            epoch=_epoch_tracker[0],
            env_step=_env_step_tracker[0],
            gradient_step=_grad_step_tracker[0],
            interrupted=True,
        )
        print(
            "[Trainer] Latest checkpoint saved: "
            f"{path} (epoch={_epoch_tracker[0]}, env_step={_env_step_tracker[0]}, "
            f"gradient_step={_grad_step_tracker[0]})"
        )
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # 6. Curriculum learning
    _EASY_PAIRS = [
        (ParticipantType.OPEN, ParticipantType.OPEN),
        (ParticipantType.OPEN, ParticipantType.RECEPTIVE),
    ]
    _MEDIUM_PAIRS = _EASY_PAIRS + [
        (ParticipantType.RECEPTIVE, ParticipantType.RECEPTIVE),
        (ParticipantType.OPEN, ParticipantType.RESISTANT),
        (ParticipantType.RECEPTIVE, ParticipantType.RESISTANT),
    ]
    _HARD_PAIRS = [
        (ParticipantType.RESISTANT, ParticipantType.RESISTANT),
    ]
    _ALL_PAIRS = list(itertools.combinations_with_replacement(list(ParticipantType), 2))

    if cfg.curriculum:
        _raw = [float(x) for x in cfg.curriculum_stages.split(",")]
        assert len(_raw) == 2, f"Expected 2 curriculum boundaries, got {_raw}"
        _boundaries = [
            int(x * cfg.max_epoch) if 0.0 < x < 1.0 else int(x) for x in _raw
        ]
        _b1, _b2 = _boundaries
        if cfg.curriculum_mode == "off":
            print("[Trainer] Curriculum mode 'off': all pairs from epoch 1")
        elif cfg.curriculum_mode == "soft":
            print(f"[Trainer] Soft curriculum: epochs 1-{_b1} easy-biased, "
                  f"{_b1+1}-{_b2} balanced, {_b2+1}+ hard-biased")
        else:
            print(f"[Trainer] Hard curriculum: epochs 1-{_b1} easy, "
                  f"{_b1+1}-{_b2} medium, {_b2+1}+ all")
    else:
        _b1, _b2 = 0, 0
        print("[Trainer] Curriculum disabled: all pairs from epoch 1")

    _MEDIUM_ONLY = _MEDIUM_PAIRS[len(_EASY_PAIRS):]  # medium-exclusive pairs

    def _soft_weights(epoch):
        """Compute per-pair sampling weights for the soft curriculum."""
        if epoch <= _b1:
            w_easy, w_med, w_hard = 0.60, 0.25, 0.15
        elif epoch <= _b2:
            w_easy, w_med, w_hard = 0.25, 0.40, 0.35
        else:
            w_easy, w_med, w_hard = 0.30, 0.50, 0.20
        weights = {}
        for p in _EASY_PAIRS:
            weights[p] = w_easy / len(_EASY_PAIRS)
        for p in _MEDIUM_ONLY:
            weights[p] = w_med / len(_MEDIUM_ONLY)
        for p in _HARD_PAIRS:
            weights[p] = w_hard / len(_HARD_PAIRS)
        return weights

    def _apply_pair_weights_to_venv(venv, weights: Dict[tuple, float]):
        """Push soft-curriculum weights into all workers of a vector env."""
        pairs = list(weights.keys())
        probs = np.array(list(weights.values()))
        probs = probs / probs.sum()
        venv.set_env_attr("_pair_weights", weights)
        venv.set_env_attr("_weighted_pairs", pairs)
        venv.set_env_attr("_weighted_probs", probs)

    def _apply_allowed_pairs_to_venv(venv, pairs: list):
        """Push hard-gate curriculum pairs into all workers of a vector env."""
        venv.set_env_attr("all_participant_pairs", pairs)
        venv.set_env_attr("_episode_id", 0)
        venv.set_env_attr("_pair_weights", None)
        venv.set_env_attr("_weighted_pairs", None)
        venv.set_env_attr("_weighted_probs", None)

    def _train_fn(epoch, env_step):
        _epoch_tracker[0] = epoch
        _env_step_tracker[0] = int(env_step)
        try:
            train_envs.set_env_attr("_epoch_idx", epoch)
        except Exception as ex:
            print(f"[Trainer] WARNING: could not set epoch on train envs: {ex}")
        if cfg.curriculum and cfg.curriculum_mode != "off":
            try:
                if cfg.curriculum_mode == "soft":
                    _apply_pair_weights_to_venv(train_envs, _soft_weights(epoch))
                else:
                    pairs = _EASY_PAIRS if epoch <= _b1 else (
                        _MEDIUM_PAIRS if epoch <= _b2 else _ALL_PAIRS)
                    _apply_allowed_pairs_to_venv(train_envs, pairs)
            except Exception as ex:
                print(f"[Trainer] WARNING: curriculum update failed: {ex}")

    # 7. Buffer & collectors
    print(f"[Trainer] Allocating buffer: size={cfg.buffer_size}")
    buffer = VectorReplayBuffer(total_size=cfg.buffer_size, buffer_num=len(train_envs))

    print("[Trainer] Building collectors with hook...")
    train_collector = Collector(
        policy=algorithm,
        env=train_envs,
        buffer=buffer,
        exploration_noise=True,
        on_step_hook=log_hook,
    )
    log_hook.collector = train_collector
    _test_eval_logging_enabled = [False]

    def _extract_last_present(info_obj: Any, key: str):
        if info_obj is None:
            return None
        try:
            values = info_obj.get(key, None) if hasattr(info_obj, "get") else getattr(info_obj, key, None)
        except Exception:
            values = getattr(info_obj, key, None)
        if values is None:
            return None
        if isinstance(values, np.ndarray):
            seq = values.tolist()
        elif isinstance(values, (list, tuple)):
            seq = list(values)
        else:
            return values
        for item in reversed(seq):
            if item not in (None, "", [], {}):
                return item
        return None

    def _test_episode_log_hook(episode_batch):
        if not _test_eval_logging_enabled[0]:
            return None

        info = getattr(episode_batch, "info", None)
        dialog_rows = _extract_last_present(info, "dialog_act_rows")
        final_trajectory = _extract_last_present(info, "final_trajectory")
        epoch_label = os.environ.get("GMIT_CURRENT_TEST_EPOCH", "?")

        if isinstance(dialog_rows, list) and dialog_rows:
            facilitator_acts = [
                str(r.get("act", ""))
                for r in dialog_rows
                if str(r.get("speaker", "")) == "Facilitator"
            ]
            participant_acts = [
                f"{r.get('speaker', '?')}:{r.get('act', '')}"
                for r in dialog_rows
                if str(r.get("speaker", "")) != "Facilitator"
            ]
            if facilitator_acts:
                print(
                    f"[Trainer][Test Acts][epoch {epoch_label}] Facilitator: "
                    + " -> ".join(facilitator_acts)
                )
            if participant_acts:
                print(
                    f"[Trainer][Test Acts][epoch {epoch_label}] Participants: "
                    + " -> ".join(participant_acts)
                )
            return None

        if final_trajectory:
            wrapped = textwrap.fill(
                str(final_trajectory),
                width=120,
                subsequent_indent="    ",
            )
            print(f"[Trainer][Test Acts][epoch {epoch_label}] {wrapped}")
        return None

    test_collector = Collector(
        algorithm,
        test_envs,
        exploration_noise=(eval_policy_mode == "sampled"),
        on_episode_done_hook=_test_episode_log_hook,
    )

    da_csv_path = results_path / "dialog_acts.csv"
    try:
        test_envs.set_env_attr("_csv_path", pathlib.Path(str(da_csv_path)), id=0)
        test_envs.set_env_attr("da_dump_enabled", True, id=0)
    except Exception:
        pass

    def _set_test_dump_enabled(enabled: bool):
        try:
            test_envs.set_env_attr("da_dump_enabled", bool(enabled), id=0)
        except Exception:
            try:
                test_envs.set_env_attr("da_dump_enabled", bool(enabled))
            except Exception:
                pass

    def _stamp_epoch_on_test_envs(epoch: int):
        try:
            test_envs.set_env_attr("_epoch_idx", epoch)
        except Exception:
            pass

    def _maybe_render_test_episodes(epoch: int, env_step: int):
        if render_eval_sec is None or test_collector is None:
            return
        print(f"\n[Trainer] --- Running Test Episodes (Epoch {epoch}) ---")
        for _ in range(cfg.episode_per_test):
            test_collector.reset_env()
            try:
                test_collector.collect(n_episode=1, render=render_eval_sec)
            except Exception as e:
                print(f"[Trainer] ERROR during test collection: {e}")
                break

    def _pre_test_hook(epoch: int, env_step: int):
        epoch = int(epoch)
        if epoch <= 0:
            # OffPolicyTrainer runs an initial test pass before epoch 1. Do not
            # dump that warm-start evaluation so a 5-epoch run yields exactly
            # five labeled test epochs (0..4), not six (0..5).
            _set_test_dump_enabled(False)
            _test_eval_logging_enabled[0] = False
            return

        eval_epoch = epoch - 1
        _set_test_dump_enabled(True)
        _test_eval_logging_enabled[0] = True
        try:
            os.environ["GMIT_CURRENT_TEST_EPOCH"] = str(eval_epoch)
        except Exception:
            pass
        _stamp_epoch_on_test_envs(eval_epoch)
        _maybe_render_test_episodes(eval_epoch, env_step)

    def stop_fn(mean_rewards: float) -> bool:
        return False

    # 8. Warm-up
    print("[Trainer] Starting initial random collection...")
    train_collector.reset()
    try:
        train_collector.collect(n_step=cfg.start_timesteps, random=True)
        _strip_buffer_meta(buffer, keys=("info", "policy"))
        try:
            if len(buffer) > 0 and hasattr(buffer, "hasnull") and buffer.hasnull():
                raise RuntimeError("Buffer contains NaNs after random warm-up.")
        except KeyError:
            pass
    except Exception as e:
        print(f"[Trainer] ERROR during initial random collection: {e}")
        raise

    # 9. Train
    print("[Trainer] Initializing OffPolicyTrainer...")
    trainer_params = OffPolicyTrainerParams(
        max_epochs=cfg.max_epoch,
        epoch_num_steps=cfg.step_per_epoch,
        training_collector=train_collector,
        test_collector=test_collector,
        collection_step_num_env_steps=cfg.step_per_collect,
        test_step_num_episodes=cfg.episode_per_test,
        batch_size=cfg.batch_size,
        update_step_num_gradient_steps_per_sample=cfg.update_per_step,
        stop_fn=stop_fn,
        logger=logger,
        test_fn=_pre_test_hook,  # ty:ignore[invalid-argument-type]
        training_fn=_train_fn,
        save_checkpoint_fn=save_checkpoint_fn if cfg.save_interval > 0 else None,
    )

    print("[Trainer] Starting algorithm.run_training()...")
    try:
        result = algorithm.run_training(trainer_params)
        print(f"[Trainer] Final result: {result}")
    except Exception as e:
        print(f"[Trainer] ERROR during trainer.run(): {e}")
        raise

    train_envs.close()
    test_envs.close()
    return algorithm.policy, result
