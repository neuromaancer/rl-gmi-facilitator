#!/usr/bin/env python3
"""
Regenerate clean dialogues from a saved RL checkpoint.

Usage:
    python regenerate.py \
        --checkpoint experiments/example_run/checkpoints/example_policy.pt \
        --llm-provider vllm \
        --llm-model-participants Qwen/Qwen3-8B \
        --llm-model-facilitator Qwen/Qwen3-8B \
        --llm-model-stage Qwen/Qwen3-8B \
        --llm-base-url http://127.0.0.1:8000/v1 \
        --output data/generated_chats/example_rl_dialogues.csv
"""

from __future__ import annotations

import argparse
import itertools
import pathlib
import random
import sys

import numpy as np
import torch
from dotenv import load_dotenv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from tianshou.data import Collector
from tianshou.env import DummyVectorEnv

from gmit.agents.taxonomy import ParticipantStyle, ParticipantType
from gmit.agents.facilitator import (
    SafetyEnvWrapper,
    _build_networks,
    _infer_dims,
)

# Reuse make_env_instance from train.py
from train import make_env_instance


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Regenerate dialogues from checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to policy checkpoint (.pt file)",
    )
    parser.add_argument(
        "--random-policy",
        action="store_true",
        help="Use a random policy instead of loading a checkpoint",
    )
    parser.add_argument(
        "--output", type=str, required=True, help="Output CSV path for dialogue acts"
    )
    parser.add_argument(
        "--episodes-per-pair",
        type=int,
        default=10,
        help="Episodes per participant pair (default 10, 6 pairs = 60 total)",
    )
    parser.add_argument("--turns", type=int, default=30, help="Episode horizon (turns)")
    parser.add_argument("--theme", type=str, default="Diet change")
    parser.add_argument("--seed", type=int, default=42)

    # LLM args
    parser.add_argument("--llm-provider", type=str, default="vllm")
    parser.add_argument("--llm-model-participants", type=str, required=True)
    parser.add_argument("--llm-model-facilitator", type=str, required=True)
    parser.add_argument("--llm-model-stage", type=str, required=True)
    parser.add_argument("--llm-base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument(
        "--encoder-model", type=str, default="sentence-transformers/all-mpnet-base-v2"
    )
    parser.add_argument(
        "--participant-style",
        type=str,
        default=ParticipantStyle.GMIT.value,
        choices=[s.value for s in ParticipantStyle],
    )
    parser.add_argument(
        "--use-readiness",
        action="store_true",
        default=False,
        help="Enable the participant readiness/reactance simulator during regeneration.",
    )
    parser.add_argument(
        "--open-persona-version",
        type=str,
        default="v1",
        choices=["v1", "v2"],
        help="GMIT OPEN-participant persona variant to use during regeneration.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # -- Build env factory --
    def make_test_env():
        env = make_env_instance(
            theme=args.theme,
            turns=args.turns,
            seed=args.seed + 9999,
            llm_provider=args.llm_provider,
            llm_model_participants=args.llm_model_participants,
            llm_model_facilitator=args.llm_model_facilitator,
            llm_model_stage=args.llm_model_stage,
            llm_base_url=args.llm_base_url,
            participant_style=args.participant_style,
            dump_csv=False,
            csv_name="",
            silent=True,
            encoder_model=args.encoder_model,
            use_readiness=args.use_readiness,
            open_persona_version=args.open_persona_version,
        )
        return SafetyEnvWrapper(env)

    # -- Infer dimensions and build networks --
    print("[Regen] Inferring dimensions...")
    obs_shape, n_actions, action_space, embed_dim = _infer_dims(make_test_env)

    print(f"[Regen] Actions: {n_actions}, Embed dim: {embed_dim}")
    actor, critic1, critic2 = _build_networks(
        obs_shape, n_actions, device=args.device, embed_dim=embed_dim
    )

    device = torch.device(args.device)
    actor.to(device)
    critic1.to(device)
    critic2.to(device)

    # -- Build algorithm and load checkpoint --
    from tianshou.algorithm.modelfree.discrete_sac import DiscreteSAC, DiscreteSACPolicy
    from tianshou.algorithm.modelfree.sac import AutoAlpha
    from tianshou.algorithm.optim import AdamOptimizerFactory

    policy = DiscreteSACPolicy(actor=actor, action_space=action_space)
    algorithm = DiscreteSAC(
        policy=policy,
        critic=critic1,
        critic_optim=AdamOptimizerFactory(lr=3e-4),
        critic2=critic2,
        critic2_optim=AdamOptimizerFactory(lr=3e-4),
        policy_optim=AdamOptimizerFactory(lr=3e-4),
        gamma=0.99,
        tau=0.005,
        alpha=AutoAlpha(
            target_entropy=-np.log(n_actions) * 0.98,
            log_alpha=0.0,
            optim=AdamOptimizerFactory(lr=3e-4),
        ),
    )

    # Load checkpoint or use random policy
    if args.random_policy:
        print("[Regen] Option --random-policy used. Using random actions.")
        from tianshou.data import Batch
        from tianshou.policy import BasePolicy

        class RandomPolicy(BasePolicy):
            def forward(self, batch, state=None, **kwargs):
                logits = torch.ones(len(batch.obs), action_space.n)
                act = torch.randint(0, action_space.n, (len(batch.obs),))
                return Batch(logits=logits, act=act, state=state)

            def learn(self, batch, **kwargs):
                return {}

        algorithm = RandomPolicy(action_space=action_space)
        algorithm.eval()
    else:
        if not args.checkpoint:
            raise ValueError(
                "Must provide --checkpoint unless --random-policy is used."
            )
        ckpt_path = pathlib.Path(args.checkpoint)
        print(f"[Regen] Loading checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        # New format: dict with 'policy' and 'algorithm' keys.
        # Old format: raw policy state_dict (backward compatible).
        if isinstance(ckpt, dict) and "policy" in ckpt:
            policy.load_state_dict(ckpt["policy"])
            print("[Regen] Loaded 'policy' key from checkpoint dict.")
        else:
            policy.load_state_dict(ckpt)
            print("[Regen] Loaded raw checkpoint (legacy format).")
        policy.eval()
        print("[Regen] Checkpoint loaded, policy in eval mode.")

    # -- Generate 60 episodes --
    all_pairs = list(itertools.combinations_with_replacement(list(ParticipantType), 2))
    episodes_per_pair = args.episodes_per_pair
    total_episodes = episodes_per_pair * len(all_pairs)

    print(f"\n{'=' * 60}")
    print(f"  REGENERATING {total_episodes} EPISODES")
    print(f"  {len(all_pairs)} pairs × {episodes_per_pair} episodes each")
    print(f"  Output: {output_path}")
    print(f"{'=' * 60}")

    for pair_idx, (pA_type, pB_type) in enumerate(all_pairs):
        pair_start_id = pair_idx * episodes_per_pair
        print(
            f"\n--- Pair {pair_idx + 1}/{len(all_pairs)}: "
            f"A={pA_type.name}, B={pB_type.name} "
            f"({episodes_per_pair} episodes, IDs {pair_start_id}–{pair_start_id + episodes_per_pair - 1}) ---"
        )

        def make_pair_env(pa=pA_type, pb=pB_type, start_id=pair_start_id):
            env = make_test_env()
            inner = env.env if hasattr(env, "env") else env
            inner.A.participant_type = pa
            inner.B.participant_type = pb
            inner.randomize_participants = False
            inner._episode_id = start_id - 1
            if hasattr(inner, "start_da_csv_logging"):
                inner.start_da_csv_logging(str(output_path))
            if hasattr(inner, "render"):
                inner.render()
            return env

        pair_env = DummyVectorEnv([make_pair_env])
        pair_collector = Collector(algorithm, pair_env)
        pair_collector.reset()

        result = pair_collector.collect(n_episode=episodes_per_pair)
        print(f"    Result: {result}")

        pair_env.close()

    print(f"\n[Regen] All {total_episodes} episodes saved to: {output_path}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
