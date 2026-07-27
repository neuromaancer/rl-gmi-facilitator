# train.py
"""
Training entry-point for the Discrete SAC facilitator agent.

Usage:
    python train.py --run-name my_run --epochs 25 --llm-provider vllm ...
"""

import argparse
import itertools
import multiprocessing
import os
import pathlib
import random
import sys
from datetime import datetime
from functools import partial

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

import numpy as np
import torch
from dotenv import load_dotenv
from tianshou.data import Collector
from tianshou.env import DummyVectorEnv

from gmit.agents.taxonomy import ParticipantStyle, ParticipantType
from gmit.agents.facilitator import SACDiscreteConfig, train_sac_with_trainer_class
from gmit.env.factory import make_env_instance
from gmit.env.reward import BASE_REWARD_PROFILE, available_reward_profiles


def _safe_job_tag(name: str) -> str:
    clean = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in (name or ""))
    return clean.strip("_") or "run"


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the Discrete SAC facilitator agent.")

    # Environment
    p.add_argument("--turns", type=int, default=100)
    p.add_argument("--theme", type=str, default="Diet change")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )

    # Training
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--step-per-epoch", type=int, default=1000)
    p.add_argument("--step-per-collect", type=int, default=40)
    p.add_argument("--update-per-step", type=float, default=0.1)
    p.add_argument("--start-timesteps", type=int, default=1000)
    p.add_argument("--episode-per-test", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-size", type=int, default=50000)
    p.add_argument(
        "--save-interval",
        type=int,
        default=1,
        help="Epochs between rolling checkpoint updates; 0 disables interim saves",
    )
    p.add_argument(
        "--save-epoch-snapshots",
        action="store_true",
        default=False,
        help="When set, keep epoch-stamped checkpoint snapshots in addition to the rolling checkpoint.",
    )

    # SAC hyper-params
    p.add_argument("--auto-alpha", action="store_true", default=True)
    p.add_argument("--no-auto-alpha", dest="auto_alpha", action="store_false")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--lr-actor", type=float, default=3e-4)
    p.add_argument("--lr-critic", type=float, default=3e-4)
    p.add_argument("--n-train-envs", type=int, default=4)
    p.add_argument("--n-test-envs", type=int, default=1)
    p.add_argument(
        "--eval-policy-mode",
        type=str,
        default="greedy",
        choices=["greedy", "sampled"],
        help="Policy behavior during test collection: greedy uses mode, sampled uses stochastic sampling like training.",
    )
    p.add_argument("--render", type=float, default=None)

    # Curriculum
    p.add_argument("--curriculum", action="store_true", default=True)
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    p.add_argument(
        "--curriculum-mode", type=str, default="soft", choices=["soft", "hard", "off"]
    )
    p.add_argument("--curriculum-stages", type=str, default="3,6")

    # LLM
    p.add_argument("--llm-provider", type=str, default="mistral")
    p.add_argument("--llm-model-participants", type=str, default="mistral-small-latest")
    p.add_argument("--llm-model-facilitator", type=str, default="mistral-small-latest")
    p.add_argument("--llm-model-stage", type=str, default="mistral-small-latest")
    p.add_argument("--llm-base-url", type=str, default=None)
    p.add_argument(
        "--encoder-model", type=str, default="sentence-transformers/all-mpnet-base-v2"
    )
    p.add_argument(
        "--participant-style",
        type=str,
        default=ParticipantStyle.GMIT.value,
        choices=[s.value for s in ParticipantStyle],
        help="Participant simulator style",
    )
    p.add_argument(
        "--reward-profile",
        type=str,
        default=BASE_REWARD_PROFILE,
        choices=list(available_reward_profiles()),
        help="Named reward profile; baseline preserves the original reward behavior",
    )
    p.add_argument(
        "--stage-alpha",
        type=float,
        default=None,
        help="Override the stage reward weight inside the environment reward config.",
    )

    p.add_argument(
        "--use-readiness",
        action="store_true",
        default=False,
        help="Enable participant readiness/reactance mechanism (disabled by default)",
    )
    p.add_argument(
        "--open-persona-version",
        type=str,
        default="v1",
        choices=["v1", "v2"],
        help="GMIT OPEN-participant persona variant. v1 is current repo behavior; v2 is closer to the paper/DREAM wording.",
    )

    # I/O
    p.add_argument("--exp-root", type=str, default="./experiments")
    p.add_argument("--run-name", type=str, default="sac_run_default")
    p.add_argument(
        "--num-final-interactions",
        type=int,
        default=10,
        help="Episodes per participant pair to generate after training",
    )

    return p


def main():
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    load_dotenv()

    args = _build_arg_parser().parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Experiment directory
    exp_dir = pathlib.Path(args.exp_root) / args.run_name
    for sub in ("checkpoints", "results", "logs"):
        (exp_dir / sub).mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("RUN_NAME", args.run_name)
    job_tag = _safe_job_tag(os.environ.get("RUN_NAME", args.run_name))
    csv_name = f"{job_tag}_dialog_acts_test.csv"

    # Shared env kwargs
    _common = dict(
        theme=args.theme,
        turns=args.turns,
        llm_provider=args.llm_provider,
        llm_model_participants=args.llm_model_participants,
        llm_model_facilitator=args.llm_model_facilitator,
        llm_model_stage=args.llm_model_stage,
        llm_base_url=args.llm_base_url,
        encoder_model=args.encoder_model,
        participant_style=args.participant_style,
        reward_profile=args.reward_profile,
        stage_alpha=args.stage_alpha,
        csv_name=csv_name,
        use_readiness=args.use_readiness,
        open_persona_version=args.open_persona_version,
    )

    make_train_env = partial(make_env_instance, seed=args.seed, silent=True, **_common)
    make_test_env = partial(
        make_env_instance, seed=args.seed + 9999, dump_csv=True, silent=False, **_common
    )

    cfg = SACDiscreteConfig(
        device=args.device,
        max_epoch=args.epochs,
        step_per_epoch=args.step_per_epoch,
        step_per_collect=args.step_per_collect,
        episode_per_test=args.episode_per_test,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        gamma=args.gamma,
        tau=args.tau,
        alpha=args.alpha,
        auto_alpha=args.auto_alpha,
        n_train_envs=args.n_train_envs,
        n_test_envs=args.n_test_envs,
        eval_policy_mode=args.eval_policy_mode,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        update_per_step=args.update_per_step,
        start_timesteps=args.start_timesteps,
        curriculum=args.curriculum,
        curriculum_mode=args.curriculum_mode,
        curriculum_stages=args.curriculum_stages,
        save_interval=args.save_interval,
        save_epoch_snapshots=args.save_epoch_snapshots,
    )

    policy, result = train_sac_with_trainer_class(
        make_env_fn=make_train_env,
        cfg=cfg,
        render_eval_sec=args.render,
        exp_dir=str(exp_dir),
        run_name=args.run_name,
        make_test_env_fn=make_test_env,
    )
    print("Training finished.")
    print("Result summary:", result)

    # Save final policy checkpoint
    ckpt_path = exp_dir / "checkpoints" / f"{args.run_name}_policy.pt"
    torch.save(
        {
            "policy": policy.state_dict(),
            "meta": {
                "run_name": args.run_name,
                "epoch": int(args.epochs),
                "env_step": None,
                "gradient_step": None,
                "interrupted": False,
                "final": True,
            },
        },
        ckpt_path,
    )
    print(f"[Train] Final checkpoint saved to: {ckpt_path}")

    # Generate final interactions
    if args.num_final_interactions > 0:
        all_pairs = list(itertools.combinations_with_replacement(list(ParticipantType), 2))
        n_pairs = len(all_pairs)
        total = args.num_final_interactions * n_pairs

        print(f"\n{'=' * 30} GENERATING {total} FINAL INTERACTIONS {'=' * 30}")
        print(
            f"[Final] {n_pairs} participant pairs × {args.num_final_interactions} episodes each"
        )

        gen_chats_dir = pathlib.Path("data/generated_chats")
        gen_chats_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        final_csv_path = gen_chats_dir / f"{args.run_name}_{timestamp}_interactions.csv"
        print(f"[Final] Logging to: {final_csv_path.resolve()}")

        policy.eval()

        for pair_idx, (pA_type, pB_type) in enumerate(all_pairs):
            pair_start_id = pair_idx * args.num_final_interactions
            print(
                f"\n--- Pair {pair_idx + 1}/{n_pairs}: "
                f"A={pA_type.name}, B={pB_type.name} "
                f"({args.num_final_interactions} episodes) ---"
            )

            def make_pair_env(pa=pA_type, pb=pB_type, start_id=pair_start_id):
                env = make_test_env()
                env.A.participant_type = pa
                env.B.participant_type = pb
                env.randomize_participants = False
                env._episode_id = start_id - 1
                if hasattr(env, "start_da_csv_logging"):
                    env.start_da_csv_logging(str(final_csv_path))
                if hasattr(env, "render"):
                    env.render()
                return env

            pair_env = DummyVectorEnv([make_pair_env])
            pair_collector = Collector(policy, pair_env)
            pair_collector.reset()
            r = pair_collector.collect(n_episode=args.num_final_interactions)
            print(f"    Result: {r}")
            pair_env.close()

        print(f"\n[Final] All interactions saved to: {final_csv_path}")
        print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
