"""Train recurrent PPO and measure unshaped performance on fixed validation seeds."""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from .env import DEFAULT_ENV, MILESTONES, make_env
from .policy import Encoder, Policy

VALIDATION_START = 1_000_000


def rollout(env, seed, model=None, deterministic=True):
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    state = None
    episode_start = np.ones(1, dtype=bool)
    actions = []
    while True:
        if model is None:
            action = int(env.action_space.sample())
        else:
            action, state = model.predict(
                obs, state=state, episode_start=episode_start, deterministic=deterministic
            )
            action = int(action)
        obs, _, terminated, truncated, info = env.step(action)
        actions.append(action)
        episode_start[:] = False
        if terminated or truncated:
            return {
                "seed": seed,
                "length": len(actions),
                "task_return": info["task_return"],
                **{name: info[name] for name in MILESTONES},
                "actions": actions,
            }


def validate(env, episodes, model=None, seed_start=VALIDATION_START, deterministic=True):
    return [rollout(env, seed_start + i, model, deterministic) for i in range(episodes)]


class Metrics(BaseCallback):
    def __init__(self, env, output, episodes, every, seed_start, save_at=()):
        super().__init__()
        self.env, self.output = env, output
        self.episodes, self.every = episodes, every
        self.seed_start = seed_start
        self.save_at = save_at
        self.last_step = -1

    def record(self):
        step = self.num_timesteps
        if step == self.last_step:
            return
        rows = validate(self.env, self.episodes, self.model, self.seed_start)
        metrics = {"steps": step}
        for name in (*MILESTONES, "task_return", "length"):
            metrics[name] = float(np.mean([row[name] for row in rows]))
        with (self.output / "validation.csv").open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metrics))
            if self.last_step == -1:
                writer.writeheader()
            writer.writerow(metrics)
        (self.output / f"validation-{step}.json").write_text(json.dumps(rows, indent=2))
        if step in self.save_at:
            self.model.save(self.output / f"policy-{step}")
        print(json.dumps(metrics), flush=True)
        self.last_step = step

    def _on_training_start(self):
        self.record()

    def _on_rollout_start(self):
        if self.num_timesteps - self.last_step >= self.every:
            self.record()

    def _on_step(self):
        return True

    def _on_training_end(self):
        self.record()


def save_demo(env_id, output, rows, **env_kwargs):
    example = next((row for row in rows if row["success"]), rows[0])
    env = make_env(env_id, render_mode="rgb_array", **env_kwargs)
    try:
        env.reset(seed=example["seed"])
        frames = [Image.fromarray(env.render())]
        for action in example["actions"]:
            env.step(action)
            frames.append(Image.fromarray(env.render()))
        frames[0].save(
            output / "rollout.gif", save_all=True, append_images=frames[1:], duration=120, loop=0
        )
    finally:
        env.close()


def train(args):
    if args.steps < 1 or args.eval_every < 1 or args.episodes < 1:
        raise ValueError("Steps, evaluation interval, and episode count must be positive")
    if any(step <= 0 or step >= args.steps or step % args.eval_every or step % 1024
           for step in args.save_at):
        raise ValueError("Saved policies must be at intermediate validation and rollout boundaries")
    bonuses = (args.novelty, args.key_bonus, args.door_bonus)
    if not all(np.isfinite(bonus) and bonus >= 0 for bonus in bonuses):
        raise ValueError("Reward bonuses must be finite and nonnegative")
    if args.hidden_size is not None and args.hidden_size < 1:
        raise ValueError("Hidden size must be positive")
    if (args.agent == "gru") != (args.graph is None):
        raise ValueError("Fly and rewire agents require --graph. GRU does not use a graph.")
    edges = None
    hidden_size = args.hidden_size or 128
    if args.graph is not None:
        graph = json.loads(args.graph.read_text())
        hidden_size = len(graph["neuron_ids"])
        if args.hidden_size is not None and args.hidden_size != hidden_size:
            raise ValueError("Hidden size must match the graph's neuron count")
        edges = graph["fly_edges" if args.agent == "fly" else "rewired_edges"]

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.graph is not None:
        (args.output / "graph.json").write_text(args.graph.read_text())
    env_kwargs = environment_kwargs(args)
    env = make_vec_env(
        partial(
            make_env, args.env, novelty=args.novelty, key_bonus=args.key_bonus,
            door_bonus=args.door_bonus, **env_kwargs,
        ),
        n_envs=8,
        seed=args.seed,
        monitor_kwargs={"info_keywords": (*MILESTONES, "task_return")},
        monitor_dir=str(args.output),
    )
    validation = make_env(args.env, **env_kwargs)
    try:
        model = RecurrentPPO(
            Policy, env, n_steps=128, batch_size=256, n_epochs=4, ent_coef=0.01,
            device=args.device, seed=args.seed,
            policy_kwargs={
                "lstm_hidden_size": hidden_size,
                "features_extractor_class": Encoder,
                "net_arch": {"pi": [64], "vf": [64]},
                "edges": edges,
            },
        )
        config = vars(args) | {
            "resolved_hidden_size": hidden_size,
            "parameters": sum(p.numel() for p in model.policy.parameters()),
            "validation_first_seed": args.validation_seed_start,
        }
        (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2))
        metrics = Metrics(
            validation, args.output, args.episodes, args.eval_every, args.validation_seed_start,
            args.save_at,
        )
        model.learn(total_timesteps=args.steps, callback=metrics)
        model.save(args.output / "policy")
        rows = json.loads((args.output / f"validation-{metrics.last_step}.json").read_text())
        if not args.skip_demo:
            save_demo(args.env, args.output, rows, **env_kwargs)
    finally:
        validation.close()
        env.close()


def environment_kwargs(args):
    return {key: value for key, value in (("size", args.grid_size), ("max_steps", args.max_steps))
            if value is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("random", "train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--env", default=DEFAULT_ENV)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--episodes", type=int, default=32)
        command.add_argument("--grid-size", type=int)
        command.add_argument("--max-steps", type=int)
        command.add_argument("--skip-demo", action="store_true")
    training = commands.choices["train"]
    training.add_argument("--agent", choices=("gru", "fly", "rewire"), default="gru")
    training.add_argument("--graph", type=Path)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--steps", type=int, default=65536)
    training.add_argument("--eval-every", type=int, default=8192)
    training.add_argument("--validation-seed-start", type=int, default=VALIDATION_START)
    training.add_argument("--save-at", type=int, action="append", default=[])
    training.add_argument("--hidden-size", type=int)
    training.add_argument("--device", default="cpu")
    for bonus in ("novelty", "key-bonus", "door-bonus"):
        training.add_argument(f"--{bonus}", type=float, default=0.0)
    evaluation = commands.choices["evaluate"]
    evaluation.add_argument("--policy", required=True, type=Path)
    evaluation.add_argument("--sample", action="store_true")
    evaluation.add_argument("--action-seed", type=int, default=0)
    evaluation.add_argument("--seed-start", type=int, default=VALIDATION_START)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
        return
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    model = None
    seed_start = VALIDATION_START
    deterministic = True
    if args.command == "evaluate":
        torch.set_num_threads(1)
        model = RecurrentPPO.load(args.policy, device="cpu")
        torch.manual_seed(args.action_seed)
        seed_start = args.seed_start
        deterministic = not args.sample
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    env_kwargs = environment_kwargs(args)
    env = make_env(args.env, **env_kwargs)
    try:
        rows = validate(env, args.episodes, model, seed_start, deterministic)
        (args.output / "episodes.json").write_text(json.dumps(rows, indent=2))
        print({name: sum(row[name] for row in rows) for name in MILESTONES})
        if not args.skip_demo:
            save_demo(args.env, args.output, rows, **env_kwargs)
    finally:
        env.close()


if __name__ == "__main__":
    main()
