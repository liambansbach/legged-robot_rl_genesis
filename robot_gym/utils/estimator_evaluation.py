"""Nominal command tracking and matched estimator replay for canonical legged tasks."""

import copy
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from robot_gym.utils.diagnostics import sha256, write_json
from robot_gym.utils.helpers import set_seed
from robot_gym.utils.replay import configure_nominal
from robot_gym.utils.task_registry import task_registry
from robot_gym.utils.velocity_estimator import enabled, inference_policy, selected_velocity_source


def command_sequence(ranges):
    """Stand, then half of each nonzero signed limit in body x, y and yaw."""
    commands = [(0., 0., 0.)]
    for axis, name in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_yaw")):
        for limit in getattr(ranges, name):
            if limit:
                command = [0., 0., 0.]
                command[axis] = float(limit) / 2
                commands.append(tuple(command))
    return [*commands, (0., 0., 0.)]


def collect(env, runner, source, commands, path, max_steps):
    """Record pre-action estimator samples and the corresponding pre-reset outcomes."""
    env.set_fixed_command(commands[0])
    env.reset()
    policy = inference_policy(runner, env, source)
    hold = max(1, round(.5 / env.dt))
    samples = {"tracking_error": [], "actions": []}
    estimator = enabled(env.cfg)
    if estimator:
        samples.update({k: [] for k in ("histories", "reset", "reset_frames", "estimate_error")})
    fallen = False
    with torch.inference_mode():
        for tick in range(min(max_steps, hold * len(commands))):
            if tick % hold == 0:
                env.set_fixed_command(commands[tick // hold])
            obs = env.get_observations()
            actions = policy(obs)
            if estimator:
                history = obs["estimator_history"]
                samples["histories"].append(history.clone())
                samples["reset"].append(env.sensor_history.age <= 1)
                samples["reset_frames"].append(env.sensor_history.initial_frame.clone())
                estimate = env.estimated_velocity if source == "estimated" else runner.alg.estimator(history)
                samples["estimate_error"].append(estimate - obs["velocity_target"])
            env.step(actions)
            state = env.transition_state
            actual = torch.cat((state["base_lin_vel"][:, :2], state["base_ang_vel"][:, 2:3]), dim=1)
            samples["tracking_error"].append(actual - state["commands"][:, :3])
            samples["actions"].append(state["actions"])
            if state["reset_buf"].any():
                fallen = bool(state["fallen"].any())
                break
    arrays = {name: torch.stack(rows).cpu().numpy() for name, rows in samples.items()}
    bounds = env.action_limits.cpu().numpy() if hasattr(env, "action_limits") else env.cfg.normalization.clip_actions
    result = dict(samples=len(arrays["actions"]), fallen=fallen,
                  tracking_rmse_vx_vy_yaw=np.sqrt(np.mean(arrays["tracking_error"] ** 2, axis=(0, 1))).tolist(),
                  saturation_fraction=float((np.abs(arrays["actions"]) >= bounds - 1e-6).mean()))
    if estimator:
        history = arrays["histories"]
        arrays["histories"] = history.reshape(-1, *history.shape[2:])
        result["estimator_rmse_m_s"] = np.sqrt(np.mean(arrays["estimate_error"] ** 2, axis=(0, 1))).tolist()
    np.savez_compressed(path, **arrays)
    return result


def evaluate(args):
    """Replay the saved policy through stand and signed single-axis commands."""
    cfg, training, checkpoint = task_registry.resolve_replay(args)
    if args.estimator_screen and not enabled(cfg):
        raise ValueError("An estimator comparison requires a full actor+estimator checkpoint")
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Refusing to overwrite evaluation: {out}")
    commands = command_sequence(cfg.commands.ranges)
    configure_nominal(cfg, args)
    cfg.env.capture_transitions = cfg.env.play_mode = True
    cfg.env.num_envs = 1
    out.mkdir(parents=True, exist_ok=True)
    try:
        env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
        runner, _ = task_registry.make_alg_runner(env, args=args, train_cfg=training, save_config=False)
        sources = [selected_velocity_source(cfg, args.velocity_source)]
        if args.estimator_screen:
            sources = ["truth", "estimated"]
            candidate = copy.deepcopy(runner.alg.actor.state_dict())
            if args.comparison_checkpoint:
                parent = torch.load(args.comparison_checkpoint, map_location=env.device, weights_only=False)
                runner.alg.actor.load_state_dict(parent["actor_state_dict"])
            elif runner.alg.stage_counts.get("finetune_updates"):
                raise ValueError("Supply the parent --comparison_checkpoint for a fine-tuned actor")
        elif args.comparison_checkpoint:
            raise ValueError("--comparison_checkpoint requires --estimator_screen")
        definition = dict(task=args.task, commands=commands, policy_dt=env.dt, hold_ticks=max(1, round(.5/env.dt)),
                          seed=cfg.seed, checkpoint_sha256=sha256(checkpoint),
                          action_bound=env.action_limits.tolist() if hasattr(env, "action_limits") else cfg.normalization.clip_actions,
                          source_config=args.resolved_config_path, source_config_sha256=sha256(args.resolved_config_path))
        if args.comparison_checkpoint:
            definition["parent_checkpoint_sha256"] = sha256(args.comparison_checkpoint)
        results = {}
        for source in sources:
            set_seed(cfg.seed)
            if args.estimator_screen and source == "estimated":
                runner.alg.actor.load_state_dict(candidate)
            results[source] = collect(env, runner, source, commands, out / f"nominal_{source}.npz", args.steps)
        report = dict(definition=definition, comparisons=results,
                      qualification="Nominal command tracking through the first episode.")
        write_json(out / "metrics.json", report)
        return report
    finally:
        gs.destroy()
        from robot_gym.envs.base.base_task import BaseTask
        BaseTask._gs_initialized = False
