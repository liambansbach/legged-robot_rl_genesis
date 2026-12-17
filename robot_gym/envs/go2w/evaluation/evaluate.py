"""Go2-W command tracking, recovery and disturbance evaluation."""

import json
from pathlib import Path

import numpy as np
import torch
import genesis as gs
from genesis.utils.geom import inv_quat, transform_by_quat
from robot_gym.envs import task_registry
from robot_gym.utils.helpers import class_to_dict
from robot_gym import ROBOT_GYM_ROOT_DIR
from .diagnostics import PhysicsDiagnostics, loaded_properties, summarize
from robot_gym.utils.diagnostics import (
    config_differences,
    manifest,
    sha256,
    write_json,
)


POSE_RECOVERY_CASES = {
    "yaw_to_stop",
    "lateral_positive_to_stop",
    "lateral_negative_to_stop",
}
MIRROR_PAIRS = [
    ("yaw_-0.4", "yaw_0.4"),
    ("yaw_-1.0", "yaw_1.0"),
    ("yaw_-1.25", "yaw_1.25"),
    ("vy_-0.1", "vy_0.1"),
    ("vy_-0.25", "vy_0.25"),
    ("arc_0.5_-0.8", "arc_0.5_0.8"),
    ("arc_1.0_-1.0", "arc_1.0_1.0"),
]


def cases():
    fixed = [("stand", (0, 0, 0))]
    fixed += [(f"vx_{x}", (x, 0, 0)) for x in [0.1, 0.5, 1.0, -0.25]]
    fixed += [(f"yaw_{z}", (0, 0, z)) for z in [-1.25, -1.0, -0.4, 0.4, 1.0, 1.25]]
    fixed += [
        (f"arc_{x}_{z}", (x, 0, z))
        for x, z in [(0.5, -0.8), (0.5, 0.8), (1.0, -1.0), (1.0, 1.0), (-0.25, 0.8)]
    ]
    fixed += [(f"vy_{y}", (0, y, 0)) for y in [-0.25, -0.1, 0.1, 0.25]]
    result = [(name, cmd, cmd, False) for name, cmd in fixed]
    result += [
        ("step_forward", (0, 0, 0), (0.8, 0, 0), False),
        ("stop", (0.8, 0, 0), (0, 0, 0), False),
        ("reverse", (0.8, 0, 0), (-0.25, 0, 0), False),
        ("yaw_reverse", (0, 0, 1.0), (0, 0, -1.0), False),
        ("straight_to_arc", (0.8, 0, 0), (0.5, 0, 0.8), False),
        ("precision", (0.8, 0, 0), (0.1, 0, 0), False),
        ("push_stand", (0, 0, 0), (0, 0, 0), True),
        ("push_forward", (0.5, 0, 0), (0.5, 0, 0), True),
        ("yaw_to_stop", (0, 0, 1.0), (0, 0, 0), False),
        ("lateral_positive_to_stop", (0, 0.25, 0), (0, 0, 0), False),
        ("lateral_negative_to_stop", (0, -0.25, 0), (0, 0, 0), False),
    ]
    return result


def mirror_pair_summary(tests):
    """Component-wise mismatch in final-window [vx, vy, yaw]; keep physical units."""
    result = {}
    for minus, plus in MIRROR_PAIRS:
        a = tests[minus]["diagnostics"]["final_window"]
        b = tests[plus]["diagnostics"]["final_window"]
        mismatch = (
            None
            if a is None or b is None
            else dict(
                zip(
                    ("vx_m_s", "vy_m_s", "yaw_rad_s"),
                    np.abs(
                        np.asarray(a["mean_velocity"])
                        - np.asarray(b["mean_velocity"]) * [1, -1, -1]
                    ).tolist(),
                )
            )
        )
        result[f"{minus} / {plus}"] = {
            "minus_mean_velocity": None if a is None else a["mean_velocity"],
            "mirrored_plus_mean_velocity": None
            if b is None
            else (np.asarray(b["mean_velocity"]) * [1, -1, -1]).tolist(),
            "absolute_mirror_mismatch": mismatch,
        }
    return result


def pose_recovery_metrics(
    data, detail, stand_reference, hip_indices, dt, transition_step
):
    """Return to stand's final-window RMS + 0.05 rad, held through the end for >=0.25 s.

    Reference and recovery are per environment. Null means fallen, no valid stand
    reference, or not recovered within the recorded horizon; this is not a reward.
    """
    survivors = ~(data[:, :, 9] > 0).any(axis=0) & stand_reference["survivors"]
    error = detail["leg_position_error"][transition_step:]
    leg = np.sqrt((error**2).mean(axis=2))
    hip = np.sqrt((error[:, :, hip_indices] ** 2).mean(axis=2))
    leg_limit = stand_reference["leg_rms"] + 0.05
    hip_limit = stand_reference["hip_rms"] + 0.05
    inside = (leg <= leg_limit) & (hip <= hip_limit)
    times = []
    for i, valid in enumerate(survivors):
        outside = np.flatnonzero(~inside[:, i])
        start = int(outside[-1] + 1) if len(outside) else 0
        recovered = valid and len(inside) - start >= max(1, int(np.ceil(0.25 / dt)))
        times.append(float((start + 1) * dt) if recovered else None)
    return {
        "reference": "Per-environment final min(1 s, stand duration) RMS error from nominal",
        "tolerance_rad": 0.05,
        "minimum_hold_s": 0.25,
        "leg_rms_threshold_rad": leg_limit.tolist(),
        "hip_rms_threshold_rad": hip_limit.tolist(),
        "eligible_environments": int(survivors.sum()),
        "time_s_per_environment": times,
        "recovered_fraction": sum(t is not None for t in times) / int(survivors.sum())
        if survivors.any()
        else None,
    }


def wheel_mobility_metrics(contacts, wheel_clearance, legacy_nominal_gap=None):
    """Contact transitions and measured cylinder gap for unloaded wheel samples."""
    result = {
        "unloaded_wheel_clearance_m": None,
        "unloaded_wheel_samples": 0,
        "wheel_contact_transition_count_mean_per_environment": None,
        "clearance_definition": "Positive normal gap of the oriented wheel cylinder to the local terrain face when the configured contact flag is false",
    }
    if legacy_nominal_gap is not None:
        # Retain the published pre-v6 comparison under its original field name.
        proxy = np.maximum(0, legacy_nominal_gap[~contacts])
        result.update(
            airborne_wheel_samples=int(proxy.size),
            airborne_wheel_clearance_above_nominal_m=(dict(mean=float(proxy.mean()),
                p90=float(np.percentile(proxy, 90)), maximum=float(proxy.max())) if proxy.size else None),
            legacy_clearance_definition="World wheel-link Z minus nominal flat-ground contact height, clipped at zero",
        )
    if contacts.shape[1] == 0:
        return result
    clearance = np.maximum(0, wheel_clearance[~contacts])
    result["unloaded_wheel_samples"] = int(clearance.size)
    if clearance.size:
        result["unloaded_wheel_clearance_m"] = {
            "mean": float(clearance.mean()),
            "p90": float(np.percentile(clearance, 90)),
            "maximum": float(clearance.max()),
        }
    result["wheel_contact_transition_count_mean_per_environment"] = (
        (contacts[1:] != contacts[:-1]).sum(axis=0).mean(axis=0).tolist()
    )
    return result


def lateral_metrics(data, detail, dt, initial_world_y=None, legacy_contact_height=None):
    """Full-case lateral diagnostics from surviving environments' raw traces."""
    survivors = ~(data[:, :, 9] > 0).any(axis=0)
    n = max(1, round(1.0 / dt))
    windows = {
        "first_second": slice(0, n),
        "second_second": slice(n, 2 * n),
        "final_second": slice(-n, None),
    }
    result = {
        "surviving_environments": int(survivors.sum()),
        "mean_vy_m_s": {},
        "window_duration_s": {},
        "displacement_start_s": 0.0 if initial_world_y is not None else dt,
        "displacement_end_s": len(data) * dt,
        "total_lateral_displacement_world_y_m": None,
    }
    result.update(
        wheel_mobility_metrics(
            detail["foot_contacts"][:, survivors],
            detail["wheel_clearance"][:, survivors],
            None if legacy_contact_height is None else detail["wheel_link_height"][:, survivors] - legacy_contact_height,
        )
    )
    for name, window in windows.items():
        velocity = data[window, survivors, 4]
        result["window_duration_s"][name] = len(velocity) * dt
        result["mean_vy_m_s"][name] = float(velocity.mean()) if velocity.size else None
    if not survivors.any():
        return result
    start_y = data[0, :, 17] if initial_world_y is None else initial_world_y
    result["total_lateral_displacement_world_y_m"] = float(
        (data[-1, survivors, 17] - start_y[survivors]).mean()
    )
    return result


def response_metrics(velocity, target, dt, start):
    """10–90% rise and 63.2% crossing are descriptive, not a fitted dynamics model."""
    result = {}
    for i, axis in enumerate(["vx", "vy", "yaw"]):
        delta = target[i] - start[i]
        if abs(delta) < 0.05:
            continue
        progress = (velocity[:, i] - start[i]) / delta

        def crossing(threshold):
            ids = np.flatnonzero(progress >= threshold)
            return float((ids[0] + 1) * dt) if len(ids) else None

        t10, t90 = crossing(0.1), crossing(0.9)
        tol = max(0.03, 0.1 * abs(delta))
        outside = np.flatnonzero(abs(velocity[:, i] - target[i]) > tol)
        settle = int(outside[-1] + 1) if len(outside) else 0
        result[axis] = {
            "rise_time_10_90_s": None if t10 is None or t90 is None else t90 - t10,
            "settling_time_s": float(settle * dt)
            if settle < len(velocity) - int(0.25 / dt)
            else None,
            "response_63_percent_s": crossing(0.632),
            "overshoot": float(max(0, progress.max() - 1) * abs(delta)),
        }
    return result


def swing_events(normal_load, clearance, position_body, dt, *, reload_n=10.):
    """One limb/window: unload <=6 N, reload above reload_n; >=2 mm identifies geometric lift.

    Hysteresis is analysis only. Boundary intervals remain censored. Displacement
    spans the last loaded sample to reloading; low-clearance unloading is retained.
    """
    events = []
    loaded = bool(normal_load[0] > 8)
    start = None if loaded else 0
    for i in range(1, len(normal_load) + 1):
        at_end = i == len(normal_load)
        if loaded:
            if not at_end and normal_load[i] <= 6:
                start, loaded = i, False
        elif at_end or normal_load[i] > reload_n:
            peak = float(np.max(clearance[start:i]))
            stop = min(i, len(normal_load) - 1)
            events.append({
                "start_index": start, "end_index": i,
                "left_censored": start == 0, "right_censored": at_end,
                "completed": start != 0 and not at_end,
                "duration_s": (i - start) * dt, "peak_clearance_m": peak,
                "geometric_lift": peak >= 0.002,
                "horizontal_displacement_body_m": float(np.linalg.norm(
                    position_body[stop, :2] - position_body[max(0, start - 1), :2])),
            })
            start, loaded = None, True
    return events


def velocity_window_metrics(velocity_body, target):
    """All six body axes; command error is defined for vx, vy and yaw only."""
    return {
        "mean_six_axes": velocity_body.mean(axis=0).tolist(),
        "std_six_axes": velocity_body.std(axis=0).tolist(),
        "rmse_vx_vy_yaw": np.sqrt(((velocity_body[:, [0, 1, 5]] - target) ** 2).mean(axis=0)).tolist(),
    }


def diagnostic_metrics(
    data, detail, target, dt, transition_step, height_target, hip_indices
):
    """Use a fixed final one-second window, and exclude environments that fell in this case."""
    survivors = ~(data[:, :, 9] > 0).any(axis=0)
    window = min(len(data) - transition_step, max(1, round(1.0 / dt)))
    result = {
        "final_window_s": window * dt,
        "surviving_environments": int(survivors.sum()),
    }
    if not survivors.any():
        return {**result, "final_window": None, "post_transition": None}
    final = data[-window:, survivors]
    post = data[transition_step:, survivors]
    leg_error = detail["leg_position_error"][transition_step:, survivors]
    hips = leg_error[:, :, hip_indices]
    contacts = detail["foot_contacts"][transition_step:, survivors]
    ncontacts = contacts.sum(axis=2)
    wheels = detail["wheel_velocities"][transition_step:, survivors]
    actions = detail["wheel_actions"][transition_step:, survivors]
    y = detail["foot_positions_body"][transition_step:, survivors, :, 1]
    result["final_window"] = {
        "mean_velocity": final[:, :, 3:6].mean(axis=(0, 1)).tolist(),
        "velocity_rmse": np.sqrt(
            ((final[:, :, 3:6] - target) ** 2).mean(axis=(0, 1))
        ).tolist(),
        "velocity_std": final[:, :, 3:6].std(axis=(0, 1)).tolist(),
        "last_velocity": final[-1, :, 3:6].mean(axis=0).tolist(),
        "mean_base_height": float(final[:, :, 8].mean()),
        "mean_base_height_error": float(final[:, :, 8].mean() - height_target),
    }
    result["post_transition"] = {
        "leg_position_error_rms": float(np.sqrt((leg_error**2).mean())),
        "hip_abduction_error_rms": float(np.sqrt((hips**2).mean())),
        "hip_abduction_error_max_abs": float(np.abs(hips).max()),
        "wheel_lateral_positions_body_mean": y.mean(axis=(0, 1)).tolist(),
        "left_wheel_lateral_position_mean": float(y[:, :, [0, 2]].mean()),
        "right_wheel_lateral_position_mean": float(y[:, :, [1, 3]].mean()),
        "stance_width_mean": float((y[:, :, [0, 2]] - y[:, :, [1, 3]]).mean()),
        "wheel_contact_fraction": contacts.mean(axis=(0, 1)).tolist(),
        "simultaneous_contacts_count": {
            str(k): int((ncontacts == k).sum()) for k in range(5)
        },
        "simultaneous_contacts_fraction": {
            str(k): float((ncontacts == k).mean()) for k in range(5)
        },
        "any_wheel_unloaded_fraction": float((ncontacts < 4).mean()),
        "unloaded_wheel_sample_fraction": float((~contacts).mean()),
        "wheel_action_mean": actions.mean(axis=(0, 1)).tolist(),
        "wheel_velocity_mean": wheels.mean(axis=(0, 1)).tolist(),
        # Positive difference produces positive yaw for the common +Y wheel axes.
        "right_minus_left_wheel_speed": float(
            (wheels[:, :, [1, 3]] - wheels[:, :, [0, 2]]).mean()
        ),
        "leg_velocity_rms": float(np.sqrt(post[:, :, 15].mean())),
    }
    return result


def rollout_sequence(env, policy, schedule):
    """Capture every pre-reset transition of the nominal restart schedule."""
    history, dones, commands, phases = {}, [], [], []
    start = 0
    with torch.no_grad():
        for command, seconds in schedule:
            count = round(seconds / env.dt)
            phase = {"command": command, "start": start, "steps": count, "recorded_steps": 0}
            start += count
            phases.append(phase)
            for _ in range(count):
                env.set_commands(command)
                env.compute_observations()
                _, _, done, _ = env.step(policy(env.get_observations()))
                for key, value in env.transition_state.items():
                    history.setdefault(key, []).append(value.clone())
                dones.append(done.clone())
                commands.append(command)
                phase["recorded_steps"] += 1
            phase["censored"] = False
    data = {key: torch.stack(values).cpu().numpy() for key, values in history.items()}
    data["done"] = torch.stack(dones).cpu().numpy()
    data["command_stream"] = np.asarray(commands)
    return data, phases


def evaluate_restarts(env, policy, out, prefix="hold"):
    """Two fixed restart traces using the same policy, step and reset paths."""
    report = {}
    old_timeout = env.max_episode_length
    env.max_episode_length = max(old_timeout, round(25 / env.dt))
    try:
        with torch.no_grad():
            for name, positive, negative in (
                (f"{prefix}_restart_vx", (0.1, 0, 0), (-0.1, 0, 0)),
                (f"{prefix}_restart_yaw", (0, 0, 0.4), (0, 0, -0.4)),
            ):
                env.reset()
                schedule = [(command, 6 if command == (0, 0, 0) else 3)
                            for command in ((0, 0, 0), positive, (0, 0, 0), negative, (0, 0, 0))]
                data, phases = rollout_sequence(env, policy, schedule)
                np.savez_compressed(
                    out / f"{name}.npz", **data, dt=env.dt,
                )
                report[name] = {
                    "phases": phases,
                    "episode_timeout_s": env.max_episode_length * env.dt,
                    "fall_count": int(data["done"].sum()),
                    "nonwheel_contact_steps": int((data["nonfoot_contact_count"] > 0).sum()),
                    "trace": f"{name}.npz",
                }
                print(f"{name}: {report[name]}", flush=True)
    finally:
        env.max_episode_length = old_timeout
    return report


def evaluate(args):
    from robot_gym.utils.velocity_estimator import inference_policy, selected_velocity_source
    if args.steps < 2:
        raise ValueError("--steps must be at least 2")
    screen = args.eval_mode in ("recovery_screen", "rolling_transitions")
    if args.screen_physics != "saved" and not screen:
        raise ValueError("--screen_physics current requires recovery_screen or rolling_transitions")
    if (args.screen_actuation != "saved" or args.screen_sensor_stress) and not screen:
        raise ValueError("Motor and sensor screen settings require recovery_screen or rolling_transitions")
    cfg, train_cfg, checkpoint = task_registry.resolve_replay(args)
    velocity_source = selected_velocity_source(cfg, args.velocity_source)
    actors = None
    if args.comparison_checkpoint:
        if not screen or args.velocity_source != "truth":
            raise ValueError("Paired screens require recovery_screen or rolling_transitions and --velocity_source truth")
        from .diagnostics import comparison_actor
        actors = {}
        for label, path in (("truth", checkpoint), ("comparison_truth", args.comparison_checkpoint)):
            actors[label] = comparison_actor(path, cfg)
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Refusing to overwrite evaluation evidence: {out}")
    original_cfg = class_to_dict(cfg)
    reference = {"saved_config": args.resolved_config_path, "sha256": sha256(args.resolved_config_path)}
    if screen:
        from .recovery import configure_screen
        configure_screen(cfg, args)
    else:
        cfg.env.num_envs = args.num_envs or 1
    cfg.env.episode_length_s = max(
        20.0, 4 * args.steps * cfg.sim.dt * cfg.control.decimation
    )
    cfg.env.capture_transitions = True
    if args.eval_mode == "nominal":
        # The nominal trace includes loaded_wheels and wheel_reposition_velocity_body.
        cfg.env.capture_closed_loop = cfg.env.capture_precision = True
    from robot_gym.utils.replay import configure_nominal
    configure_nominal(cfg, args)
    if screen:
        cfg.sim.batch_links_info = cfg.sim.batch_dofs_info = True
        cfg.env.episode_length_s = 60.
        if args.screen_sensor_stress:
            if not cfg.velocity_estimator:
                raise ValueError("--screen_sensor_stress requires a saved actor/estimator pair")
            cfg.noise.add_noise = True
            cfg.velocity_estimator.update(sensor_delay_steps=1, sensor_hold_steps=2)
    env, _ = task_registry.make_env("go2w", args=args, env_cfg=cfg)
    env.command_resampling_enabled = False
    train_cfg.runner.resume = True
    runner, train_cfg = task_registry.make_alg_runner(
        env, args=args, train_cfg=train_cfg, save_config=False
    )
    if not screen:
        policy = inference_policy(runner, env, getattr(args, "velocity_source", None))
    elif args.velocity_source is None and cfg.velocity_estimator:
        velocity_source = ["truth", "estimated"]
    out.mkdir(parents=True, exist_ok=True)
    if args.eval_mode == "nominal":
        env.physics_diagnostics = PhysicsDiagnostics(env)
    cfg = env.cfg
    write_json(
        out / "manifest.json",
        manifest(
            ROBOT_GYM_ROOT_DIR,
            checkpoint,
            env.urdf_reader.robot_file_path_absolute,
            class_to_dict(cfg),
            class_to_dict(train_cfg),
            {
                "cli": vars(args),
                "velocity_source": velocity_source,
                "config_changes": config_differences(original_cfg, class_to_dict(cfg)),
            },
            reference,
        ),
    )
    write_json(out / "loaded_properties.json", loaded_properties(env))
    if screen:
        from .recovery import evaluate_recovery
        try:
            evaluate_recovery(env, runner, args, out, actors=actors)
        finally:
            gs.destroy()
        return
    report = {
        "velocity_source": velocity_source,
        "metric_schema_version": 2,
        "roll_pitch_convention": "Body roll and pitch from extrinsic xyz angles (radians)",
        "wheel_contact_definition": (
            "Sum of normal loads per wheel exceeds threshold" if cfg.config_version >= 6
            else "Any individual solver point on the wheel exceeds threshold"
        ),
        "dt": env.dt,
        "seed": args.seed if args.seed is not None else train_cfg.seed,
        "checkpoint": str(runner.checkpoint_path),
        "tests": {},
        "base_height_target": cfg.rewards.base_height_target,
        "wheel_order": cfg.asset.foot_link_names,
        "leg_joint_order": [env.joint_names[i] for i in env.leg_action_indices],
        "diagnostic_windows": "Final window: last min(1 second, post-transition duration); not an automatic stability test. Post-transition diagnostics exclude any environment that fell during the case.",
        "foot_position_reference": "Wheel link origins in body frame; contact flag uses configured force threshold, so false may mean unloaded rather than geometrically lifted.",
    }
    hip_indices = [
        env.leg_action_indices.index(i) for i in cfg.asset.hip_abduction_indices
    ]
    stand_reference = None
    with torch.no_grad():
        for name, before, after, push in cases():
            env.reset()
            env.set_commands(before)
            env.compute_observations()
            obs = env.get_observations()
            initial_world_y = env.base_pos[:, 1].cpu().numpy().copy()
            history = []
            detail_history = {
                key: []
                for key in (
                    "leg_position_error",
                    "foot_contacts",
                    "wheel_actions",
                    "wheel_velocities",
                    "foot_positions_body",
                    "base_rpy",
                )
            }
            previous_action = torch.zeros_like(env.actions)
            previous_velocity = env.dof_vel.clone()
            for step in range(2 * args.steps):
                cmd = before if step < args.steps else after
                env.set_commands(cmd)
                env.compute_observations()
                obs = env.get_observations()
                if push and step == args.steps:
                    env.push_force.zero_()
                    env.push_force[:, :, 1] = 40.0
                    env.push_steps_left[:] = round(0.15 / env.cfg.sim.dt)
                action = policy(obs)
                obs, _, done, _ = env.step(action)
                state = env.transition_state
                velocity = torch.cat(
                    [state["base_lin_vel"][:, :2], state["base_ang_vel"][:, 2:3]], dim=1
                )
                wheels = env.wheel_action_indices
                wheel_bounds = (env.action_limits[wheels] if hasattr(env, "action_limits")
                                else cfg.normalization.clip_actions)
                foot_body = transform_by_quat(
                    (state["foot_pos"] - state["base_pos"][:, None]).reshape(-1, 3),
                    inv_quat(state["base_quat"])[:, None]
                    .expand(-1, 4, -1)
                    .reshape(-1, 4),
                ).reshape(env.num_envs, 4, 3)
                detail = {
                    "leg_position_error": (state["dof_pos"] - env.default_dof_pos)[
                        :, env.leg_action_indices
                    ],
                    "foot_contacts": state["foot_contacts"],
                    "wheel_actions": state["actions"][:, wheels],
                    "wheel_velocities": state["dof_vel"][:, wheels],
                    "foot_positions_body": foot_body,
                    "base_rpy": state["rpy"],
                }
                if cfg.config_version < 6:
                    detail_history.setdefault("wheel_link_height", []).append(state["foot_pos"][..., 2])
                for key, value in detail.items():
                    detail_history[key].append(value)
                for key in (
                    "raw_actions",
                    "applied_actions",
                    "leg_position_targets",
                    "wheel_velocity_targets",
                    "control_torques",
                    "control_torques_substep_max_abs",
                    "summed_normal_ground_force",
                    "wheel_clearance",
                    "base_quat_wxyz",
                    "wheel_link_quat_wxyz",
                    "base_heading",
                    "base_position",
                    "base_clearance",
                    "dof_position",
                    "dof_velocity",
                    "base_linear_velocity_body",
                    "base_angular_velocity_body",
                ):
                    detail_history.setdefault(key, []).append(state[key])
                for key in ("loaded_wheels", "wheel_reposition_velocity_body"):
                    detail_history.setdefault(key, []).append(state[key])
                record = torch.cat(
                    [
                        state["commands"],
                        velocity,
                        state["rpy"][:, :2],
                        state["base_clearance"][:, None],
                        done[:, None].float(),
                        state["nonfoot_contact_count"][:, None],
                        (
                            state["dof_vel"][:, wheels].abs()
                            >= env.cfg.control.wheel_velocity_target_limit
                        )
                        .float()
                        .mean(dim=1, keepdim=True),
                        (state["torques"].abs() >= 0.99 * env.torque_limits)
                        .float()
                        .mean(dim=1, keepdim=True),
                        (state["actions"] - previous_action)
                        .square()
                        .mean(dim=1, keepdim=True),
                        (
                            (state["dof_vel"][:, wheels] - previous_velocity[:, wheels])
                            / env.dt
                        )
                        .square()
                        .mean(dim=1, keepdim=True),
                        state["dof_vel"][:, env.leg_action_indices]
                        .square()
                        .mean(dim=1, keepdim=True),
                        state["base_pos"][:, :2],
                        (state["actions"][:, wheels].abs() >= 0.99 * wheel_bounds)
                        .float()
                        .mean(dim=1, keepdim=True),
                    ],
                    dim=1,
                )
                history.append(record.clone())
                previous_action.copy_(state["actions"])
                previous_velocity.copy_(state["dof_vel"])
            data = torch.stack(history).cpu().numpy()
            detail = {
                key: torch.stack(values).cpu().numpy()
                for key, values in detail_history.items()
            }
            np.savez_compressed(
                out / f"{name}.npz",
                trace=data,
                dt=env.dt,
                transition_step=args.steps,
                initial_world_y=initial_world_y,
                **detail,
            )
            # Score only surviving episodes after the transition; retain every pre-reset state in raw traces.
            post = data[args.steps :]
            valid = np.broadcast_to(~(data[:, :, 9] > 0).any(axis=0), post.shape[:2])
            error = post[:, :, 3:6] - np.asarray(after)
            rmse = (
                np.sqrt(np.mean(error[valid] ** 2, axis=0)).tolist()
                if valid.any()
                else None
            )
            fallen = (data[:, :, 9] > 0).any(axis=0)
            metrics = {
                "velocity_rmse": rmse,
                "fall_fraction": float(fallen.mean()),
                "fall_count": int(data[:, :, 9].sum()),
                "roll_pitch_rms": np.sqrt(
                    np.mean(post[:, :, 6:8][valid] ** 2, axis=0)
                ).tolist()
                if valid.any()
                else None,
                "height_variance": float(np.var(post[:, :, 8][valid]))
                if valid.any()
                else None,
                "nonwheel_contact_steps": int((data[:, :, 10] > 0).sum()),
                "wheel_speed_saturation_fraction": float(post[:, :, 11].mean()),
                "torque_saturation_fraction": float(post[:, :, 12].mean()),
                "action_rate_rms": float(np.sqrt(post[:, :, 13].mean())),
                "wheel_acceleration_rms": float(np.sqrt(post[:, :, 14].mean())),
                "leg_velocity_rms": float(np.sqrt(post[:, :, 15].mean())),
                "wheel_action_saturation_fraction": float(post[:, :, 18].mean()),
                "response": response_metrics(
                    post[:, :, 3:6].mean(axis=1),
                    np.asarray(after),
                    env.dt,
                    data[args.steps - 1, :, 3:6].mean(axis=0),
                )
                if before != after and not fallen.any()
                else None,
            }
            metrics["diagnostics"] = diagnostic_metrics(
                data,
                detail,
                np.asarray(after),
                env.dt,
                args.steps,
                cfg.rewards.base_height_target,
                hip_indices,
            )
            metrics["physics_diagnostics_per_environment"] = summarize(
                detail,
                data[:, 0, :3],
                data[:, :, 9].astype(bool),
                env.dt,
                args.steps if before != after and after == (0, 0, 0) else None,
                env.leg_action_indices,
                env.torque_limits.cpu().numpy(),
                env.default_dof_pos[0].cpu().numpy(),
                (env.action_scale * getattr(env, "action_limits", cfg.normalization.clip_actions)).cpu().numpy().reshape(-1),
            )
            if name in {"vy_-0.1", "vy_0.1", "vy_-0.25", "vy_0.25"}:
                metrics["lateral"] = lateral_metrics(
                    data, detail, env.dt, initial_world_y, cfg.asset.contact_height if cfg.config_version < 6 else None
                )
            if name.startswith("yaw_"):
                metrics["yaw_mobility"] = wheel_mobility_metrics(
                    detail["foot_contacts"][args.steps :, ~fallen],
                    detail["wheel_clearance"][args.steps :, ~fallen],
                    detail["wheel_link_height"][args.steps :, ~fallen] - cfg.asset.contact_height if cfg.config_version < 6 else None,
                )
                metrics["yaw_mobility"]["window"] = (
                    "post_transition; surviving environments only"
                )
            if name == "stand":
                window = min(args.steps, max(1, round(1.0 / env.dt)))
                error = detail["leg_position_error"][-window:]
                stand_reference = {
                    "survivors": ~fallen,
                    "leg_rms": np.sqrt((error**2).mean(axis=(0, 2))),
                    "hip_rms": np.sqrt(
                        (error[:, :, hip_indices] ** 2).mean(axis=(0, 2))
                    ),
                }
            if name in POSE_RECOVERY_CASES:
                metrics["pose_recovery"] = pose_recovery_metrics(
                    data, detail, stand_reference, hip_indices, env.dt, args.steps
                )
            if name == "stop" and not fallen.any():
                speed = np.linalg.norm(post[:, :, 3:5].mean(axis=1), axis=1)
                outside = np.flatnonzero(speed > 0.05)
                stop = int(outside[-1] + 1) if len(outside) else 0
                metrics["stopping_time_s"] = (
                    float(stop * env.dt) if stop < len(speed) else None
                )
                metrics["stopping_distance_m"] = float(
                    np.linalg.norm(
                        np.diff(
                            data[
                                args.steps - 1 : args.steps + min(stop + 1, len(speed)),
                                :,
                                16:18,
                            ],
                            axis=0,
                        ),
                        axis=2,
                    )
                    .sum(axis=0)
                    .mean()
                )
            report["tests"][name] = metrics
            print(name, metrics, flush=True)
    report["mirror_pairs"] = mirror_pair_summary(report["tests"])
    print("mirror_pairs", report["mirror_pairs"], flush=True)
    report["trace_columns"] = [
        "cmd_vx",
        "cmd_vy",
        "cmd_yaw",
        "vx",
        "vy",
        "yaw_rate",
        "roll",
        "pitch",
        "height",
        "done",
        "nonwheel_contacts",
        "wheel_speed_saturation",
        "torque_saturation",
        "action_delta_squared",
        "wheel_acceleration_squared",
        "leg_velocity_squared",
        "world_x",
        "world_y",
        "wheel_action_saturation",
    ]
    prefix = "hold"
    report[f"{prefix}_restarts"] = evaluate_restarts(env, policy, out, prefix)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    gs.destroy()
