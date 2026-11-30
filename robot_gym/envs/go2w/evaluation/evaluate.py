"""Go2-W command tracking, recovery and disturbance evaluation."""

import json
from pathlib import Path
from time import perf_counter

PROCESS_STARTED = perf_counter()

import numpy as np
import torch
import genesis as gs
from genesis.utils.geom import inv_quat, transform_by_quat
from robot_gym.envs import task_registry
from robot_gym.utils.helpers import class_to_dict
from robot_gym import ROBOT_GYM_ROOT_DIR
from .diagnostics import PhysicsDiagnostics, loaded_properties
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


def wheel_mobility_metrics(contacts, wheel_link_height, contact_height):
    """Contact transitions and nominal-height proxy for an explicitly selected window."""
    result = {
        "airborne_wheel_clearance_above_nominal_m": None,
        "airborne_wheel_samples": 0,
        "wheel_contact_transition_count_mean_per_environment": None,
        "clearance_definition": "max(0, wheel_link_z - nominal contact height) when contact flag is false; nominal-height proxy, not tilted-cylinder ground gap; false flags can mean unloading",
    }
    if contacts.shape[1] == 0:
        return result
    clearance = np.maximum(0, wheel_link_height - contact_height)[~contacts]
    result["airborne_wheel_samples"] = int(clearance.size)
    if clearance.size:
        result["airborne_wheel_clearance_above_nominal_m"] = {
            "mean": float(clearance.mean()),
            "p90": float(np.percentile(clearance, 90)),
            "maximum": float(clearance.max()),
        }
    result["wheel_contact_transition_count_mean_per_environment"] = (
        (contacts[1:] != contacts[:-1]).sum(axis=0).mean(axis=0).tolist()
    )
    return result


def lateral_metrics(data, detail, dt, contact_height, initial_world_y=None):
    """Full-case lateral diagnostics from raw traces; exclude any environment that fell.

    Clearance is wheel-link height above the nominal contact height, conditioned
    on the force-based contact flag being false. It is a nominal-height proxy,
    not the ground gap of a tilted cylinder; unloading alone can clear the flag.
    """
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
            detail["wheel_link_height"][:, survivors],
            contact_height,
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
        "any_wheel_airborne_fraction": float((ncontacts < 4).mean()),
        "legacy_wheel_sample_false_fraction": float((~contacts).mean()),
        "legacy_any_wheel_false_fraction": float((~contacts).any(axis=2).mean()),
        "wheel_action_mean": actions.mean(axis=(0, 1)).tolist(),
        "wheel_velocity_mean": wheels.mean(axis=(0, 1)).tolist(),
        # Positive difference produces positive yaw for the common +Y wheel axes.
        "right_minus_left_wheel_speed": float(
            (wheels[:, :, [1, 3]] - wheels[:, :, [0, 2]]).mean()
        ),
        "leg_velocity_rms": float(np.sqrt(post[:, :, 15].mean())),
    }
    return result


def use_physics_diagnostics(args):
    if args.eval_mode == "recovery_screen":
        return False
    if args.eval_mode == "sensor_sustained":
        return False  # Attach the existing recorder only to informative cases.
    if args.eval_mode == "transfer_screen":
        return args.diagnostic_trace
    if args.eval_mode in ("precision_screen", "precision_dr"):
        return False
    if args.eval_mode == "closed_loop":
        return args.diagnostic_trace
    return True


def validate_velocity_mode(cfg, args):
    """Reject actor-slot interventions that have no defined history intervention."""
    from robot_gym.utils.velocity_estimator import selected_velocity_source
    source = selected_velocity_source(cfg, getattr(args, "velocity_source", None))
    if source == "estimated" and args.eval_mode == "sensor_sustained":
        raise ValueError("sensor_sustained phase counterfactuals require actor-only truth input; "
                         "use transfer_screen or --estimator_screen for estimated inference")
    return source


def evaluate(args):
    if args.task != "go2w":
        raise ValueError("The Go2-W command suite requires --task go2w. For another task use --estimator_screen.")
    if args.eval_mode == "source_yaw":
        from .source_yaw import evaluate_source_yaw
        return evaluate_source_yaw(args)
    if args.steps < 2:
        raise ValueError("--steps must be at least 2")
    phase_offset = getattr(args, "eval_phase_offset", 0.)
    if not np.isfinite(phase_offset) or not 0 <= phase_offset < 1 or (phase_offset and args.eval_mode != "sensor_sustained"):
        raise ValueError("Phase offset must be in [0,1) and is only supported by sensor_sustained")
    rolling_phase_zero = getattr(args, "eval_rolling_phase_zero", False)
    if rolling_phase_zero and (args.eval_mode != "sensor_sustained" or phase_offset or args.transfer_cases):
        raise ValueError("Rolling phase diagnostic requires sensor_sustained, default phase, and its bounded case set")
    phase_transition = getattr(args, "eval_phase_transition", False)
    if phase_transition and (args.eval_mode != "sensor_sustained" or rolling_phase_zero or args.transfer_cases):
        raise ValueError("Phase transition requires sensor_sustained and its bounded case set")
    noise_pushes = getattr(args, "eval_noise_pushes", False)
    trace_cases = getattr(args, "diagnostic_trace_cases", None)
    if trace_cases and (args.eval_mode != "sensor_sustained" or not args.diagnostic_trace):
        raise ValueError("Case-specific substep capture requires sensor_sustained --diagnostic_trace")
    if trace_cases:
        from .diagnostic_bank import sensor_schedule
        if not set(trace_cases) <= set(args.transfer_cases or sensor_schedule()):
            raise ValueError("Substep capture cases must belong to the selected panel")
    if noise_pushes and args.eval_mode != "precision_dr":
        raise ValueError("Saved noise/push stress settings require precision_dr")
    cfg, train_cfg, checkpoint = task_registry.resolve_replay(args)
    velocity_source = validate_velocity_mode(cfg, args)
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Refusing to overwrite evaluation evidence: {out}")
    original_cfg = class_to_dict(cfg)
    reference = {"saved_config": args.resolved_config_path, "sha256": sha256(args.resolved_config_path)}
    if args.eval_mode == "recovery_screen":
        from .recovery import configure_screen
        configure_screen(cfg, args)
    else:
        cfg.env.num_envs = (
            args.num_envs or {"nominal": 1, "sustained": 1, "sensor_sustained": 1, "closed_loop": 1, "precision_screen": 1, "precision_dr": 8, "transfer_screen": 1, "bank": 32, "equilibrium": 3}[args.eval_mode]
        )
    cfg.env.episode_length_s = max(
        20.0, 4 * args.steps * cfg.sim.dt * cfg.control.decimation
    )
    cfg.env.capture_transitions = True
    if args.eval_mode == "nominal":
        # The nominal trace includes loaded_wheels and wheel_reposition_velocity_body.
        cfg.env.capture_closed_loop = cfg.env.capture_precision = True
    from robot_gym.utils.replay import configure_nominal
    configure_nominal(cfg, args)
    if noise_pushes:
        cfg.noise.add_noise = original_cfg["noise"]["add_noise"]
        cfg.domain_rand.push_robots = original_cfg["domain_rand"]["push_robots"]
    if args.eval_mode in ("precision_screen", "precision_dr", "transfer_screen", "sensor_sustained"):
        expected = 8 if args.eval_mode == "precision_dr" else 1
        if cfg.env.num_envs != expected or args.seed != 1:
            raise ValueError("Precision checks require explicit seed 1 and the matching batch")
        cfg.env.episode_length_s = 30.0
        if args.eval_mode == "sensor_sustained":
            cfg.env.episode_length_s = max(60., args.episode_length_s or 60.)
        cfg.env.capture_closed_loop = cfg.env.capture_precision = True
        if args.eval_mode == "precision_dr":
            cfg.domain_rand.action_delay_steps_range = [0, 2]
            cfg.sim.batch_links_info = cfg.sim.batch_dofs_info = True
        from .diagnostic_bank import precision_schedule, sensor_schedule, transfer_schedule
        schedule = (sensor_schedule() if args.eval_mode == "sensor_sustained" else transfer_schedule() if args.eval_mode == "transfer_screen"
                    else precision_schedule(args.eval_mode == "precision_dr"))
        print("Isolated rolling phase diagnostic; bounded schedule will be recorded in metrics.json"
              if rolling_phase_zero else "Saved-encoding phase transition; bounded schedule will be recorded in metrics.json"
              if phase_transition else "Direct schedule: " + json.dumps(schedule), flush=True)
    elif args.eval_mode == "closed_loop":
        if cfg.env.num_envs != 1 or args.seed != 1:
            raise ValueError("Closed-loop evaluation requires one environment, explicit seed 1")
        cfg.env.episode_length_s = 30.0
        cfg.env.capture_closed_loop = True
        print("Closed-loop schedule: straight [0.5,0], left [0.5,0.1], right [0.5,-0.1]; "
              "each 2 s settle, 12 s trapezoidal path, 3 s endpoint feedback, 3 s exact zero", flush=True)
    elif args.eval_mode == "sustained":
        if cfg.env.num_envs != 1:
            raise ValueError("Sustained evaluation requires one environment")
        cfg.env.episode_length_s = 40.0
        from .diagnostic_bank import sustained_schedule
        print("Sustained schedule (seconds): " + json.dumps(sustained_schedule()), flush=True)
    elif args.eval_mode != "nominal":
        cfg.sim.batch_links_info = cfg.sim.batch_dofs_info = True
        cfg.env.episode_length_s = 60.0
    env, _ = task_registry.make_env("go2w", args=args, env_cfg=cfg)
    env.command_resampling_enabled = False
    train_cfg.runner.resume = True
    runner, train_cfg = task_registry.make_alg_runner(
        env, args=args, train_cfg=train_cfg, save_config=False
    )
    from robot_gym.utils.velocity_estimator import inference_policy
    if args.eval_mode != "recovery_screen":
        policy = inference_policy(runner, env, getattr(args, "velocity_source", None))
    elif args.velocity_source is None and cfg.velocity_estimator:
        velocity_source = ["truth", "estimated"]
    out.mkdir(parents=True, exist_ok=True)
    if use_physics_diagnostics(args):
        env.physics_diagnostics = PhysicsDiagnostics(env)
        if args.eval_mode == "transfer_screen":
            from .diagnostics import ReferenceCapture
            env.physics_diagnostics = ReferenceCapture(env)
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
    if args.eval_mode == "recovery_screen":
        from .recovery import evaluate_recovery
        try:
            evaluate_recovery(env, runner, args, out)
        finally:
            gs.destroy()
        return
    if args.eval_mode in ("closed_loop", "precision_screen", "precision_dr", "transfer_screen", "sensor_sustained"):
        from .diagnostic_bank import evaluate_closed_loop, evaluate_precision

        startup = perf_counter() - PROCESS_STARTED
        report = (evaluate_closed_loop(env, policy, out) if args.eval_mode == "closed_loop"
                  else evaluate_precision(env, policy, out, args.eval_mode == "precision_dr",
                                          transfer=args.eval_mode in ("transfer_screen", "sensor_sustained"),
                                          case_names=getattr(args, "transfer_cases", None),
                                          sensor=args.eval_mode == "sensor_sustained",
                                          high_rate=args.diagnostic_trace, phase_offset=phase_offset,
                                          high_rate_cases=trace_cases,
                                          rolling_phase_zero=rolling_phase_zero, phase_transition=phase_transition))
        shutdown = perf_counter()
        report["velocity_source"] = velocity_source
        gs.destroy()
        report["wall_clock_s"].update(startup=startup, shutdown=perf_counter() - shutdown,
                                      total=perf_counter() - PROCESS_STARTED)
        report["timing_scope"] = "perf_counter from evaluator module imports through shutdown; final JSON write excluded"
        # Include the summary's own size without pretending the write is free.
        for _ in range(3):
            write_json(out / "metrics.json", report)
            report["output_bytes"] = {p.name: p.stat().st_size for p in out.iterdir() if p.is_file()}
        write_json(out / "metrics.json", report)
        print(args.eval_mode + " complete: " + json.dumps(report["wall_clock_s"]), flush=True)
        return
    if args.eval_mode == "sustained":
        from .diagnostic_bank import evaluate_sustained

        evaluate_sustained(env, policy, out)
        gs.destroy()
        return
    if args.eval_mode != "nominal":
        from .diagnostic_bank import evaluate_bank

        evaluate_bank(env, policy, args, out)
        gs.destroy()
        return
    report = {
        "velocity_source": velocity_source,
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
                    "wheel_link_height",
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
                    "wheel_link_height": state["foot_pos"][:, :, 2],
                    "base_rpy": state["rpy"],
                }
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
                    "legacy_force_support",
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
                        (state["actions"][:, wheels].abs() >= 0.99)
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
            from .diagnostic_bank import summarize

            metrics["physics_diagnostics_per_environment"] = summarize(
                detail,
                data[:, 0, :3],
                data[:, :, 9].astype(bool),
                env.dt,
                args.steps if before != after and after == (0, 0, 0) else None,
                env.leg_action_indices,
                env.torque_limits.cpu().numpy(),
                env.default_dof_pos[0].cpu().numpy(),
                env.action_scale.cpu().numpy().reshape(-1),
            )
            if name in {"vy_-0.1", "vy_0.1", "vy_-0.25", "vy_0.25"}:
                metrics["lateral"] = lateral_metrics(
                    data, detail, env.dt, cfg.asset.contact_height, initial_world_y
                )
            if name.startswith("yaw_"):
                metrics["yaw_mobility"] = wheel_mobility_metrics(
                    detail["foot_contacts"][args.steps :, ~fallen],
                    detail["wheel_link_height"][args.steps :, ~fallen],
                    cfg.asset.contact_height,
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
    from .diagnostic_bank import evaluate_restarts

    prefix = "hold"
    report[f"{prefix}_restarts"] = evaluate_restarts(env, policy, out, prefix)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    gs.destroy()
