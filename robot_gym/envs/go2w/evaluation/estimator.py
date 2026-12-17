"""Bounded matched closed-loop screen, held out by whole sequence and seed.

These tolerances are proposed simulation regression screens, not hardware limits.
No environment state or target enters the inference composition.
"""

import copy
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import genesis as gs

from robot_gym.utils.diagnostics import heading_wxyz, write_json, sha256
from robot_gym.utils.helpers import set_seed
from robot_gym.utils.replay import configure_nominal
from robot_gym.utils.task_registry import task_registry
from robot_gym.utils.velocity_estimator import SensorHistory, enabled, inference_policy, deployment_policy


TOLERANCES = dict(tracking_rmse_ratio=1.15, tracking_rmse_allowance=[.03, .03, .08],
    stop_path_ratio=1.25, stop_path_allowance_m=.03, drift_allowance_m_s=.02,
    tilt_allowance_rad=.05, height_drop_allowance_m=.02, saturation_allowance=.05,
    additional_falls=0, additional_abnormal_contact_ticks=0)


def screen_observation(env, obs):
    """Keep noisy proprioception, replacing only the truth comparator's velocity."""
    if env.velocity_source != "truth" or env.cfg.config_version < 6 or "velocity_target" not in obs:
        return obs
    clean = obs.clone(recurse=False)
    clean["policy"] = obs["policy"].clone()
    clean["policy"][:, :3] = obs["velocity_target"] * env.obs_scales.lin_vel
    return clean


def lag_samples(estimated, truth, max_lag=10):
    """Coarse positive prediction lag at maximum centered correlation; null if static."""
    result = []
    for i in range(3):
        a, b = estimated[:, i], truth[:, i]
        if min(a.std(), b.std()) < .005:
            result.append(None)
            continue
        scores = [np.corrcoef(a[k:] if k else a, b[:-k] if k else b)[0, 1]
                  for k in range(min(max_lag + 1, len(a) - 1))]
        result.append(int(np.nanargmax(scores)))
    return result


def stop_metrics(data, j, first, last, dt):
    """Complete pre-reset stop window, including its incoming position/heading."""
    if 'valid' in data and not data['valid'][max(0, first-1):last, j].all():
        return dict(censored=True)
    xy = data['velocity'][first:last, j, :2]
    yaw = data['angular'][first:last, j, 2]
    tail = slice(max(first, last-round(1/dt)), last)
    tail_xy = data['velocity'][tail, j, :2]
    # The legacy buffer uses Genesis's intrinsic XYZ angles (rpy=False).
    # World heading is the projected body +X axis, not its third Euler angle.
    window = slice(max(0, first-1), last)
    if 'heading' in data:
        heading = np.unwrap(data['heading'][window, j])
    else:
        roll, pitch, yaw_angle = data['rpy'][window, j].T
        heading = np.unwrap(np.arctan2(np.cos(roll)*np.sin(yaw_angle) + np.sin(roll)*np.sin(pitch)*np.cos(yaw_angle),
                                       np.cos(pitch)*np.cos(yaw_angle)))
    position = data['position'][max(0, first-1):last, j, :2]
    inside = (np.linalg.norm(xy, axis=1) <= .02) & (abs(yaw) <= .03)
    outside = np.flatnonzero(~inside)
    start = int(outside[-1]+1) if len(outside) else 0
    result = dict(censored=False, path_m=float(np.linalg.norm(np.diff(position, axis=0), axis=1).sum()),
        heading_change_rad=float(heading[-1]-heading[0]),
        final_yaw_rate_rms_rad_s=float(np.sqrt(np.mean(data['angular'][tail, j, 2]**2))),
        final_component_drift_rms_m_s=float(np.sqrt(np.mean(tail_xy**2))),
        final_planar_speed_rms_m_s=float(np.sqrt(np.mean(np.sum(tail_xy**2, axis=1)))),
        residual_planar_speed_m_s=float(np.linalg.norm(tail_xy.mean(0))),
        settled_after_s=(start+1)*dt if len(inside)-start >= int(np.ceil(.25/dt)) else None)
    if 'wheel_speed' in data:
        speeds = data['wheel_speed'][tail, j]
        result['final_wheel_speed_rms_rad_s'] = float(np.sqrt(np.mean(speeds**2)))
        result['final_wheel_spin_fraction_gt_1rad_s'] = float((abs(speeds) > 1.).mean())
    return result


def metrics(data, dt, stop_windows=None, action_bounds=1.):
    actual = np.concatenate((data['velocity'][..., :2], data['angular'][..., 2:3]), axis=-1)
    tracking = actual - data['commands']
    stop_windows = stop_windows or [('stop', 4., 6.), ('final_stop', 10., len(actual)*dt)]
    stops = [(round(a/dt), round(b/dt)) for _, a, b in stop_windows]
    result = []
    for j in range(actual.shape[1]):
        windows = {name: stop_metrics(data, j, a, b, dt) for (name, _, _), (a, b) in zip(stop_windows, stops)}
        paths = [v.get('path_m') for v in windows.values()]
        drifts = [v.get('final_component_drift_rms_m_s') for v in windows.values()]
        valid = data.get('valid', np.ones(actual.shape[:2], dtype=bool))[:, j]
        result.append(dict(
            tracking_rmse=np.sqrt((tracking[valid, j]**2).mean(0)).tolist(),
            stop_path_m=paths, final_stop_drift_rms_m_s=drifts,
            final_stop_planar_speed_rms_m_s=[v.get('final_planar_speed_rms_m_s') for v in windows.values()],
            stop_windows=windows,
            cross_axis_rms=np.sqrt(np.mean(np.where(data['commands'][valid, j] == 0, actual[valid, j], 0.)**2, axis=0)).tolist(),
            max_tilt_rad=float(np.arccos(np.clip(np.cos(data['rpy'][valid, j, :2]).prod(axis=1), -1, 1)).max()),
            min_height_m=float(data.get('base_clearance', data['position'][..., 2])[valid, j].min()),
            saturation_fraction=float((abs(data['actions'][valid, j]) >= np.asarray(action_bounds)-1e-6).mean()),
            falls=int(data['fallen'][valid, j].sum()),
            abnormal_contact_ticks=int((data['contacts'][valid, j] > 0).sum())))
        if 'estimate' in data:
            estimate, target = data['estimate'][valid, j], data['target'][valid, j]
            e = estimate - target
            result[-1].update(estimator_bias_m_s=e.mean(0).tolist(), estimator_rmse_m_s=np.sqrt((e**2).mean(0)).tolist(),
                estimator_p95_abs_m_s=np.quantile(abs(e), .95, axis=0).tolist(), estimator_max_abs_m_s=abs(e).max(0).tolist(),
                estimator_lag_s=[None if k is None else k*dt for k in lag_samples(estimate, target)])
        if 'wheel_speed' in data:
            zero = (data['commands'][:, j] == 0).all(axis=1) & valid
            rates = np.diff(data['actions'][:, j], axis=0) / dt
            pairs = valid[1:] & valid[:-1]
            leg_slew = np.diff(data['leg_target'][:, j], axis=0)[pairs] / dt
            wheel_slew = np.diff(data['wheel_target'][:, j], axis=0)[pairs] / dt
            result[-1].update(
                zero_command_wheel_speed_rms_rad_s=float(np.sqrt(np.mean(data['wheel_speed'][zero, j]**2))),
                action_rate_rms_per_s=float(np.sqrt(np.mean(rates[pairs]**2))) if pairs.any() else None,
                leg_target_slew_rms_rad_s=float(np.sqrt(np.mean(leg_slew**2))) if pairs.any() else None,
                wheel_target_slew_rms_rad_s2=float(np.sqrt(np.mean(wheel_slew**2))) if pairs.any() else None,
                roll_pitch_rms_rad=np.sqrt(np.mean(data['rpy'][valid, j, :2]**2, axis=0)).tolist(),
                roll_pitch_rate_rms_rad_s=np.sqrt(np.mean(data['angular'][valid, j, :2]**2, axis=0)).tolist(),
                vertical_velocity_rms_m_s=float(np.sqrt(np.mean(data['velocity'][valid, j, 2]**2))))
    return result


def compare(parent, estimated):
    t = TOLERANCES
    checks = []
    for a, b in zip(parent, estimated):
        checks.append(dict(
            tracking=bool(np.all(np.array(b['tracking_rmse']) <= np.array(a['tracking_rmse'])*t['tracking_rmse_ratio'] + t['tracking_rmse_allowance'])),
            stopping=bool(np.all(np.array(b['stop_path_m'], dtype=float) <= np.array(a['stop_path_m'], dtype=float)*t['stop_path_ratio'] + t['stop_path_allowance_m'])),
            drift=bool(np.all(np.array(b['final_stop_drift_rms_m_s'], dtype=float) <= np.array(a['final_stop_drift_rms_m_s'], dtype=float) + t['drift_allowance_m_s'])),
            tilt=b['max_tilt_rad'] <= a['max_tilt_rad'] + t['tilt_allowance_rad'],
            height=b['min_height_m'] >= a['min_height_m'] - t['height_drop_allowance_m'],
            saturation=b['saturation_fraction'] <= a['saturation_fraction'] + t['saturation_allowance'],
            falls=b['falls'] <= a['falls'], contacts=b['abnormal_contact_ticks'] <= a['abnormal_contact_ticks']))
    return dict(passed=all(all(row.values()) for row in checks), per_case=checks)


def reset_trial(env, sensor_cfg, seed, same_clock=True):
    env.sensor_history = SensorHistory(env.num_envs, env.velocity_estimator_spec(), sensor_cfg, env.device)
    if env.cfg.config_version < 6:
        set_seed(seed)
    env.set_fixed_command((0., 0., 0.))
    if env.cfg.config_version >= 6:
        # The setter can acquire a measurement at the old boundary. Seed the actual reset.
        set_seed(seed)
    env.reset()
    env.compute_observations()
    fields = [env.base_pos, env.base_quat, env.dof_pos, env.dof_vel]
    if env.cfg.config_version >= 6:
        for frame in (env.obs_buf, env.sensor_history.history):
            fields.append((frame if same_clock else frame[..., :-2]).flatten(1))
    return torch.cat(fields, dim=1)


def evaluate_estimator(args):
    started = perf_counter()
    cfg, training, checkpoint = task_registry.resolve_replay(args)
    if not enabled(cfg):
        raise ValueError("The estimator screen requires a trained full actor+estimator checkpoint")
    if args.task != 'go2w':
        raise ValueError("This compact command panel is currently defined for Go2-W")
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Refusing to overwrite screen: {out}")
    out.mkdir(parents=True, exist_ok=True)
    cases = ['stand', 'forward', 'reverse', 'lateral_positive', 'lateral_negative', 'yaw_positive', 'yaw_negative', 'mixed']
    commands = [[0, 0, 0], [1., 0, 0], [-.3, 0, 0], [0, .3, 0], [0, -.3, 0], [0, 0, 1.], [0, 0, -1.], [.45, .15, -.5]]
    duration, seeds, push_time = 14., [1729, 1730], 10.4
    n = len(cases)
    declaration = dict(criteria=TOLERANCES, criteria_status="proposed simulation screening tolerances",
        cases=dict(zip(cases, commands)), sequence="0-1 stand; 1-4 ramp/start/hold; 4-6 stop; 6-8 reverse half; 8-10 original half; 10-14 stop. Commands refreshed at 10 Hz.",
        seeds=seeds, training_seed=training.seed,
        conditions=['nominal', 'saved observation noise + 20 ms sensor delay + 40 ms sample holding + 30 N stop push'],
        checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
        source_config=args.resolved_config_path, source_config_sha256=sha256(args.resolved_config_path))
    filtered = getattr(args, 'quiet_stand_filter', False)
    declaration.update(panel='pilot', quiet_stand_filter=filtered,
        stop_definitions='component RMS = sqrt(mean(v_xy**2)); planar-speed RMS = sqrt(mean(vx**2+vy**2)); final windows are last 1 s',
        settling='planar <=.02 m/s and abs(body yaw rate)<=.03 rad/s continuously to window end for >=.25 s; diagnostic only',
        noise_assumptions=('Measured quiet residual blocks, gyro session bias, encoder speed offsets and bounded moving uncertainty.'
                           if getattr(cfg.noise, 'quiet_trace', None) else 'Saved uniform sensor noise. No extra bias.'),
        push_time_s=push_time, duration_s=duration)
    if cfg.config_version >= 6:
        declaration['truth_comparator'] = 'Clean simulator body velocity with the same measured proprioception as the estimated-input policy.'
    if args.comparison_checkpoint:
        declaration['comparison_checkpoint'] = str(Path(args.comparison_checkpoint).resolve())
        declaration['comparison_checkpoint_sha256'] = sha256(args.comparison_checkpoint)
    configure_nominal(cfg, args)
    if cfg.config_version >= 12:
        declaration.update(simulated_leg_drive=dict(cfg.control.leg_drive),
                           leg_velocity_filter=cfg.velocity_estimator["leg_velocity_filter"])
    write_json(out / 'screen_definition.json', declaration)  # Before examining outcomes.
    cfg.env.num_envs, cfg.env.episode_length_s = n, 40.
    cfg.env.capture_transitions = True
    cfg.env.capture_closed_loop = True
    cfg.env.play_mode = True
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    runner, _ = task_registry.make_alg_runner(env, args=args, train_cfg=training, save_config=False)
    candidate_actor = copy.deepcopy(runner.alg.actor.state_dict())
    candidate_estimator = copy.deepcopy(runner.alg.estimator.state_dict())
    parent_actor = candidate_actor
    candidate_clock = (cfg.phase_observation_mode, cfg.phase_guidance.get('posture_gate_rad'))
    parent_clock = candidate_clock
    if args.comparison_checkpoint:
        from .diagnostics import comparison_actor
        parent = comparison_actor(args.comparison_checkpoint, cfg)
        parent_clock = parent['phase_observation_mode'], parent['posture_gate_rad']
        parent_actor = torch.load(args.comparison_checkpoint, map_location=env.device, weights_only=False)['actor_state_dict']
    elif runner.alg.stage_counts.get('finetune_updates'):
        raise ValueError("Fine-tuned screen requires --comparison_checkpoint for the immutable truth-driven parent")
    from robot_gym.utils.export import tensor_hash
    declaration['parameter_hashes'] = dict(parent_actor=tensor_hash(parent_actor),
        candidate_actor=tensor_hash(candidate_actor), candidate_estimator=tensor_hash(candidate_estimator))
    declaration['action_bound'] = (env.action_limits.tolist() if hasattr(env, "action_limits")
                                   else cfg.normalization.clip_actions)
    declaration['actor_clocks'] = dict(truth=parent_clock, estimated=candidate_clock)
    write_json(out / 'screen_definition.json', declaration)
    env.command_resampling_enabled = False
    command = torch.tensor(commands, device=env.device)
    report = dict(definition=declaration, results={}, comparisons={})
    try:
        # Real native boundary/getter/reset smoke before resetting the matched trials.
        env.set_fixed_command((0., 0., 0.))
        env.reset()
        history, phase = env.sensor_history.history.clone(), env.phase.clone()
        rng = torch.cuda.get_rng_state(env.device) if env.device.type == 'cuda' else torch.get_rng_state()
        env.compute_observations()
        env.get_observations()
        env.compute_observations()
        torch.testing.assert_close(env.sensor_history.history, history, rtol=0., atol=0.)
        torch.testing.assert_close(env.phase, phase, rtol=0., atol=0.)
        after_rng = torch.cuda.get_rng_state(env.device) if env.device.type == 'cuda' else torch.get_rng_state()
        assert torch.equal(rng, after_rng), 'Getter consumed sensor RNG'
        env.reset_idx(torch.tensor([0], device=env.device))
        torch.testing.assert_close(env.sensor_history.history[1:], history[1:], rtol=0., atol=0.)
        env._update_robot_state()
        env.compute_observations()  # Same policy tick after a selective reset.
        torch.testing.assert_close(env.sensor_history.history[1:], history[1:], rtol=0., atol=0.)
        torch.testing.assert_close(env.sensor_history.history[0], env.sensor_history.history[0, -1:].expand_as(history[0]), rtol=0., atol=0.)
        assert bool(env.sensor_history.valid.all())
        report['native_lifecycle_checks'] = 'passed: repeated getters, phase/RNG stability, selective reset and first-sample padding'
        for condition in ('nominal', 'sensor_stress'):
            sensor_cfg = copy.deepcopy(env.cfg.velocity_estimator)
            sensor_cfg.update(sensor_delay_steps=0 if condition == 'nominal' else 1,
                              sensor_hold_steps=1 if condition == 'nominal' else 2)
            env.add_noise = condition != 'nominal'
            initial_state = None
            for source, actor_state in (("truth", parent_actor), ("estimated", candidate_actor)):
                mode, thresholds = parent_clock if source == 'truth' else candidate_clock
                env.cfg.phase_observation_mode = mode
                if thresholds is not None:
                    env.cfg.phase_guidance['posture_gate_rad'] = thresholds
                runner.alg.actor.load_state_dict(actor_state)
                state_at_start = reset_trial(env, sensor_cfg, seeds[condition != 'nominal'], parent_clock == candidate_clock)
                if initial_state is None:
                    initial_state = state_at_start
                else:
                    torch.testing.assert_close(state_at_start, initial_state, rtol=0., atol=0.)
                policy = inference_policy(runner, env, source)
                data = {k: [] for k in ('histories', 'estimate', 'target', 'commands', 'velocity', 'angular',
                    'position', 'heading', 'base_clearance', 'rpy', 'actions', 'fallen', 'contacts', 'reset', 'reset_frames',
                    'wheel_speed', 'leg_target', 'wheel_target', 'valid')}
                if source == 'truth' and parent_clock != candidate_clock:
                    del data['estimate']  # These histories belong to a different encoder-clock contract.
                active = torch.ones(n, dtype=torch.bool, device=env.device)
                with torch.no_grad():
                    for tick in range(round(duration/env.dt)):
                        t = tick * env.dt
                        if tick % 5 == 0:  # Navigation publishes at 10 Hz, policy at 50 Hz.
                            gain = min(1., (t-1.)/.5) if 1 <= t < 4 else -.5 if 6 <= t < 8 else .5 if 8 <= t < 10 else 0.
                            env.set_commands(command * gain)
                            env.compute_observations()
                        obs = env.get_observations()
                        data['histories'].append(obs['estimator_history'].clone())
                        data['target'].append(obs['velocity_target'].clone())
                        data['reset'].append((env.sensor_history.age <= 1).clone())
                        data['reset_frames'].append(env.sensor_history.initial_frame.clone())
                        if 'estimate' in data:
                            _, estimate = runner.alg.velocity_input(obs['estimator_history'])
                            data['estimate'].append(estimate.clone())
                        data['commands'].append(env.commands.clone())
                        actions = policy(screen_observation(env, obs))
                        if condition != 'nominal' and tick == round(push_time/env.dt):
                            env.push_force[:, 0, :2] = torch.tensor([24., 18.], device=env.device)
                            env.push_steps_left[:] = round(.15/env.cfg.sim.dt)
                        env.step(actions)
                        state = env.transition_state
                        data['heading'].append(heading_wxyz(state['base_quat']).clone())
                        data['valid'].append(active.clone())
                        active &= ~state['reset_buf'].bool()
                        data['wheel_speed'].append(state['dof_vel'][:, env.wheel_action_indices].clone())
                        targets = state['applied_actions'] * env.action_scale
                        data['leg_target'].append((targets + env.default_dof_pos)[:, env.leg_action_indices].clone())
                        data['wheel_target'].append(targets[:, env.wheel_action_indices].clamp(
                            -env.cfg.control.wheel_velocity_target_limit, env.cfg.control.wheel_velocity_target_limit).clone())
                        for key, field in (('velocity', 'base_lin_vel'), ('angular', 'base_ang_vel'), ('position', 'base_pos'),
                                           ('base_clearance', 'base_clearance'), ('rpy', 'rpy'), ('actions', 'actions'), ('fallen', 'fallen')):
                            data[key].append(state[field].clone())
                        data['contacts'].append((state['nonfoot_contact_count'] + state['undesired_self_pair_count']).clone())
                arrays = {k: torch.stack(v).cpu().numpy() for k, v in data.items()}
                name = f'{condition}_{source}'
                report['results'][name] = dict(zip(cases, metrics(arrays, env.dt, action_bounds=declaration['action_bound'])))
                for row in report['results'][name].values():
                    row['velocity_source'] = source
                # Keep temporal arrays for analysis; flat history alone is a portable export input.
                histories = arrays.pop('histories')
                np.savez_compressed(out / f'{name}.npz', histories=histories.reshape(-1, *histories.shape[2:]),
                                    velocity_source=source, action_bound=declaration['action_bound'],
                                    checkpoint_sha256=(declaration.get('comparison_checkpoint_sha256')
                                                       if source == 'truth' and args.comparison_checkpoint
                                                       else declaration['checkpoint_sha256']),
                                    quiet_stand_filter=filtered and source == 'estimated',
                                    leg_velocity_filter=sensor_cfg.get('leg_velocity_filter', 0.),
                                    clock_mode=mode, posture_gate_rad=thresholds or [], **arrays)
                print(f"Completed {name}: {len(histories)} ticks x {n} held-out episodes", flush=True)
            report['comparisons'][condition] = compare(list(report['results'][f'{condition}_truth'].values()),
                                                       list(report['results'][f'{condition}_estimated'].values()))
        model = deployment_policy(runner, env)
        sample = env.sensor_history.history[:1].cpu()
        torch.set_num_threads(1)
        with torch.no_grad():
            for _ in range(20):
                model(sample)
            start = perf_counter()
            for _ in range(1000):
                model(sample)
        report['runtime_cpu_batch1_ms'] = 1000 * (perf_counter()-start) / 1000
        report['wall_s'] = perf_counter()-started
        report['passed'] = all(v['passed'] for v in report['comparisons'].values())
        report['qualification'] = 'Descriptive simulation regression under the declared command and sensor conditions.'
        write_json(out / 'metrics.json', report)
        print(f"Estimator screen passed: {report['passed']}; report {out / 'metrics.json'}", flush=True)
    finally:
        gs.destroy()
        from robot_gym.envs.base.base_task import BaseTask
        BaseTask._gs_initialized = False
    return report
