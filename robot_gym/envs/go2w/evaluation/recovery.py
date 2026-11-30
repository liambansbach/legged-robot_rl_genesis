"""Short, matched Sim2Real screen for released and new Go2-W actors."""

import numpy as np
import torch

from robot_gym.utils.diagnostics import write_json
from robot_gym.utils.helpers import set_seed
from robot_gym.utils.velocity_estimator import enabled, inference_policy
from ..go2w_config import GO2WCfg
from ..go2w_env import push_moment
from .diagnostic_bank import rollout_precision
from .diagnostics import loaded_properties
from .evaluate import swing_events


# Case, reset kind, terrain patch, wheel friction, command for the middle 3 s.
CASES = [
    ('flat_stand', 0, 0, 1., (0, 0, 0)),
    ('post_stand', 1, 0, 1., (0, 0, 0)),
    ('post_stand_friction_1.3', 1, 0, 1.3, (0, 0, 0)),
    ('asymmetric', 2, 0, 1.3, (0, 0, 0)),
    ('forward', 0, 0, 1., (.6, 0, 0)), ('reverse', 0, 0, 1., (-.3, 0, 0)),
    ('left', 0, 0, 1., (0, .25, 0)), ('right', 0, 0, 1., (0, -.25, 0)),
    ('turn_left', 0, 0, 1., (0, 0, .8)), ('turn_right', 0, 0, 1., (0, 0, -.8)),
    ('push_com', 0, 0, 1., (0, 0, 0)), ('push_high', 0, 0, 1., (0, 0, 0)),
    ('uneven', 0, 1, 1., (.45, 0, 0)), ('uphill', 0, 2, 1., (.45, 0, 0)),
    ('downhill', 0, 3, 1., (.45, 0, 0)), ('cross_slope', 0, 4, 1., (.45, 0, 0)),
    ('max_forward', 0, 0, 1., (1.5, 0, 0)), ('max_reverse', 0, 0, 1., (-1., 0, 0)),
    ('max_side', 0, 0, 1., (0, .6, 0)), ('max_yaw', 0, 0, 1., (0, 0, 1.5)),
    ('corner', 0, 0, 1., (1.5, .6, 1.5)), ('mirrored_corner', 0, 0, 1., (1.5, -.6, -1.5)),
]


def configure_screen(cfg, args):
    if args.num_envs not in (None, len(CASES)):
        raise ValueError(f'The recovery screen runs {len(CASES)} parallel cases')
    if cfg.config_version < 4:
        # Explicit test fixture for 002. Keep its saved inference configuration.
        current = GO2WCfg()
        cfg.init_state.stand_reset = current.init_state.stand_reset
        cfg.rewards.recovery = current.rewards.recovery
        cfg.terrain = current.terrain
    cfg.terrain.mode = 'mild'
    cfg.env.capture_closed_loop = cfg.env.capture_precision = True
    cfg.env.play_mode = True
    cfg.env.num_envs = len(CASES)


def stand_paths(position, velocity, yaw_rate, recovering, dt):
    """Partition horizontal path after release; first 250 ms quiet ends braking."""
    delta = np.diff(position[:, :2], axis=0)
    path = np.linalg.norm(delta, axis=1)
    quiet = (np.linalg.norm(velocity[:, :2], axis=1) <= .02) & (abs(yaw_rate) <= .03) & ~recovering
    count = int(np.ceil(.25 / dt))
    runs = np.flatnonzero(np.convolve(quiet.astype(int), np.ones(count), 'valid') == count) if len(quiet) >= count else []
    split = int(runs[0]) if len(runs) else len(path)
    return dict(braking_path_m=float(path[:split][~recovering[:split]].sum()),
                settled_after_s=split*dt if len(runs) else None,
                later_drift_path_m=float(path[split:][~recovering[split:]].sum()) if len(runs) else None,
                recovery_displacement_xy_m=delta[recovering].sum(axis=0).tolist(),
                recovery_path_m=float(path[recovering].sum()), total_path_m=float(path.sum()))


def case_metrics(data, env, i, start):
    ok = data['valid'][:, i].astype(bool)
    d = {key: value[ok, i] for key, value in data.items()}
    result = dict(valid_steps=len(d['phase']), failed=bool(d['failure'].any()), fallen=bool(d['fallen'].any()))
    if d['nonfinite'].any():
        return dict(result, nonfinite=True)
    hip, wheels = env.hip_indices, env.wheel_action_indices
    reference = env.default_dof_pos[0, hip].cpu().numpy()
    result['initial_hip_error_rad'] = (start['q'][i, hip] - reference).tolist()
    result['initial_base_xyz_m'] = start['pos'][i].tolist()
    for phase, name in enumerate(('takeover', 'command', 'release')):
        use = d['phase'] == phase
        if not use.any():
            result[name] = dict(censored=True)
            continue
        sample = np.flatnonzero(use)
        p0 = d['base_pos'][sample[0]-1] if sample[0] else start['pos'][i]
        pos = np.vstack((p0, d['base_pos'][use]))
        velocity, rates = d['base_lin_vel'][use], d['base_ang_vel'][use]
        load, clearance = d['wheel_normal_force'][use], d['wheel_clearance'][use]
        effort = abs(d['torques'][use][:, hip])
        recover = d['recovering'][use].astype(bool)
        actual_error = d['dof_pos'][use][:, hip] - reference
        target_offset = d['applied_actions'][use][:, hip] * env.action_scale[0, hip].cpu().numpy()
        scrub = d['wheel_contact_lateral_speed'][use][load > 8]
        stats = dict(censored=bool(d['failure'][use].any()), duration_s=len(sample)*env.dt,
                     last_velocity_vx_vy_yaw=np.column_stack((velocity[:, :2], rates[:, 2]))[-round(1/env.dt):].mean(0).tolist(),
                     final_hip_error_rad=actual_error[-1].tolist(),
                     hip_servo_error_rms_rad=np.sqrt(np.mean((target_offset-actual_error)**2, axis=0)).tolist(),
                     hip_rms_nm=np.sqrt(np.mean(effort**2, axis=0)).tolist(), hip_peak_nm=effort.max(0).tolist(),
                     hip_seconds_above_10_nm=((effort > 10).sum(0)*env.dt).tolist(),
                     any_wheel_clipped_fraction=float((abs(d['raw_actions'][use][:, wheels]) >= 1-1e-6).any(1).mean()),
                     loaded_scrub_rms_m_s=float(np.sqrt(np.mean(scrub**2))) if len(scrub) else None,
                     min_base_clearance_m=float(d['base_clearance'][use].min()),
                     recovery_s=float(recover.sum()*env.dt))
        if 'estimator_error_m_s' in d:
            err = d['estimator_error_m_s'][use]
            stats['estimator_bias_m_s'] = err.mean(0).tolist()
            stats['estimator_rmse_m_s'] = np.sqrt((err**2).mean(0)).tolist()
        if not d['commands'][use].any():
            stats.update(stand_paths(pos, velocity, rates[:, 2], recover, env.dt))
            stats['final_wheel_speed_rms_rad_s'] = float(np.sqrt(np.mean(d['dof_vel'][use][-round(1/env.dt):, wheels]**2)))
        if name == 'command' and d['desired_swing'][use].any():
            lifts, misses, recontacts = [], 0, []
            for j in range(4):
                events = swing_events(load[:, j], clearance[:, j], d['wheel_center_body'][use, j], env.dt)
                qualified = [e for e in events if e['completed'] and e['peak_clearance_m'] >= .008 and e['duration_s'] >= .04]
                lifts.extend(e['peak_clearance_m'] for e in qualified)
                recontacts.extend(float(load[e['end_index'], j]) for e in qualified)
                # Count complete prescribed swing windows with no qualified unloading event.
                desired = d['desired_swing'][use, j] > .01
                edges = np.diff(desired.astype(int))
                for first in np.flatnonzero(edges == 1) + 1:
                    ends = np.flatnonzero(edges[first:] == -1)
                    if len(ends):
                        last = first + ends[0]
                        misses += int(not any(e['start_index'] <= last and e['end_index'] > first for e in qualified))
            stats.update(completed_swings=len(lifts), missed_swing_windows=misses,
                         median_apex_m=float(np.median(lifts)) if lifts else None,
                         max_recontact_n=max(recontacts, default=None), unloaded_wheel_fraction=float((load <= 6).mean()))
        result[name] = stats
    return result


def evaluate_recovery(env, runner, args, out):
    names, kinds, terrain, friction, command = zip(*CASES)

    def tensor(value):
        return torch.as_tensor(value, device=env.device)

    env.reset_kind_override = tensor(kinds)
    env.terrain_reset_kind[:] = tensor(terrain)
    commands = tensor(command).float()
    zero = torch.zeros_like(commands)
    schedule = [(2., zero), (3., commands), (5., zero)]
    push = [names.index('push_com'), names.index('push_high')]

    def apply_push(phase):
        if phase == 2:
            force = tensor([[0., 45., 0.]] * 2)
            env.push_force[push, 0] = force
            env.push_torque[push, 0] = push_moment(force, tensor([0., .14]))
            env.push_steps_left[push] = round(.16 / env.cfg.sim.dt)

    sources = [args.velocity_source] if args.velocity_source else (['truth', 'estimated'] if enabled(env.cfg) else ['truth'])
    report = dict(cases=CASES, seed=args.seed if args.seed is not None else env.cfg.seed,
                  seconds=[x[0] for x in schedule], hip_order=['FL', 'FR', 'RL', 'RR'], results={})
    for source in sources:
        set_seed(report['seed'])
        env.set_fixed_command((0., 0., 0.))
        env.reset()
        ratios = tensor(friction).float()[:, None].expand(-1, 4)
        env.robot.set_friction_ratio(ratios, env.foot_link_indices_local)
        actual = loaded_properties(env)['effective_friction']
        torch.testing.assert_close(actual, ratios)
        report['wheel_friction_readback'] = actual[:, 0].tolist()
        start = dict(pos=env.base_pos.cpu().numpy().copy(), q=env.dof_pos.cpu().numpy().copy())
        if report['results']:
            np.testing.assert_array_equal(start['q'], first['q'])
            np.testing.assert_array_equal(start['pos'], first['pos'])
        first = start
        policy = inference_policy(runner, env, source)
        data = rollout_precision(env, policy, schedule, phase_start=apply_push)
        report['results'][source] = {name: case_metrics(data, env, i, start) for i, name in enumerate(names)}
    write_json(out / 'metrics.json', report)
    print(f"Recorded {len(CASES)} recovery cases for {', '.join(sources)} in {out / 'metrics.json'}", flush=True)
    return report
