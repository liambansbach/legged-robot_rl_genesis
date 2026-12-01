"""Short, matched Sim2Real screen for released and new Go2-W actors."""

import copy

import numpy as np
import torch

from robot_gym.utils.diagnostics import write_json
from robot_gym.utils.helpers import set_seed
from robot_gym.utils.velocity_estimator import enabled, inference_policy
from ..go2w_config import GO2WCfg, SIDES
from ..go2w_env import push_moment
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
    ('push_medium_reverse', 0, 0, 1., (0, 0, 0)),
    ('uneven', 0, 1, 1., (.45, 0, 0)), ('uphill', 0, 2, 1., (.45, 0, 0)),
    ('downhill', 0, 3, 1., (.45, 0, 0)), ('cross_slope', 0, 4, 1., (.45, 0, 0)),
    ('max_forward', 0, 0, 1., (1.5, 0, 0)), ('max_reverse', 0, 0, 1., (-1., 0, 0)),
    ('max_side', 0, 0, 1., (0, .6, 0)), ('max_yaw', 0, 0, 1., (0, 0, 1.5)),
    ('corner', 0, 0, 1., (1.5, .6, 1.5)), ('mirrored_corner', 0, 0, 1., (1.5, -.6, -1.5)),
]

# Lateral Newtons and vertical offset from COM in metres, all held for 0.16 s.
PUSHES = {'push_com': (45., 0.), 'push_high': (45., .14), 'push_medium_reverse': (-75., .14)}
# Fixed reporting threshold across checkpoints, independent of the recovery gate.
HIP_OFFSET_RAD = .06


def configure_screen(cfg, args):
    if args.num_envs not in (None, len(CASES)):
        raise ValueError(f'The recovery screen runs {len(CASES)} parallel cases')
    if cfg.config_version < 4:
        # Explicit test fixture for 002. Keep its saved inference configuration.
        current = GO2WCfg()
        cfg.init_state.stand_reset = current.init_state.stand_reset
        # The original standalone 002 screen used these flat-ground posture gates.
        cfg.rewards.recovery = dict(current.rewards.recovery, hip_enter_rad=.10, hip_exit_rad=.06,
                                    moving_catch_cost=2., posture_scrub_fraction=.35)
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


def physical_steps(data, dt):
    """Classify measured wheel unload/reload events over the uninterrupted trajectory."""
    events = []
    for wheel, side in enumerate(SIDES):
        load = data['wheel_normal_force'][:, wheel]
        if not len(load):
            continue
        clearance = data['wheel_clearance'][:, wheel]
        for event in swing_events(load, clearance, data['wheel_center_body'][:, wheel], dt, reload_n=8.):
            first, last = event['start_index'], event['end_index']
            window = slice(first, last)
            # Hysteresis can span intermediate loads. Require 40 ms continuously below 6 N.
            low = load[window] < 6
            edges = np.diff(np.r_[False, low, False].astype(int))
            low_runs = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            lifts = [(float(clearance[first+a:first+b].max()), (b-a)*dt) for a, b in low_runs if (b-a)*dt >= .04]
            apex, dwell = max(lifts, default=(0., 0.))
            step = event['completed'] and apex >= .008
            events.append(dict(wheel=side, first=first, last=last, step=step,
                               censored=event['left_censored'] or event['right_censored'],
                               apex_m=apex, unloaded_s=dwell,
                               recontact_n=float(load[last]) if event['completed'] else None,
                               zero_command=not data['commands'][first:last + 1].any(),
                               posture=bool(data['posture_correction'][window].any()),
                               catch=bool(data['balance_catch'][window].any())))
    return events


def corrective_landings(steps, data, hip_error, initial_hip_error, dt):
    """Assess completed swings against the same hip's physical error at stand entry and before lift."""
    moving = data['commands'].any(axis=1)
    hold = int(np.ceil(.2 / dt))
    confirmed = []
    assessed = incomplete = 0
    for event in steps:
        if not event['zero_command']:
            continue
        first, last = event['first'], event['last']
        wheel = SIDES.index(event['wheel'])
        previous_motion = np.flatnonzero(moving[:first])
        stand = previous_motion[-1] + 1 if len(previous_motion) else 0
        if not (data['wheel_normal_force'][stand:first, wheel] > 8).any():
            continue
        entry = hip_error[stand - 1, wheel] if stand else initial_hip_error[wheel]
        baseline = min(abs(entry), abs(hip_error[first - 1, wheel]))
        if baseline <= HIP_OFFSET_RAD:
            continue
        end = last + hold
        if end >= len(moving) or moving[last:end + 1].any():
            incomplete += 1
            continue
        assessed += 1
        reduction = baseline - abs(hip_error[last:end + 1, wheel]).max()
        if reduction >= .015:
            xy = data['base_pos'][first - 1:last + 1, :2]
            confirmed.append(dict(wheel=event['wheel'], apex_m=event['apex_m'],
                                  base_path_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                                  sustained_hip_error_reduction_rad=float(reduction)))
    return dict(count=len(confirmed), assessed=assessed, incomplete_followups=incomplete, events=confirmed)


def stand_outcome(velocity, rates, rpy, hip_error, recovering, limits, dt, censored):
    """Settled means speed, hip error and balance remain quiet through the final 250 ms."""
    quiet = ((np.linalg.norm(velocity[:, :2], axis=1) <= .02) & (abs(rates[:, 2]) <= .03)
             & (np.linalg.norm(rates[:, :2], axis=1) <= limits['rate_exit_rad_s'])
             & (np.cos(rpy[:, 0]) * np.cos(rpy[:, 1]) >= np.cos(limits['tilt_exit_rad']))
             & (abs(hip_error).max(axis=1) <= limits['hip_exit_rad']) & ~recovering)
    last_outside = np.flatnonzero(~quiet)
    first = int(last_outside[-1] + 1) if len(last_outside) else 0
    dwell = (len(quiet) - first) * dt
    success = dwell >= .25 and not censored
    return dict(settled_at_end=bool(success), final_settled_dwell_s=dwell,
                sustained_settle_after_s=(first + 1) * dt if success else None)


def case_metrics(data, env, i, start):
    ok = data['valid'][:, i].astype(bool)
    d = {key: value[ok, i] for key, value in data.items()}
    result = dict(valid_steps=len(d['phase']), failed=bool(d['failure'].any()), fallen=bool(d['fallen'].any()),
                  nonfinite=bool(d['nonfinite'].any()))
    failed_phases = d['phase'][d['failure'].astype(bool)]
    # A fall, reset or rejected action must not supply a successful recontact.
    d = {k: v[~d['failure'].astype(bool)] for k, v in d.items()}
    events = physical_steps(d, env.dt)
    hip, wheels = env.hip_indices, env.wheel_action_indices
    reference = env.default_dof_pos[0, hip].cpu().numpy()
    hip_error = d['dof_pos'][:, hip] - reference
    settle_error = d.get('stand_hip_error', hip_error)
    initial_hip_error = start['q'][i, hip] - reference
    result['initial_hip_error_rad'] = initial_hip_error.tolist()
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
        load = d['wheel_normal_force'][use]
        effort = abs(d['torques'][use][:, hip])
        recover = d['recovering'][use].astype(bool)
        actual_error = hip_error[use]
        target_offset = d['applied_actions'][use][:, hip] * env.action_scale[0, hip].cpu().numpy()
        scrub = d['wheel_contact_lateral_speed'][use][load > 8]
        stats = dict(censored=bool((failed_phases == phase).any()), duration_s=len(sample)*env.dt,
                     last_velocity_vx_vy_yaw=np.column_stack((velocity[:, :2], rates[:, 2]))[-round(1/env.dt):].mean(0).tolist(),
                     final_hip_error_rad=actual_error[-1].tolist(),
                     hip_servo_error_rms_rad=np.sqrt(np.mean((target_offset-actual_error)**2, axis=0)).tolist(),
                     hip_rms_nm=np.sqrt(np.mean(effort**2, axis=0)).tolist(), hip_peak_nm=effort.max(0).tolist(),
                     hip_seconds_above_10_nm=((effort > 10).sum(0)*env.dt).tolist(),
                     any_wheel_clipped_fraction=float((abs(d['raw_actions'][use][:, wheels]) >= 1-1e-6).any(1).mean()),
                     loaded_scrub_rms_m_s=float(np.sqrt(np.mean(scrub**2))) if len(scrub) else None,
                     min_base_clearance_m=float(d['base_clearance'][use].min()),
                     recovery_s=float(recover.sum()*env.dt),
                     posture_correction_s=float(d['posture_correction'][use].sum()*env.dt),
                     catching_s=float(d['balance_catch'][use].sum()*env.dt))
        if 'catch_outside_disturbance' in d:
            stats['catch_outside_disturbance_s'] = float(d['catch_outside_disturbance'][use].sum()*env.dt)
        if 'estimator_error_m_s' in d:
            err = d['estimator_error_m_s'][use]
            stats['estimator_bias_m_s'] = err.mean(0).tolist()
            stats['estimator_rmse_m_s'] = np.sqrt((err**2).mean(0)).tolist()
        if not d['commands'][use].any():
            offset_load = (load > 8) & (abs(actual_error) > HIP_OFFSET_RAD)
            offset_scrub = d['wheel_contact_lateral_speed'][use][offset_load]
            stats['offset_hip_loaded_scrub_rms_m_s'] = float(np.sqrt(np.mean(offset_scrub**2))) if len(offset_scrub) else None
            stats.update(stand_paths(pos, velocity, rates[:, 2], recover, env.dt))
            stats.update(stand_outcome(velocity, rates, d['rpy'][use], settle_error[use], recover,
                                       env.cfg.rewards.recovery, env.dt, stats['censored']))
            final = slice(-round(1/env.dt), None)
            roll, pitch = d['rpy'][use][final, :2].T
            tilt = np.arccos(np.clip(np.cos(roll) * np.cos(pitch), -1., 1.))
            # Sagittal reflection negates hip angles within each left/right pair.
            mirror_error = actual_error[final, ::2] + actual_error[final, 1::2]
            stats['final_base_tilt_rms_deg'] = float(np.rad2deg(np.sqrt(np.mean(tilt**2))))
            stats['final_hip_mirror_rms_rad'] = float(np.sqrt(np.mean(mirror_error**2)))
            stats['final_wheel_speed_rms_rad_s'] = float(np.sqrt(np.mean(d['dof_vel'][use][final, wheels]**2)))
        # Assign by observed unloading onset, even if recontact occurs in the next segment.
        started = [e for e in events if d['phase'][e['first']] == phase]
        steps = [e for e in started if e['step']]
        # Compare the stepping hip just before lift-off and at observed recontact.
        reductions = []
        for event in steps:
            if event['zero_command']:
                j = SIDES.index(event['wheel'])
                before = abs(hip_error[event['first'] - 1, j])
                if before > HIP_OFFSET_RAD:
                    reductions.append(before - abs(hip_error[event['last'], j]))
        stats.update(completed_steps=len(steps), completed_zero_command_steps=sum(e['zero_command'] for e in steps),
                     corrective_landings=corrective_landings(steps, d, hip_error, initial_hip_error, env.dt),
                     zero_steps_with_hip_offset=len(reductions),
                     median_step_hip_error_reduction_rad=float(np.median(reductions)) if reductions else None,
                     posture_correction_steps=sum(e['posture'] for e in steps),
                     catching_steps=sum(e['catch'] for e in steps),
                     steps_by_wheel={s: sum(e['wheel'] == s for e in steps) for s in SIDES},
                     censored_unloads=sum(e['censored'] for e in started),
                     median_apex_m=float(np.median([e['apex_m'] for e in steps])) if steps else None,
                     median_unloaded_s=float(np.median([e['unloaded_s'] for e in steps])) if steps else None,
                     max_recontact_n=max((e['recontact_n'] for e in steps), default=None),
                     unloaded_wheel_fraction=float((load < 6).mean()))
        if name == 'command' and d['desired_swing'][use].any():
            misses = 0
            window_apices = []
            for j, side in enumerate(SIDES):
                desired = d['desired_swing'][use, j] > .01
                edges = np.diff(desired.astype(int))
                for first in np.flatnonzero(edges == 1) + 1:
                    ends = np.flatnonzero(edges[first:] == -1)
                    if len(ends):
                        last = first + ends[0]
                        unloaded = sample[first:last + 1][load[first:last + 1, j] < 6]
                        window_apices.append(d['wheel_clearance'][unloaded, j].max(initial=0.))
                        misses += int(not any(e['step'] and e['wheel'] == side and e['first'] <= sample[last]
                                              and e['last'] > sample[first] for e in events))
            stats.update(completed_swings=len(steps), missed_swing_windows=misses,
                         swing_windows=len(window_apices),
                         median_swing_window_apex_m=float(np.median(window_apices)) if window_apices else None)
        result[name] = stats
    case = CASES[i][0]
    disturbed = case in PUSHES
    if disturbed or any(CASES[i][-1]):
        window = np.flatnonzero(d['phase'] == 2)
        if disturbed:
            window = window[round(.16/env.dt):]
        origin = 'push end' if disturbed else 'command release'
    else:
        window = np.arange(len(d['phase']))
        origin = 'takeover'
    result['stand_outcome'] = dict(from_event=origin, observed_s=len(window)*env.dt,
                                   censored=result['failed'], settled_at_end=None)
    if len(window):
        result['stand_outcome'].update(stand_outcome(d['base_lin_vel'][window], d['base_ang_vel'][window],
            d['rpy'][window], settle_error[window], d['recovering'][window].astype(bool), env.cfg.rewards.recovery, env.dt,
            result['failed']))
    return result


def rollout(env, policy, schedule, phase_start):
    """Policy-rate tensor capture; terminal rows retained, later rows explicitly invalid."""
    rows, layout = [], {}
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    episode = env.episode_length_buf.clone()
    step = 0
    with torch.no_grad():
        for phase, (seconds, command) in enumerate(schedule):
            phase_start(phase)
            for _ in range(round(seconds / env.dt)):
                env.set_commands(command)
                env.compute_observations()
                observation = env.get_observations()
                raw = policy(observation)
                estimate_error = None
                if getattr(env, 'velocity_source', None) == 'estimated':
                    estimate_error = env.estimated_velocity - observation['velocity_target']
                finite_policy = torch.isfinite(raw).all(dim=1)
                # A nonfinite proposal is censored before it can enter the solver.
                env.step(torch.where(finite_policy[:, None], raw, torch.zeros_like(raw)))
                state = env.transition_state
                keys = ("commands", "base_pos", "base_lin_vel", "base_ang_vel", "rpy", "dof_pos", "dof_vel",
                        "torques", "applied_actions", "wheel_normal_force", "wheel_clearance", "wheel_center_body",
                        "posture_correction", "balance_catch", "recovering", "base_clearance", "desired_swing",
                        "wheel_contact_lateral_speed", "fallen", "nonfoot_contact_count")
                values = {key: state[key] for key in keys}
                for key in ("catch_outside_disturbance", "stand_hip_error"):
                    if key in state:
                        values[key] = state[key]
                if estimate_error is not None:
                    values["estimator_error_m_s"] = estimate_error
                finite = torch.stack([torch.isfinite(v).reshape(env.num_envs, -1).all(1) for v in values.values()]).all(0) & finite_policy
                reset = state["reset_buf"].bool() | (state["episode_length_buf"] != episode + step + 1)
                failed = ~finite | reset | state["fallen"].bool() | (state["nonfoot_contact_count"] > 0)
                values.update(raw_actions=raw, valid=active.clone(), failure=active & failed,
                              nonfinite=~finite, phase=env.commands.new_full((env.num_envs,), phase))
                if not layout:
                    offset = 0
                    for key, value in values.items():
                        width = value[0].numel()
                        layout[key] = (offset, offset + width, tuple(value.shape[1:]))
                        offset += width
                rows.append(torch.cat([v.reshape(env.num_envs, -1).float() for v in values.values()], dim=1))
                active &= ~failed
                step += 1
                if not bool(active.any()):
                    break
            if not bool(active.any()):
                break
    packed = torch.stack(rows).cpu().numpy()
    return {key: packed[:, :, a:b].reshape((len(rows), env.num_envs, *shape))
            for key, (a, b, shape) in layout.items()}


def evaluate_recovery(env, runner, args, out, *, actors=None):
    names, kinds, terrain, friction, command = zip(*CASES)

    def tensor(value):
        return torch.as_tensor(value, device=env.device)

    env.reset_kind_override = tensor(kinds)
    env.terrain_reset_kind[:] = tensor(terrain)
    commands = tensor(command).float()
    zero = torch.zeros_like(commands)
    schedule = [(2., zero), (3., commands), (5., zero)]
    push = [names.index(name) for name in PUSHES]

    def apply_push(phase):
        if phase == 2:
            force = tensor([[0., lateral, 0.] for lateral, _ in PUSHES.values()])
            env.push_force[push, 0] = force
            env.push_torque[push, 0] = push_moment(force, tensor([height for _, height in PUSHES.values()]))
            env.push_steps_left[push] = round(.16 / env.cfg.sim.dt)

    sources = [args.velocity_source] if args.velocity_source else (['truth', 'estimated'] if enabled(env.cfg) else ['truth'])
    report = dict(cases=CASES, seed=args.seed if args.seed is not None else env.cfg.seed,
                  push_duration_s=.16, push_force_y_n_and_height_m=PUSHES,
                  seconds=[x[0] for x in schedule], hip_order=SIDES, hip_offset_threshold_rad=HIP_OFFSET_RAD,
                  step_definition="Wheel unloads below 6 N for at least 40 ms, clears 8 mm and reloads above 8 N. "
                                  "Counted by onset across segment boundaries. Posture and catch counts can overlap. "
                                  "Swing-window apex includes missed windows, with zero height for continuously loaded wheels. "
                                  "Hip error reduction is the decrease in absolute error of the stepping hip from before "
                                  "unloading through recontact at zero command.",
                  corrective_landing_definition="The same wheel must carry more than 8 N during this zero-command "
                      "hold before its completed step. Absolute hip error must exceed 0.06 rad "
                      "in the same hip at stand entry (reset pose or last moving sample) and before unloading. "
                      "Error must stay at least 0.015 rad below both values from recontact through the next 0.20 s "
                      "at uninterrupted zero command. Assessed excludes interrupted or truncated follow-up. "
                      "Base path sums horizontal travel from the pre-unload sample through recontact.",
                  settle_definition="Uninterrupted final 250 ms within the saved hip/tilt/rate exit limits, planar speed "
                                    "at most 0.02 m/s, yaw rate at most 0.03 rad/s and both recovery flags clear. "
                                    "From schema 7 only the hip error beyond the local slope allowance counts for settling. "
                                    "Reported joint errors and step reductions always use the physical reference.",
                  results={})
    first = None
    trials = [(source, source) for source in sources]
    if actors:
        report['paired_fixture'] = dict(actors=actors, environment_from='truth', manifest='manifest.json')
        trials.append(('comparison_truth', 'truth'))
    for label, source in trials:
        set_seed(report['seed'])
        env.set_fixed_command((0., 0., 0.))
        pair = names.index('post_stand'), names.index('post_stand_friction_1.3')
        env.reset_pairs = [pair]
        env.reset()
        env.reset_pairs = []
        initial = [env.dof_pos, env.dof_vel, env.base_pos, env.base_quat, env.base_lin_vel, env.base_ang_vel,
                   env.get_observations()['policy']]
        if enabled(env.cfg):
            initial.append(env.sensor_history.history)
        initial = torch.cat([v.flatten(1) for v in initial], dim=1)
        torch.testing.assert_close(initial[pair[0]], initial[pair[1]], rtol=0, atol=0)
        if first is None:
            first = initial
        else:
            torch.testing.assert_close(initial, first, rtol=0, atol=0)
        ratios = tensor(friction).float()[:, None].expand(-1, 4)
        env.robot.set_friction_ratio(ratios, env.foot_link_indices_local)
        actual = loaded_properties(env)['effective_friction']
        torch.testing.assert_close(actual, ratios)
        report['wheel_friction_readback'] = actual[:, 0].tolist()
        start = dict(pos=env.base_pos.cpu().numpy().copy(), q=env.dof_pos.cpu().numpy().copy())
        policy = inference_policy(runner, env, source)
        if label == 'comparison_truth':
            policy = copy.deepcopy(policy)
            saved = torch.load(actors[label]['checkpoint'], map_location=env.device, weights_only=True)
            policy.load_state_dict(saved['actor_state_dict'], strict=True)
        data = rollout(env, policy, schedule, phase_start=apply_push)
        report['results'][label] = {name: case_metrics(data, env, i, start) for i, name in enumerate(names)}
    write_json(out / 'metrics.json', report)
    print(f"Recorded {len(CASES)} recovery cases for {', '.join(report['results'])} in {out / 'metrics.json'}", flush=True)
    return report
