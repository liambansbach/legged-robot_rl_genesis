"""Short, matched Sim2Real screen for released and new Go2-W actors."""

import copy
import hashlib

import numpy as np
import torch

from robot_gym.utils.diagnostics import write_json
from robot_gym.utils.helpers import set_seed
from robot_gym.utils.velocity_estimator import enabled, inference_policy
from ..go2w_config import GO2WCfg, LEG_JOINTS, SIDES
from ..go2w_env import push_moment
from .diagnostics import loaded_properties
from .estimator import screen_observation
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
    ('precision', 0, 0, 1., (.035, 0, 0)), ('cruise', 0, 0, 1., (1., 0, 0)),
    ('mixed', 0, 0, 1., (.75, .24, .8)), ('mixed_mirror', 0, 0, 1., (.75, -.24, -.8)),
]

# After three seconds of the first command, switch directly to the second for five seconds.
ROLLING_TRANSITIONS = [
    ('left_to_forward', 0, (0, .25, 0), (.6, 0, 0)), ('right_to_forward', 0, (0, -.25, 0), (.6, 0, 0)),
    ('left_to_reverse', 0, (0, .25, 0), (-.3, 0, 0)), ('right_to_reverse', 0, (0, -.25, 0), (-.3, 0, 0)),
    ('turn_left_to_forward', 0, (0, 0, .8), (.6, 0, 0)), ('turn_right_to_forward', 0, (0, 0, -.8), (.6, 0, 0)),
    ('straight', 0, (.6, 0, 0), (.6, 0, 0)), ('straight_cross_slope', 4, (.6, 0, 0), (.6, 0, 0)),
    ('left_to_stop', 0, (0, .25, 0), (0, 0, 0)),
]

# Lateral Newtons and vertical offset from COM in metres, all held for 0.16 s.
PUSHES = {'push_com': (45., 0.), 'push_high': (45., .14), 'push_medium_reverse': (-75., .14)}
# Fixed reporting threshold across checkpoints, independent of the recovery gate.
HIP_OFFSET_RAD = .06


def configure_screen(cfg, args):
    n = len(ROLLING_TRANSITIONS) if getattr(args, 'eval_mode', None) == 'rolling_transitions' else len(CASES)
    if args.num_envs not in (None, n):
        raise ValueError(f'This screen runs {n} parallel cases')
    if args.screen_physics == 'current':
        cfg.terrain = GO2WCfg().terrain
        cfg.sim.friction_cone = GO2WCfg.sim.friction_cone
        cfg.sim.impratio = GO2WCfg.sim.impratio
        cfg.sim.contact_resolution = GO2WCfg.sim.contact_resolution
    if args.screen_actuation != 'saved':
        for field in ('stiffness', 'damping'):
            gains = getattr(cfg.control, field)
            gains.update({n: getattr(GO2WCfg.control, field)[n] for n in LEG_JOINTS})
        if args.screen_actuation == 'leg_pd_armature':
            cfg.control.armature = GO2WCfg.control.armature.copy()
    if cfg.config_version < 4:
        # Explicit test fixture for 002. Keep its saved inference configuration.
        current = GO2WCfg()
        cfg.init_state.stand_reset = current.init_state.stand_reset
        # Preserve the original standalone 002 screen's posture and catch diagnostics.
        cfg.rewards.recovery = dict(current.rewards.recovery, hip_enter_rad=.10, hip_exit_rad=.06,
                                    rate_enter_rad_s=.85, rate_exit_rad_s=.35,
                                    moving_catch_cost=2., posture_scrub_fraction=.35)
        cfg.terrain = current.terrain
    cfg.terrain.mode = 'mild'
    cfg.env.capture_closed_loop = cfg.env.capture_precision = True
    cfg.env.play_mode = True
    cfg.env.num_envs = n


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


def post_landing_hip_load(events, torque, dt, first, stop):
    """Four hip RMS torques 1–3 s after the last complete planted-to-planted step in a stand."""
    completed = [e for e in events if e['step'] and not e['censored'] and e['zero_command']
                 and first <= e['first'] and e['last'] < stop]
    if not completed:
        return dict(status='no_observed_step')
    last = max(e['last'] for e in completed)
    landing = dict(landing_s=(last - first) * dt, wheels=[e['wheel'] for e in completed if e['last'] == last])
    start, end = last + round(1. / dt), last + round(3. / dt)
    if end > stop or any(e['censored'] and e['first'] < end and e['last'] > last for e in events):
        return dict(status='incomplete', **landing)
    values = torque[start:end]
    return dict(status='measured', **landing, hip_mean_nm=values.mean(0).tolist(),
                hip_rms_nm=np.sqrt(np.mean(values**2, axis=0)).tolist())


def corrective_landings(steps, data, hip_error, initial_hip_error, dt, *, eligible=None):
    """Assess same-hip improvement during an uninterrupted command window (default: standing)."""
    if eligible is None:
        eligible = ~data['commands'].any(axis=1)
    hold = int(np.ceil(.2 / dt))
    confirmed = []
    assessed = incomplete = 0
    for event in steps:
        first, last = event['first'], event['last']
        if not eligible[first:last + 1].all():
            continue
        wheel = SIDES.index(event['wheel'])
        previous = np.flatnonzero(~eligible[:first])
        entry_index = previous[-1] + 1 if len(previous) else 0
        if not (data['wheel_normal_force'][entry_index:first, wheel] > 8).any():
            continue
        entry = hip_error[entry_index - 1, wheel] if entry_index else initial_hip_error[wheel]
        baseline = min(abs(entry), abs(hip_error[first - 1, wheel]))
        if baseline <= HIP_OFFSET_RAD:
            continue
        end = last + hold
        if end >= len(eligible) or not eligible[last:end + 1].all():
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


def outside_stand_limits(rates, rpy, hip_error, normal_z):
    """Fixed physical posture/balance test, independent of the training recovery latch."""
    slope = np.arccos(np.clip(normal_z, -1., 1.))
    hip_limit = HIP_OFFSET_RAD + np.minimum(.5 * slope, .045)
    return ((np.linalg.norm(rates[:, :2], axis=1) > .35)
            | (np.cos(rpy[:, 0]) * np.cos(rpy[:, 1]) < np.cos(.13))
            | (abs(hip_error).max(axis=1) > hip_limit))


def stand_outcome(velocity, yaw_rate, outside, dt, censored):
    """Require the final 250 ms to stay continuously inside all physical limits."""
    quiet = (np.linalg.norm(velocity[:, :2], axis=1) <= .02) & (abs(yaw_rate) <= .03) & ~outside
    last_outside = np.flatnonzero(~quiet)
    first = int(last_outside[-1] + 1) if len(last_outside) else 0
    dwell = (len(quiet) - first) * dt
    success = dwell >= .25 and not censored
    return dict(settled_at_end=bool(success), final_settled_dwell_s=dwell,
                sustained_settle_after_s=(first + 1) * dt if success else None)


def actuator_window(target, velocity, hip_torque, dt):
    """Per-axis summaries within this window. Target differences never cross phase boundaries."""
    def rms(x):
        return np.sqrt(np.mean(np.square(x), axis=0)).tolist()

    mean = hip_torque.mean(axis=0)
    steps = np.diff(target, axis=0)
    return dict(samples=len(target), hip_mean_nm=mean.tolist(), hip_rms_nm=rms(hip_torque),
                hip_ripple_rms_nm=rms(hip_torque - mean), leg_velocity_rms_rad_s=rms(velocity),
                leg_target_slew_rms_rad_s=rms(steps / dt) if len(steps) else None,
                leg_largest_target_step_rad=np.abs(steps).max(axis=0).tolist() if len(steps) else None,
                leg_target_second_difference_rms_rad=rms(np.diff(steps, axis=0)) if len(steps) >= 2 else None)


def rolling_outcome(d, use, hip_error, steps, dt, censored):
    """Score only the constant command after the switch, in its entry heading frame."""
    first = np.flatnonzero(use)[0]
    entry = hip_error[first - 1]
    last_second = slice(-round(1 / dt), None)
    active = np.flatnonzero(d['clock_amplitude'][use] > 1e-4)
    off = (int(active[-1]) + 1) if len(active) else 0
    yaw = d['rpy'][first - 1:, 2]
    xy = d['base_pos'][use, :2] - d['base_pos'][first - 1, :2]
    forward = np.array([np.cos(yaw[0]), np.sin(yaw[0])])
    achieved = np.column_stack((d['base_lin_vel'][use, :2], d['base_ang_vel'][use, 2]))
    load = d['wheel_normal_force'][use][last_second]
    scrub = d['wheel_contact_lateral_speed'][use][last_second][load > 8]
    hold = int(np.ceil(.2 / dt))
    count = len(achieved)
    final_gain = abs(entry) - abs(hip_error[use][-hold:]).max(0) if count >= hold and not censored else None
    tracking_error = (achieved - d['commands'][use])[last_second]
    return dict(entry_hip_error_rad=entry.tolist(),
                sustained_final_hip_gain_rad=final_gain.tolist() if final_gain is not None else None,
                clock_active_s=len(active)*dt, clock_stays_off_after_s=off*dt if off < count and not censored else None,
                final_second_clock_peak=float(d['clock_amplitude'][use][last_second].max()),
                final_second_steps=sum(e['first'] >= first + count - round(1 / dt) for e in steps),
                final_loaded_scrub_rms_m_s=float(np.sqrt(np.mean(scrub**2))) if len(scrub) else None,
                final_tracking_rmse_vx_vy_yaw=np.sqrt(np.mean(tracking_error**2, axis=0)).tolist(),
                longitudinal_travel_m=float(xy[-1] @ forward),
                max_cross_track_m=float(abs(xy @ np.array([-forward[1], forward[0]])).max()),
                heading_change_deg=float(np.rad2deg(np.unwrap(yaw)[-1] - yaw[0])))


class EffortMeter:
    """Integrate work over the actual delayed motor commands, including wheel PD."""

    def __init__(self, env):
        self.env = env
        self.weights = env.dof_vel.new_tensor([
            {"hip": .5, "thigh": .5, "calf": .125, "foot": 0.}[name.split("_")[1]]
            for name in env.joint_names])

    def begin_step(self, actions):
        self.dq = self.env.dof_vel
        self.squares = torch.zeros_like(self.dq)
        self.work = self.dq.new_zeros(len(self.dq))

    def before_substep(self):
        self.torque = self.env.robot.get_dofs_control_force(self.env.joint_dof_idx).clone()

    def after_substep(self):
        dq = self.env.robot.get_dofs_velocity(self.env.joint_dof_idx)
        self.squares.addcmul_(self.torque, self.torque)
        self.work += (self.torque * (self.dq + dq) * .5).relu().sum(1) * self.env.cfg.sim.dt
        self.dq = dq

    def contacts(self, contacts):
        pass

    def capture(self):
        return dict(leg_load_nm2=(self.squares * self.weights).sum(1) / self.env.cfg.control.decimation,
                    positive_work_j=self.work)


def case_metrics(data, env, i, start, *, rolling=False):
    ok = data['valid'][:, i].astype(bool)
    d = {key: value[ok, i] for key, value in data.items()}
    result = dict(valid_steps=len(d['phase']), failed=bool(d['failure'].any()), fallen=bool(d['fallen'].any()),
                  nonfinite=bool(d['nonfinite'].any()))
    failed_phases = d['phase'][d['failure'].astype(bool)]
    # A fall, reset or rejected action must not supply a successful recontact.
    d = {k: v[~d['failure'].astype(bool)] for k, v in d.items()}
    events = physical_steps(d, env.dt)
    hip, wheels = env.hip_indices, env.wheel_action_indices
    bounds = (env.action_limits.cpu().numpy() if hasattr(env, 'action_limits')
              else np.full(len(env.leg_action_indices) + len(wheels), env.cfg.normalization.clip_actions))
    reference = env.default_dof_pos[0, hip].cpu().numpy()
    hip_error = d['dof_pos'][:, hip] - reference
    outside = outside_stand_limits(d['base_ang_vel'], d['rpy'], hip_error, d['ground_normal_z'])
    initial_hip_error = start['q'][i, hip] - reference
    result['initial_hip_error_rad'] = initial_hip_error.tolist()
    result['initial_base_xyz_m'] = start['pos'][i].tolist()
    for phase, name in enumerate(('takeover', 'command', 'transition' if rolling else 'release')):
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
                     any_wheel_clipped_fraction=float((abs(d['raw_actions'][use][:, wheels]) >= bounds[wheels]-1e-6).any(1).mean()),
                     loaded_scrub_rms_m_s=float(np.sqrt(np.mean(scrub**2))) if len(scrub) else None,
                     min_base_clearance_m=float(d['base_clearance'][use].min()),
                     recovery_s=float(recover.sum()*env.dt),
                     posture_correction_s=float(d['posture_correction'][use].sum()*env.dt),
                     catching_s=float(d['balance_catch'][use].sum()*env.dt))
        legs = env.leg_action_indices
        targets = d['applied_actions'][use][:, legs] * env.action_scale[0, legs].cpu().numpy()
        final = slice(-round(1 / env.dt), None)
        speed, torque = d['dof_vel'][use][:, legs], d['torques'][use][:, hip]
        stats['leg_clipped_fraction'] = float((abs(d['raw_actions'][use][:, legs]) >= bounds[legs]-1e-6).mean())
        if 'positive_work_j' in d and not stats['censored'] and len(velocity) >= round(1 / env.dt):
            actual = np.column_stack((velocity[:, :2], rates[:, 2]))[final]
            tracking = actual - d['commands'][use][final]
            work = float(d['positive_work_j'][use][final].sum())
            distance = float(np.linalg.norm(np.diff(pos[:, :2], axis=0)[final], axis=1).sum())
            stats.update(final_mae_vx_vy_yaw=np.abs(tracking).mean(0).tolist(),
                         final_leg_load_nm2=float(d['leg_load_nm2'][use][final].mean()),
                         final_positive_work_j=work, final_path_m=distance,
                         final_positive_j_per_m=work / distance if distance >= .05 else None)
        stats['phase_actuation'] = actuator_window(targets, speed, torque, env.dt)
        stats['final_second_actuation'] = actuator_window(targets[final], speed[final], torque[final], env.dt)
        if not d['commands'][use].any():
            stats['after_last_landing'] = post_landing_hip_load(events, d['torques'][:, hip], env.dt,
                                                               sample[0], sample[-1] + 1)
        if phase == 0:
            initial_offset = start['q'][i, legs] - env.default_dof_pos[0, legs].cpu().numpy()
            stats['first_leg_target_minus_initial_q_rad'] = (targets[0] - initial_offset).tolist()
        if 'catch_outside_disturbance' in d:
            stats['catch_outside_disturbance_s'] = float(d['catch_outside_disturbance'][use].sum()*env.dt)
        if 'estimator_error_m_s' in d:
            err = d['estimator_error_m_s'][use]
            stats['estimator_bias_m_s'] = err.mean(0).tolist()
            stats['estimator_rmse_m_s'] = np.sqrt((err**2).mean(0)).tolist()
        stationary = not d['commands'][use].any()
        if stationary:
            offset_load = (load > 8) & (abs(actual_error) > HIP_OFFSET_RAD)
            offset_scrub = d['wheel_contact_lateral_speed'][use][offset_load]
            stats['offset_hip_loaded_scrub_rms_m_s'] = float(np.sqrt(np.mean(offset_scrub**2))) if len(offset_scrub) else None
            stats.update(stand_paths(pos, velocity, rates[:, 2], outside[use], env.dt))
            stats.update(stand_outcome(velocity, rates[:, 2], outside[use], env.dt, stats['censored']))
            prior = hip_error[sample[0] - 1] if sample[0] else initial_hip_error
            gain = -np.diff(abs(np.vstack((prior, actual_error))), axis=0)
            # Attribute signed joint recovery to the wheel load seen at the end of each tick.
            stats['hip_error_reduction_by_load_rad'] = {
                band: (gain * mask).sum(axis=0).tolist() for band, mask in (
                    ('loaded', load > 8), ('unloaded', load < 6), ('transition', (load >= 6) & (load <= 8)))}
            final = slice(-round(1/env.dt), None)
            roll, pitch = d['rpy'][use][final, :2].T
            tilt = np.arccos(np.clip(np.cos(roll) * np.cos(pitch), -1., 1.))
            # Sagittal reflection negates hip angles within each left/right pair.
            mirror_error = actual_error[final, ::2] + actual_error[final, 1::2]
            stats['final_base_tilt_rms_deg'] = float(np.rad2deg(np.sqrt(np.mean(tilt**2))))
            stats['final_hip_mirror_rms_rad'] = float(np.sqrt(np.mean(mirror_error**2)))
            stats['final_wheel_speed_rms_rad_s'] = float(np.sqrt(np.mean(d['dof_vel'][use][final, wheels]**2)))
            stats['final_clock_amplitude_mean'] = float(d['clock_amplitude'][use][final].mean())
            stats['final_drift_path_m'] = float(np.linalg.norm(np.diff(pos[:, :2], axis=0)[final], axis=1).sum())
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
        stats.update(completed_steps=len(steps),
                     posture_correction_steps=sum(e['posture'] for e in steps),
                     catching_steps=sum(e['catch'] for e in steps),
                     steps_by_wheel={s: sum(e['wheel'] == s for e in steps) for s in SIDES},
                     censored_unloads=sum(e['censored'] for e in started),
                     median_apex_m=float(np.median([e['apex_m'] for e in steps])) if steps else None,
                     median_unloaded_s=float(np.median([e['unloaded_s'] for e in steps])) if steps else None,
                     max_recontact_n=max((e['recontact_n'] for e in steps), default=None),
                     unloaded_wheel_fraction=float((load < 6).mean()))
        if not rolling or stationary:
            stats.update(completed_zero_command_steps=sum(e['zero_command'] for e in steps),
                         zero_steps_with_hip_offset=len(reductions),
                         median_step_hip_error_reduction_rad=float(np.median(reductions)) if reductions else None)
        if not rolling or phase == 2 or stationary:
            stats['corrective_landings'] = corrective_landings(steps, d, hip_error, initial_hip_error, env.dt,
                                                              eligible=use if rolling and phase == 2 else None)
        if d['desired_swing'][use].any():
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
        if rolling and phase == 2:
            stats.update(rolling_outcome(d, use, hip_error, steps, env.dt, stats['censored']))
        result[name] = stats
    if rolling:
        return result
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
        result['stand_outcome'].update(stand_outcome(d['base_lin_vel'][window], d['base_ang_vel'][window, 2],
            outside[window], env.dt,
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
                amplitude = observation['policy'][:, -2:].norm(dim=1)
                raw = policy(screen_observation(env, observation))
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
                if "positive_work_j" in state:
                    values.update(positive_work_j=state["positive_work_j"], leg_load_nm2=state["leg_load_nm2"])
                values['clock_amplitude'] = amplitude
                values['ground_normal_z'] = env.ground_normal[:, 2]
                if 'catch_outside_disturbance' in state:
                    values['catch_outside_disturbance'] = state['catch_outside_disturbance']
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
    def tensor(value):
        return torch.as_tensor(value, device=env.device)

    rolling = args.eval_mode == 'rolling_transitions'
    if rolling:
        names, terrain, command, final_command = zip(*ROLLING_TRANSITIONS)
        kinds, friction = [0]*len(names), [1.]*len(names)
    else:
        names, kinds, terrain, friction, command = zip(*CASES)
        final_command = [(0., 0., 0.)]*len(names)
    env.reset_kind_override = tensor(kinds)
    env.terrain_reset_kind[:] = tensor(terrain)
    commands = tensor(command).float()
    zero = torch.zeros_like(commands)
    schedule = [(2., zero), (3., commands), (5., tensor(final_command).float())]
    push = [] if rolling else [names.index(name) for name in PUSHES]

    def apply_push(phase):
        if push and phase == 2:
            force = tensor([[0., lateral, 0.] for lateral, _ in PUSHES.values()])
            env.push_force[push, 0] = force
            env.push_torque[push, 0] = push_moment(force, tensor([height for _, height in PUSHES.values()]))
            env.push_steps_left[push] = round(.16 / env.cfg.sim.dt)

    sources = [args.velocity_source] if args.velocity_source else (['truth', 'estimated'] if enabled(env.cfg) else ['truth'])
    env.physics_diagnostics = EffortMeter(env)
    report = dict(metric_schema_version=4,
                  target_timing="Position and velocity targets are issued at the policy boundary before drive delay. "
                                "Load and work use applied torque after drive delay.",
                  effort_window="Last complete second per phase. Sum positive work from pre-step torque and midpoint speed. "
                                "Leg load is mean summed squared torque weighted .5/.5/.125 for hip/thigh/calf. "
                                "J/m requires at least 5 cm of horizontal path. No electrical or thermal model.",
                  cases=ROLLING_TRANSITIONS if rolling else CASES,
                  actuation_profile=args.screen_actuation, sensor_stress=args.screen_sensor_stress,
                  quiet_stand_filter=getattr(args, 'quiet_stand_filter', False),
                  leg_order=[env.joint_names[j] for j in env.leg_action_indices],
                  seed=args.seed if args.seed is not None else env.cfg.seed,
                  push_duration_s=.16 if push else 0., push_force_y_n_and_height_m=PUSHES if push else {},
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
                  settle_definition="Final 250 ms continuously at planar speed <= 0.02 m/s, absolute yaw rate <= 0.03 rad/s, "
                                    "roll/pitch rate norm <= 0.35 rad/s, tilt from vertical <= 0.13 rad and max actual "
                                    "hip error <= 0.06 rad plus half the local slope angle (allowance capped at 0.045 rad). "
                                    "Recovery path includes travel outside the physical hip/tilt/rate bounds. "
                                    "Training recovery flags are reported separately. Final drift is the last second of "
                                    "horizontal travel including recovery, independent of the training flags.",
                  results={})
    if env.cfg.config_version >= 12:
        report.update(simulated_leg_drive=dict(env.cfg.control.leg_drive),
                      leg_velocity_filter=env.cfg.velocity_estimator["leg_velocity_filter"])
    if rolling:
        report['step_definition'] = (
            "A loaded wheel unloads below 6 N for at least 40 ms, clears 8 mm and reloads above 8 N. "
            "Each step belongs to the command at unload onset. Transition counts exclude a swing already in progress.")
        report['corrective_landing_definition'] = (
            "The same wheel must carry more than 8 N after the switch, then complete a physical step. "
            "Its absolute hip error must exceed 0.06 rad at the switch and before unloading, and remain "
            "at least 0.015 rad below both values through 0.20 s after recontact during the new command.")
        report['settle_definition'] = "Applies to zero-command segments only. " + report['settle_definition']
    first = None
    trials = [(source, source) for source in sources]
    saved_clock = env.cfg.phase_observation_mode
    saved_guidance = env.cfg.phase_guidance
    same_clock = True
    if actors:
        report['paired_fixture'] = dict(actors=actors, environment_from='truth', manifest='manifest.json')
        trials.append(('comparison_truth', 'truth'))
        same_clock = all(actors['truth'][key] == actors['comparison_truth'][key]
                         for key in ('phase_observation_mode', 'posture_gate_rad'))
    for label, source in trials:
        if actors:
            actor = actors[label]
            env.cfg.phase_observation_mode = actor['phase_observation_mode']
            if actor['posture_gate_rad'] is not None:
                env.cfg.phase_guidance = dict(saved_guidance, posture_gate_rad=actor['posture_gate_rad'])
        env.set_fixed_command((0., 0., 0.))
        set_seed(report['seed'])
        pairs = [] if rolling else [(names.index('post_stand'), names.index('post_stand_friction_1.3'))]
        env.reset_pairs = pairs
        # Draw the physical reset from the same RNG stream used by nominal replay.
        # Then pad all history slots with the first stressed measurement at this boundary.
        if args.screen_sensor_stress:
            env.add_noise = False
        env.reset()
        if args.screen_sensor_stress:
            env.add_noise = True
            env.sensor_history.reset(env.all_env_ids)
            if getattr(env, 'quiet_sensors', None) is not None:
                env.quiet_sensors.reset(env.all_env_ids, env.common_step_counter)
            env.compute_observations()
        env.reset_pairs = []
        initial = [env.dof_pos, env.dof_vel, env.base_pos, env.base_quat, env.base_lin_vel, env.base_ang_vel,
                   env.phase[:, None]]
        physical = torch.cat([value.flatten(1) for value in initial], dim=1)
        for a, b in pairs:
            torch.testing.assert_close(physical[a], physical[b], rtol=0, atol=0)
        report['initial_physical_state_sha256'] = hashlib.sha256(physical.cpu().numpy().tobytes()).hexdigest()
        frames = [env.get_observations()['policy']]
        if enabled(env.cfg):
            frames.append(env.sensor_history.history)
        # All kinematics and nonclock actor inputs must match, even for different actor contracts.
        initial = torch.cat([physical, *(frame[..., :-2].flatten(1) for frame in frames)], dim=1)
        clocks = torch.cat([v[..., -2:].flatten(1) for v in frames], dim=1)
        # Under stress each physical case receives its own seeded sensor realization.
        # Repeated actor trials still match every case, including its initial noisy frames.
        for a, b in ([] if args.screen_sensor_stress else pairs):
            torch.testing.assert_close(initial[a], initial[b], rtol=0, atol=0)
            torch.testing.assert_close(clocks[a], clocks[b], rtol=0, atol=0)
        if first is None:
            first = initial, clocks
            report['initial_nonclock_state_sha256'] = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
        else:
            torch.testing.assert_close(initial, first[0], rtol=0, atol=0)
            if same_clock:
                torch.testing.assert_close(clocks, first[1], rtol=0, atol=0)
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
        report['results'][label] = {name: case_metrics(data, env, i, start, rolling=rolling) for i, name in enumerate(names)}
    env.cfg.phase_observation_mode = saved_clock
    env.cfg.phase_guidance = saved_guidance
    write_json(out / 'metrics.json', report)
    print(f"Recorded {len(names)} {args.eval_mode} cases for {', '.join(report['results'])} in {out / 'metrics.json'}", flush=True)
    return report
