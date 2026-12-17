"""Observable diagonal phase targets and small dimensionless reward kernels."""

import math
import torch


POSTURE_CLOCK_MODES = ('command_or_posture', 'command_or_rolling_posture')


def huber(error):
    magnitude = error.abs()
    return torch.where(magnitude <= 1, .5 * error.square(), magnitude - .5)


def broad_precision_tracking(error, broad_scale, precision_scale, beta, precision_kernel='absolute_exponential'):
    """Dimensionless reward rate; axis weight and policy dt belong to the accumulator."""
    normalized = error / precision_scale
    if precision_kernel == 'absolute_exponential':
        exponent = -normalized.abs()  # Continuous value, with a cusp at zero.
    elif precision_kernel == 'gaussian':  # Saved schema2 semantics, not a training preset.
        exponent = -.5 * normalized.square()
    else:
        raise ValueError(f"Unknown tracking precision kernel: {precision_kernel}")
    return 1 - huber(error / broad_scale) - beta * (-torch.expm1(exponent))


def reference_pose_activation(commands, lateral_full, yaw_full, stepping_fraction):
    """Smooth requested-motion relaxation, including small lateral commands."""
    # A smooth union avoids the derivative kink of max at equal axis demands.
    lateral = (commands[:, 1].abs() / lateral_full).clamp(0, 1)
    yaw = (commands[:, 2].abs() / yaw_full).clamp(0, 1)
    lateral = lateral.square() * (3 - 2 * lateral)
    yaw = yaw.square() * (3 - 2 * yaw)
    relaxation = 1 - (1 - lateral) * (1 - yaw)
    return 1 - (1 - stepping_fraction) * relaxation


def reference_pose_error(actual_legs, reference_legs, scales, commands, cfg):
    """Actual P-joint pose only; wheel angles, actions and support targets are absent."""
    activation = reference_pose_activation(commands, cfg['lateral_full_m_s'],
                                          cfg['yaw_full_rad_s'], cfg['stepping_fraction'])
    return activation * huber((actual_legs - reference_legs) / scales).mean(dim=1)


def demand(commands):
    lateral = ((commands[:, 1].abs() - .01) / .04).clamp(0, 1)
    yaw = ((commands[:, 2].abs() - .10) / .15).clamp(0, 1)
    value = torch.maximum(lateral, yaw)
    return value.square() * (3 - 2 * value)


def posture_clock_state(phase, commands, hip_error, previous, guidance, dt, mode='command_or_posture',
                        *, correction_limit_ticks=None):
    """Return [amplitude, correction ticks, quiet ticks, optional retry ticks] for the next action.

    The prior state belongs to the last executed action. Re-reading a boundary with
    a new command therefore cannot advance the timer. Hip offsets are measured radians.
    The optional cutoff lets simulation experiments isolate the clock duration for a frozen actor.
    """
    low, high = guidance['posture_gate_rad']
    error = hip_error.abs().amax(dim=1)
    ramp = ((error - low) / (high - low)).clamp(0, 1)
    motion = demand(commands)
    if mode == 'command_or_rolling_posture':
        eligible = motion == 0  # Wheels can roll in either direction without requesting a step.
    elif mode == 'command_or_posture':
        eligible = (commands == 0).all(dim=1)
    else:
        raise ValueError(f"Unknown posture clock mode: {mode}")
    limit = round(2 * guidance['period_s'] / dt) if correction_limit_ticks is None else correction_limit_ticks
    rearm = math.ceil(.5 * guidance['period_s'] / dt)
    quiet = (previous[:, 2] + 1).clamp_max(rearm) * (error <= low) * eligible
    elapsed = previous[:, 1]
    hold = round(guidance.get('posture_retry_s', 0.) / dt)
    if hold:
        # Saturation latches the retry until the ordinary clock rearms.
        prior = previous[:, 3]
        stalled = (commands[:, :3] == 0).all(dim=1) & (elapsed >= limit) & (error >= high)
        wait = torch.where(prior < hold, (prior + 1) * stalled, prior)
        elapsed = torch.where((prior < hold) & (wait == hold), 0., elapsed)
        wait = wait * eligible * (quiet < rearm)
    correction = ramp.square() * (3 - 2 * ramp) * (elapsed < limit)
    # Diagonals overlap in stance twice per period. Finish an active swing before
    # reducing its amplitude, even if the offset clears or the two-cycle budget expires.
    half_phase = (phase + guidance['offsets']['FL_foot'] + 1e-6).remainder(.5)
    swing = half_phase > guidance['stance_fraction'] - .5 + 2e-6
    amplitude = torch.maximum(motion, eligible * torch.maximum(correction, previous[:, 0] * swing))
    elapsed = (elapsed + ((elapsed > 0) | (ramp > 0))).clamp_max(limit) * eligible * (quiet < rearm)
    state = (amplitude, elapsed, quiet)
    return torch.stack((*state, wait) if hold else state, dim=1)


def clock_observation(phase, commands, mode="unconditional", amplitude=None):
    """Raw clock entries before empirical normalization; the latent clock is unchanged."""
    angle = 2 * torch.pi * phase
    clock = torch.stack((angle.sin(), angle.cos()), dim=-1)
    if mode == "command_demand":
        return demand(commands)[:, None] * clock
    if mode in POSTURE_CLOCK_MODES and amplitude is not None:
        return amplitude[:, None] * clock
    if mode != "unconditional":
        raise ValueError(f"Unknown phase observation mode: {mode}")
    return clock


def targets(phase, commands, offsets, stance_fraction, apex, amplitude=None):
    """Smooth swing envelope; all four stance during the diagonal overlap."""
    local = (phase[:, None] + offsets) % 1
    progress = ((local - stance_fraction) / (1 - stance_fraction)).clamp(0, 1)
    envelope = torch.sin(torch.pi * progress).square() * (local >= stance_fraction)
    if amplitude is None:
        amplitude = demand(commands)
    swing = amplitude[:, None] * envelope
    return swing, apex * swing


def clearance_error(actual, desired, length_scale, upper=None):
    """Charge missed clearance under load; a helper wheel may lift within its envelope."""
    error = actual - desired if upper is None else (desired - actual).relu() + (actual - upper).relu()
    return huber(error / length_scale).mean(dim=1)


def corrective_clearance_error(height, load, target, length_scale, contact_threshold, nominal_load,
                               unload_share, stance_weight):
    """Cost of the best single-wheel correction, independent of the gait clock.

    Shifting weight off the selected wheel earns partial progress before lift-off.
    Full progress requires unloaded clearance. Other wheels may catch the base.
    """
    unloaded = (1 - load / contact_threshold).clamp(0., 1.)
    lift = torch.minimum(height.clamp_min(0.), target) * unloaded
    needed = target.amax(dim=1, keepdim=True)
    planted = huber(height / length_scale)
    other_feet = planted.sum(dim=1, keepdim=True) - planted
    stance = other_feet + huber((height - lift) / length_scale)
    weight_shift = (1 - load / nominal_load).clamp(0., 1.)
    progress = lift + unload_share * weight_shift * (target - lift)
    shortfall = huber((needed - progress) / length_scale)
    return (stance_weight[:, None] * stance + shortfall).amin(dim=1) / height.shape[1]


def support_error(loads, desired_swing, nominal_load, swing_envelope=None):
    normalized = loads.clamp_min(0) / nominal_load
    stance = 1 - (desired_swing if swing_envelope is None else swing_envelope)
    return (desired_swing * normalized.clamp(max=2).square()
            + stance * torch.relu(.2 - normalized).square()).mean(dim=1)


def corridor_error(dx, reference, desired_swing, stance_tolerance, swing_tolerance, length_scale):
    tolerance = stance_tolerance + (swing_tolerance - stance_tolerance) * desired_swing
    return huber(torch.relu((dx - reference).abs() - tolerance) / length_scale).mean(dim=1)


def step_demand(commands):
    """Unsmoothed demand for command-hold eligibility and diagnostic bins."""
    lateral = ((commands[:, 1].abs() - 0.01) / 0.04).clamp(0, 1)
    yaw = ((commands[:, 2].abs() - 0.10) / 0.15).clamp(0, 1)
    return torch.maximum(lateral, yaw)


def project_log_std(optimizer, distribution):
    """Project only raw Gaussian parameters, retaining native Adam moments and LR."""
    if distribution.std_type != "log":
        raise ValueError("Go2-W requires log std")
    def project(*_):
        with torch.no_grad():
            distribution.log_std_param.clamp_(*distribution.log_std_range)
    return optimizer.register_step_post_hook(project)
