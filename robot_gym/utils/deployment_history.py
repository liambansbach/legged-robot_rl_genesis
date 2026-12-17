"""Portable NumPy history and policy-rate clocks; no Genesis/RSL-RL imports.

Copy alongside an exported policy. Feed scaled features in contract order at each
genuine policy boundary. Sensors are already acquired/delayed upstream; this class
does not invent samples. Commands arriving between boundaries refresh live slots.
"""

import numpy as np


class PolicyHistory:
    def __init__(self, batch, length, features, live_indices, *, leg_dq_columns=(), leg_velocity_filter=0.):
        self.values = np.zeros((batch, length, features), dtype=np.float32)
        self.valid = np.zeros(batch, dtype=bool)
        self.live_indices = live_indices
        self.leg_dq = list(leg_dq_columns)
        self.leg_weight = leg_velocity_filter
        if not 0 <= self.leg_weight < 1 or (self.leg_weight and not self.leg_dq):
            raise ValueError("Expected a leg filter weight in [0,1) and the corresponding velocity columns")

    def reset(self, ids):
        self.valid[ids] = False

    def append(self, frame):
        frame = np.asarray(frame, dtype=np.float32)
        if self.leg_weight:
            frame = frame.copy()
            raw = frame[:, self.leg_dq]
            frame[:, self.leg_dq] = np.where(self.valid[:, None],
                self.leg_weight * self.values[:, -1, self.leg_dq] + (1 - self.leg_weight) * raw, raw)
        self.values[:, :-1] = self.values[:, 1:].copy()
        self.values[:, -1] = frame
        self.values[~self.valid] = frame[~self.valid, None]
        self.valid[:] = True
        return self.values

    def refresh(self, frame):
        frame = np.asarray(frame, dtype=np.float32)
        # After a same-boundary selective reset this is a first real measurement,
        # not another policy tick. Valid rows retain their complete sensor history.
        self.values[~self.valid] = frame[~self.valid, None]
        self.valid[:] = True
        self.values[:, -1, self.live_indices] = frame[:, self.live_indices]
        return self.values


def limit_command(command, envelope):
    """Scale one body command [vx m/s, vy m/s, yaw rad/s] into its trained envelope.

    A single nonzero axis may use its single-axis range. Combined axes must stay in
    the mixed ranges and, if declared, satisfy |vx| + |vy| + lever_arm * |yaw| <= budget.
    One common factor keeps the commanded direction and turn radius.
    """
    command = np.asarray(command, dtype=np.float64)
    if command.shape != (3,) or not np.isfinite(command).all():
        raise ValueError("Body command must contain three finite values: vx, vy, yaw")
    active = command != 0
    mixed = active.sum() > 1
    ranges = np.asarray(envelope['mixed_ranges' if mixed else 'single_axis_ranges'], dtype=np.float64)
    if ranges.shape != (3, 2) or not np.isfinite(ranges).all():
        raise ValueError("Command envelope needs a finite lower and upper bound for each axis")
    if ((ranges[:, 0] > 0) | (ranges[:, 1] < 0)).any():
        raise ValueError("Command envelope ranges must contain zero")
    bound = np.where(command > 0, ranges[:, 1], -ranges[:, 0])
    magnitude = np.abs(command)
    scale = min([1.] + [b / m for b, m in zip(bound[active], magnitude[active])])
    budget = envelope.get('mixed_wheel_budget_m_s')
    if mixed and budget is not None:
        lever = envelope['yaw_lever_arm_m']
        if not (np.isfinite(budget) and budget > 0 and np.isfinite(lever) and lever >= 0):
            raise ValueError("Mixed command budget must be positive and the yaw lever nonnegative and finite")
        demand = magnitude[0] + magnitude[1] + lever * magnitude[2]
        scale = min(scale, budget / demand)
    return tuple(float(v) for v in command * scale)


def _command_demand(commands, axes, thresholds):
    limits = np.asarray(thresholds)
    demands = np.clip((abs(commands[:, axes]) - limits[:, 0]) / (limits[:, 1] - limits[:, 0]), 0, 1)
    demand = demands.max(axis=-1)
    return demand**2 * (3 - 2*demand)


def phase_features(phase, commands, axes, thresholds):
    """Command-only clock for published Go2-W actors."""
    angle = 2*np.pi*phase
    return np.stack((np.sin(angle), np.cos(angle)), axis=-1) * _command_demand(commands, axes, thresholds)[:, None]


def posture_phase_features(phase, commands, hip_error, previous, guidance, policy_dt):
    """Return two clock slots and next [amplitude, used ticks, quiet ticks, optional retry ticks].

    hip_error is the four received encoder positions minus their references in rad.
    Start each trajectory with zeros in previous. Commit next only after issuing
    the action; refreshing a command at the same boundary reuses previous.
    """
    mode = guidance.get('observation_mode', 'command_or_posture')
    rolling = mode == 'command_or_rolling_posture'
    thresholds = [[.01, .05], [.10, .25]]
    if rolling:
        # A float64 driver command may round onto the actor's float32 deadband.
        commands = np.asarray(commands, dtype=np.float32)
        hip_error = np.asarray(hip_error, dtype=np.float32)
        thresholds = np.asarray(thresholds, dtype=np.float32)
    low, high = guidance['posture_gate_rad']
    error = np.max(np.abs(hip_error), axis=1)
    ramp = np.clip((error - low) / (high - low), 0, 1)
    motion = _command_demand(commands, [1, 2], thresholds)
    if rolling:
        eligible = motion == 0
    elif mode == 'command_or_posture':
        eligible = (commands == 0).all(axis=1)
    else:
        raise ValueError(f"Unknown posture clock mode: {mode}")
    limit = round(2 * guidance['period_s'] / policy_dt)
    rearm = int(np.ceil(.5 * guidance['period_s'] / policy_dt))
    quiet = np.minimum(previous[:, 2] + 1, rearm) * (error <= low) * eligible
    elapsed = previous[:, 1]
    hold = round(guidance.get('posture_retry_s', 0.) / policy_dt)
    if hold:
        prior = previous[:, 3]
        stalled = (commands[:, :3] == 0).all(axis=1) & (elapsed >= limit) & (error >= high)
        wait = np.where(prior < hold, (prior + 1) * stalled, prior)
        elapsed = np.where((prior < hold) & (wait == hold), 0., elapsed)
        wait = wait * eligible * (quiet < rearm)
    correction = ramp**2 * (3 - 2*ramp) * (elapsed < limit)
    half_phase = (phase + guidance['offsets']['FL_foot'] + 1e-6) % .5
    swing = half_phase > guidance['stance_fraction'] - .5 + 2e-6
    amplitude = np.maximum(motion, eligible * np.maximum(correction, previous[:, 0] * swing))
    elapsed = np.minimum(elapsed + ((elapsed > 0) | (ramp > 0)), limit) * eligible * (quiet < rearm)
    angle = 2*np.pi*phase
    clock = np.stack((np.sin(angle), np.cos(angle)), axis=-1) * amplitude[:, None]
    state = (amplitude, elapsed, quiet)
    return clock, np.stack((*state, wait) if hold else state, axis=1)


def check_package(directory, torchscript=True, samples_file='parity_samples.npz'):
    """Check ORT against saved eager outputs; optionally also check TorchScript."""
    import json
    from pathlib import Path
    import onnxruntime as ort
    path = Path(directory)
    contract = json.loads((path / 'contract.json').read_text(encoding='utf-8'))
    data = np.load(path / samples_file, allow_pickle=False)
    history = data['histories']
    model = None
    if torchscript:
        import torch
        model = torch.jit.load(str(path / 'estimated_policy.pt')).eval()
    session = ort.InferenceSession(str(path / 'policy.onnx'), providers=['CPUExecutionProvider'])
    maxima = [0., 0.]
    for start in range(0, len(history), 256):
        frame = history[start:start+256]
        actual = session.run(None, {'history': frame})
        if 'expected_actions' in data:
            expected = [data[k][start:start+256] for k in ('expected_actions', 'expected_velocity')]
        elif model is not None:  # Earlier interface-3 exports did not save eager outputs.
            with torch.no_grad():
                expected = [x.numpy() for x in model(torch.from_numpy(frame))]
        else:
            raise ValueError('This older export needs PyTorch or a fresh export with reference outputs')
        for i, (a, b) in enumerate(zip(expected, actual)):
            np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)
            maxima[i] = max(maxima[i], float(abs(a-b).max()))
        if model is not None:
            with torch.no_grad():
                for a, b in zip(expected, model(torch.from_numpy(frame))):
                    np.testing.assert_allclose(a, b.numpy(), atol=2e-5, rtol=2e-5)
    reset = data['reset']
    time, batch = reset.shape
    sequence = history.reshape(time, batch, *history.shape[1:])
    state = PolicyHistory(batch, history.shape[1], history.shape[2],
                          contract['estimator']['features']['live_feature_indices'])
    history_error = 0.
    for t in range(time):
        state.reset(np.flatnonzero(reset[t]))
        rebuilt = state.append(sequence[t, :, -1])
        if reset[t].any():
            # Recorded first sensor acquisition, before same-boundary command refresh.
            state.values[reset[t]] = data['reset_frames'][t, reset[t], None]
            state.refresh(sequence[t, :, -1])
        np.testing.assert_allclose(rebuilt, sequence[t], atol=1e-6, rtol=0.)
        history_error = max(history_error, float(abs(rebuilt-sequence[t]).max()))
    result = dict(samples=len(history), action_max_error=maxima[0], velocity_max_error=maxima[1],
                  history_max_error=history_error, reset_samples=int(reset.sum()))
    for field in contract['estimator']['features']['fields']:
        if field['name'] == 'previous_issued_clipped_action':
            actions = history[:, -1, field['start']:field['stop']]
            result['clipped_history_samples'] = int((abs(actions) >= np.asarray(contract['action_bound'])-1e-6).any(1).sum())
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', help='Directory containing the interface-3 export')
    parser.add_argument('--no-torch', action='store_true', help='Check ORT against saved eager outputs only')
    args = parser.parse_args()
    check_package(args.directory, torchscript=not args.no_torch)
