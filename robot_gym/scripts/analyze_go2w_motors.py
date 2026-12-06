"""Summarize leg motion, torque and temperature over a window of Unitree motor telemetry."""

import argparse
import json
from pathlib import Path

import numpy as np


# Unitree LowState/LowCmd slots 0..11. Policy tensors use a different order.
LEGS = [f"{side}_{joint}" for side in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")]


def read_bag(path, state_topic, command_topic, start, end):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    storage = {".mcap": "mcap", ".db3": "sqlite3"}.get(path.suffix, "")
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=storage),
                rosbag2_py.ConverterOptions("", ""))
    topics = reader.get_all_topics_and_types()

    def select(requested, msg_type, required):
        names = [topic.name for topic in topics if topic.type == "unitree_go/msg/" + msg_type]
        if requested in names:
            return requested
        if requested is None and len(names) == 1:
            return names[0]
        if not required and requested is None and not names:
            return None
        raise ValueError(f"Select a {msg_type} topic from {names}, received {requested!r}")

    state = select(state_topic, "LowState", True)
    command = select(command_topic, "LowCmd", False)
    if not reader.has_next():
        raise ValueError("Empty ROS bag")
    origin = reader.read_next()[2]
    reader.set_filter(rosbag2_py.StorageFilter(topics=[name for name in (state, command) if name]))
    reader.seek(origin)
    types = {t.name: get_message(t.type) for t in topics if t.name in (state, command)}
    states, held, commands = [], None, []

    while reader.has_next():
        topic, raw, stamp = reader.read_next()
        t = (stamp - origin) * 1e-9
        if t > end:
            break
        if t < start and topic != command:
            continue
        msg = deserialize_message(raw, types[topic])
        if topic == state:
            motors = msg.motor_state[:12]
            row = [[m.q, m.dq, m.tau_est, m.temperature] for m in motors]
            states.append((t, np.asarray(row, dtype=np.float32)))
        else:
            motors = msg.motor_cmd[:12]
            row = np.asarray([[m.q, m.kp, m.kd] for m in motors], dtype=np.float32)
            if t < start:
                held = (t, row)
            else:
                commands.append((t, row))
    if len(states) < 2:
        raise ValueError("Fewer than two LowState messages in the requested window")
    data = {"s": np.array([t for t, _ in states])}
    fields = np.stack([x for _, x in states], axis=0)
    for i, key in enumerate(("q", "dq", "tau_est", "temperature")):
        data[key] = fields[:, :, i]
    if held is not None:
        commands.insert(0, held)
    if commands:
        data["command_s"] = np.array([t for t, _ in commands])
        fields = np.stack([x for _, x in commands], axis=0)
        for i, key in enumerate(("c_q", "c_kp", "c_kd")):
            data[key] = fields[:, :, i]
    return data


def summarize(data, start, end):
    times = np.asarray(data["s"])
    use = (times >= start) & (times <= end)
    t = times[use]
    dt = np.diff(t)
    if len(t) < 2 or (dt < 0).any() or t[-1] <= t[0]:
        raise ValueError("Need a window with increasing LowState recording times")
    # Time-weight averages so a burst of messages doesn't dominate the result.
    weights = dt / dt.sum()
    def mean(x):
        return weights @ x[:-1]

    q, dq, tau, temp = [np.asarray(data[k])[use, :12] for k in ("q", "dq", "tau_est", "temperature")]
    torque_mean = mean(tau)
    velocity_rms = np.sqrt(mean(dq**2))
    torque_rms = np.sqrt(mean(tau**2))
    ripple = np.sqrt(mean((tau - torque_mean)**2))
    result = dict(state_window_s=[float(t[0]), float(t[-1])], state_samples=len(t),
                  state_gap_ms_p50_p99_max=(1000 * np.quantile(dt, [.5, .99, 1])).tolist(), legs={})
    # Compare measured encoder displacement at the policy rate with the drive's reported dq.
    # Interpolate only between received samples at most one policy tick apart.
    period = .02
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) / period)) + 1) * period
    left = np.searchsorted(t, grid, side="right") - 1
    right = np.minimum(left + 1, len(t) - 1)
    span = t[right] - t[left]
    age = grid - t[left]
    fraction = np.divide(age, span, out=np.zeros_like(age), where=span > 0)
    q_grid = q[left] + fraction[:, None] * (q[right] - q[left])
    supported = (age < 1e-9) | (np.abs(t[right] - grid) < 1e-9) | ((span > 0) & (span <= period + 1e-9))
    pairs = supported[:-1] & supported[1:]
    result["encoder_rate_pairs_50hz"] = int(pairs.sum())
    encoder_rate = np.diff(q_grid, axis=0)[pairs] / period
    encoder_rms = np.sqrt(np.mean(encoder_rate**2, axis=0)) if len(encoder_rate) else None
    for j, name in enumerate(LEGS):
        result["legs"][name] = dict(dq_rms_rad_s=float(velocity_rms[j]), tau_est_mean_nm=float(torque_mean[j]),
                                    encoder_rate_50hz_rms_rad_s=float(encoder_rms[j]) if encoder_rms is not None else None,
                                    tau_est_rms_nm=float(torque_rms[j]), tau_est_ripple_rms_nm=float(ripple[j]),
                                    temp_start_c=float(temp[0, j]), temp_end_c=float(temp[-1, j]),
                                    temp_peak_c=float(temp[:, j].max()))
    if "command_s" not in data:
        return result
    ct = np.asarray(data["command_s"])
    if not len(ct) or not np.isfinite(ct).all() or (np.diff(ct) < 0).any():
        raise ValueError("Invalid LowCmd recording times")
    # Sample the last issued position on a 50 Hz grid. Repeated 200 Hz packets hold the same target.
    ci = np.searchsorted(ct, grid, side="right") - 1
    grid, ci = grid[ci >= 0], ci[ci >= 0]
    if not len(ci):
        return result
    si = np.searchsorted(t, grid, side="right") - 1
    target, kp, kd = [np.asarray(data[k])[ci, :12] for k in ("c_q", "c_kp", "c_kd")]
    result.update(command_grid_samples=len(ci), command_age_ms_p99=float(1000 * np.quantile(grid - ct[ci], .99)))
    for j, name in enumerate(LEGS):
        # Unitree uses a very large position sentinel for disabled position control.
        valid = (kp[:, j] > 0) & np.isfinite(target[:, j]) & (np.abs(target[:, j]) < 2 * np.pi)
        pairs = valid[1:] & valid[:-1]
        error = (target[valid, j] - q[si[valid], j])
        slew = np.diff(target[:, j])[pairs] / .02
        result["legs"][name].update(kp_range=[float(kp[:, j].min()), float(kp[:, j].max())],
                                    kd_range=[float(kd[:, j].min()), float(kd[:, j].max())],
                                    position_control_fraction=float(valid.mean()),
                                    first_paired_sample_s=float(grid[valid][0]) if error.size else None,
                                    first_target_minus_q_rad=float(error[0]) if error.size else None,
                                    q_error_rms_rad=float(np.sqrt(np.mean(error**2))) if error.size else None,
                                    target_slew_rms_rad_s=float(np.sqrt(np.mean(slew**2))) if slew.size else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--start", type=float, default=0., help="Seconds from bag start or the audit time origin")
    parser.add_argument("--end", type=float, default=float("inf"))
    parser.add_argument("--state-topic", help="Choose the Unitree LowState topic if several are present")
    parser.add_argument("--command-topic", help="Choose the Unitree LowCmd topic if several are present")
    args = parser.parse_args()
    if args.input.suffix == ".npz":
        with np.load(args.input, allow_pickle=False) as data:
            result = summarize(data, args.start, args.end)
    else:
        data = read_bag(args.input, args.state_topic, args.command_topic, args.start, args.end)
        result = summarize(data, args.start, args.end)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
