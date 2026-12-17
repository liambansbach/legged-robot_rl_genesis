"""Replay synchronized 50 Hz quiet measurements on simulated Go2-W proprioception."""

import numpy as np
import torch
from scipy.signal import detrend


class QuietSensors:
    def __init__(self, path, joints, num_envs, device, velocity_error=None, *, session_dq_bias=False):
        sides = ('FR', 'FL', 'RR', 'RL')
        motor_order = [f'{s}_{j}_joint' for s in sides for j in ('hip', 'thigh', 'calf')]
        motor_order += [f'{s}_foot_joint' for s in sides]
        order = [motor_order.index(j) for j in joints]
        self.legs = [i for i, j in enumerate(joints) if not j.endswith('_foot_joint')]
        with np.load(path, allow_pickle=False) as trace:
            gyro = trace['incident_gyro']
            gravity = trace['incident_gravity']
            tilt = np.stack((np.arctan2(-gravity[:, 1], -gravity[:, 2]),
                             np.arcsin(gravity[:, 0])), axis=1)
            q = trace['incident_q'][:, order][:, self.legs]
            dq = trace['incident_dq'][:, order]
            # Detrend each channel; retain its time order and cross-channel alignment.
            residual = detrend(np.column_stack((gyro, tilt, q, dq)), axis=0)
            sessions = ('incident', 'june', 'july')
            biases = [np.median(trace[s + '_gyro'], axis=0) for s in sessions]
            # Detrending removes the mean. Restore it from the same recording as
            # the gyro bias. Quantized dq can have a very different median.
            dq_bias = ([trace[s + '_dq'].mean(axis=0)[order] for s in sessions]
                       if session_dq_bias else np.median(dq, axis=0))
        def tensor(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

        self.residual = tensor(residual)
        self.gyro_bias = tensor(biases)
        self.dq_bias = tensor(dq_bias)
        # A separate bounded sensitivity prior for moving encoders. Its envelope
        # uses the existing noise scales; quiet scatter alone cannot identify it.
        joint_residual = self.residual[:, 5:]
        self.moving = (joint_residual / (3 * joint_residual.std(dim=0).clamp_min(1e-8))).clamp(-1, 1)
        self.offset = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.session = torch.zeros_like(self.offset)
        self.velocity_error = velocity_error is not None
        if self.velocity_error:
            self.bias_limit = tensor(velocity_error['episode_bias'])
            self.noise_limit = tensor(velocity_error['tick_noise'])
            if any(x.shape != (3,) or not torch.isfinite(x).all() or (x < 0).any()
                   for x in (self.bias_limit, self.noise_limit)):
                raise ValueError("Body velocity bias and noise need three finite nonnegative limits in m/s")
            self.velocity_bias = torch.zeros(num_envs, 3, device=device)
            self.velocity_noise = torch.zeros_like(self.velocity_bias)
            self.velocity_tick = -1

    def reset(self, ids, tick):
        self.offset[ids] = torch.randint(len(self.residual), (len(ids),), device=self.offset.device) - tick
        self.session[ids] = torch.randint(len(self.gyro_bias), (len(ids),), device=self.offset.device)
        if self.velocity_error:
            self.velocity_bias[ids] = self.velocity_bias.new_empty((len(ids), 3)).uniform_(-1., 1.) * self.bias_limit
            if self.velocity_tick == tick:
                # Another environment already acquired this boundary.
                self.velocity_noise[ids] = self.velocity_noise.new_empty((len(ids), 3)).uniform_(-1., 1.)

    def observe(self, clean, tick, noise_scale, scales, level):
        index = (tick + self.offset) % len(self.residual)
        gyro, tilt, q, dq = self.residual[index].split((3, 2, 12, 16), dim=1)
        measured = clean.clone()
        if self.velocity_error:
            if self.velocity_tick != tick:
                self.velocity_noise.uniform_(-1., 1.)
                self.velocity_tick = tick
            measured[:, :3] += (self.velocity_bias + self.velocity_noise * self.noise_limit) * (level * scales.lin_vel)
        measured[:, 3:6] += (self.gyro_bias[self.session] + gyro) * (level * scales.ang_vel)
        # Small body-axis attitude residual; rotation preserves the gravity norm.
        roll, pitch = (level * tilt).unbind(dim=1)
        x, y, z = clean[:, 6:9].unbind(dim=1)
        x1 = pitch.cos() * x - pitch.sin() * z
        z1 = pitch.sin() * x + pitch.cos() * z
        measured[:, 6:9] = torch.stack((x1, roll.cos()*y + roll.sin()*z1,
                                        -roll.sin()*y + roll.cos()*z1), dim=1)
        measured[:, 12:24] += level * scales.dof_pos * q
        bias = self.dq_bias if self.dq_bias.ndim == 1 else self.dq_bias[self.session]
        measured[:, 24:40] += level * scales.dof_vel * (bias + dq)
        speed = (clean[:, 24:40] / scales.dof_vel).abs().clamp(max=1.)
        motion = torch.cat((speed[:, self.legs], speed), dim=1)
        other = (index + len(self.moving) // 2) % len(self.moving)
        measured[:, 12:40] += motion * noise_scale[12:40] * self.moving[other]
        return measured
