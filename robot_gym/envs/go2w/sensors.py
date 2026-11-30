"""Replay synchronized 50 Hz quiet measurements on simulated Go2-W proprioception."""

import numpy as np
import torch
from scipy.signal import detrend


class QuietSensors:
    def __init__(self, path, joints, num_envs, device):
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
            biases = [np.median(trace[session + '_gyro'], axis=0) for session in ('incident', 'june', 'july')]
        def tensor(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

        self.residual = tensor(residual)
        self.gyro_bias = tensor(biases)
        self.dq_bias = tensor(np.median(dq, axis=0))
        # A separate bounded sensitivity prior for moving encoders. Its envelope
        # uses the existing noise scales; quiet scatter alone cannot identify it.
        joint_residual = self.residual[:, 5:]
        self.moving = (joint_residual / (3 * joint_residual.std(dim=0).clamp_min(1e-8))).clamp(-1, 1)
        self.offset = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.session = torch.zeros_like(self.offset)

    def reset(self, ids, tick):
        self.offset[ids] = torch.randint(len(self.residual), (len(ids),), device=self.offset.device) - tick
        self.session[ids] = torch.randint(len(self.gyro_bias), (len(ids),), device=self.offset.device)

    def observe(self, clean, tick, noise_scale, scales, level):
        index = (tick + self.offset) % len(self.residual)
        gyro, tilt, q, dq = self.residual[index].split((3, 2, 12, 16), dim=1)
        measured = clean.clone()
        measured[:, 3:6] += (self.gyro_bias[self.session] + gyro) * (level * scales.ang_vel)
        # Small body-axis attitude residual; rotation preserves the gravity norm.
        roll, pitch = (level * tilt).unbind(dim=1)
        x, y, z = clean[:, 6:9].unbind(dim=1)
        x1 = pitch.cos() * x - pitch.sin() * z
        z1 = pitch.sin() * x + pitch.cos() * z
        measured[:, 6:9] = torch.stack((x1, roll.cos()*y + roll.sin()*z1,
                                        -roll.sin()*y + roll.cos()*z1), dim=1)
        measured[:, 12:24] += level * scales.dof_pos * q
        measured[:, 24:40] += level * scales.dof_vel * (self.dq_bias + dq)
        speed = (clean[:, 24:40] / scales.dof_vel).abs().clamp(max=1.)
        motion = torch.cat((speed[:, self.legs], speed), dim=1)
        other = (index + len(self.moving) // 2) % len(self.moving)
        measured[:, 12:40] += motion * noise_scale[12:40] * self.moving[other]
        return measured
