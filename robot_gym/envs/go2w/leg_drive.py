"""Effective motor-side encoder response fitted to the 003 frequency response at 12–38 Hz."""

import math

import torch


class LegDrive:
    def __init__(self, env, settings):
        self.settings = settings
        self.legs, self.wheels = env.leg_action_indices, env.wheel_action_indices
        self.previous_targets = torch.zeros_like(env.actions)
        self.targets = torch.zeros_like(env.actions)
        self.delay = torch.zeros_like(env.action_delay_steps)
        self.dt = env.cfg.sim.dt
        self.decay = math.exp(-self.dt / settings["torque_mean_s"])
        self.nominal = torch.tensor([settings["kcj"][env.joint_names[i].split("_")[1]]
                                     for i in self.legs], device=env.device)
        self.limit = env.torque_limits[self.legs]
        self.wheel_limit = env.dof_vel_limits[self.wheels].clamp(max=env.cfg.control.wheel_velocity_target_limit)
        self.kp = torch.zeros_like(env.actions[:, self.legs])
        self.kd = torch.zeros_like(self.kp)
        self.slow = torch.zeros_like(self.kp)
        self.fresh = torch.ones_like(self.delay, dtype=torch.bool)
        self.state = self.kp.new_zeros(*self.kp.shape, 2)
        self.transition = self.kp.new_zeros(*self.kp.shape, 2, 3)

    def reset(self, env, ids):
        n = len(ids)
        c = self.settings
        if env.cfg.env.play_mode:
            scale = self.kp.new_full((n,), c["evaluation_scale"])
            self.delay[ids] = c["evaluation_delay_steps"]
        else:
            scale = self.kp.new_empty(n).uniform_(*c["scale_range"])
            scale *= torch.rand_like(scale) >= c["rigid_fraction"]
            low, high = c["delay_steps_range"]
            self.delay[ids] = torch.randint(low, high + 1, (n,), device=env.device)
        if env.cfg.sim.batch_dofs_info:
            kp = env.robot.get_dofs_kp(env.p_control_dof_idx, envs_idx=ids)
            kd = env.robot.get_dofs_kv(env.p_control_dof_idx, envs_idx=ids)
        else:
            kp = env.base_p_gains[self.legs].expand(n, -1)
            kd = env.base_d_gains[self.legs].expand(n, -1)
        self.reset_response(ids, scale, kp, kd)
        # The delayed handover starts from the measured pose and zero wheel speed.
        self.targets[ids] = 0.
        self.targets[ids[:, None], self.legs] = env.dof_pos[ids][:, self.legs]

    def reset_response(self, ids, scale, kp, kd):
        # Discretize J*x'' + (c+kd)*x' + (k+kp)*x = rigid_PD - slow_torque.
        # The hip and thigh fits reach J=0. The small inertia floor matches the Isaac fit.
        k, c, inertia = self.nominal.unbind(-1)
        enabled = scale[:, None] > 0
        factor = torch.where(enabled, scale[:, None], 1.)
        inertia = inertia.clamp_min(1e-5) / factor
        system = torch.zeros(len(ids), len(k), 3, 3, dtype=torch.float64, device=kp.device)
        system[..., 0, 1] = 1.
        system[..., 1, 0] = -(k / factor + kp) / inertia
        system[..., 1, 1] = -(c / factor + kd) / inertia
        system[..., 1, 2] = inertia.reciprocal()
        self.transition[ids] = torch.linalg.matrix_exp(system * self.dt)[..., :2, :].float() * enabled[..., None, None]
        self.kp[ids], self.kd[ids] = kp, kd
        self.state[ids] = 0.
        self.fresh[ids] = True

    def torque(self, target, q, dq):
        rigid = self.kp * (target - q) - self.kd * dq
        slow = torch.where(self.fresh[:, None], rigid, self.slow)
        force = rigid - slow
        new = (self.transition[..., 0] * self.state[..., :1] +
               self.transition[..., 1] * self.state[..., 1:] + self.transition[..., 2] * force[..., None])
        average = (new + self.state) * .5
        self.state = new
        torque = (rigid - self.kp * average[..., 0] - self.kd * average[..., 1]).clamp(-self.limit, self.limit)
        self.slow = self.decay * slow + (1. - self.decay) * torque
        self.fresh.fill_(False)
        return torque

    def set_targets(self, env, actions):
        self.previous_targets, self.targets = self.targets, actions * env.action_scale
        self.targets[:, self.legs] += env.default_dof_pos[:, self.legs]
        self.targets[:, self.wheels] = self.targets[:, self.wheels].clamp(-self.wheel_limit, self.wheel_limit)

    def apply(self, env, substep):
        targets = torch.where((self.delay > substep)[:, None], self.previous_targets, self.targets)
        q = env.robot.get_dofs_position(env.p_control_dof_idx)
        dq = env.robot.get_dofs_velocity(env.p_control_dof_idx)
        env.robot.control_dofs_force(self.torque(targets[:, self.legs], q, dq), env.p_control_dof_idx)
        env.robot.control_dofs_velocity(targets[:, self.wheels], env.v_control_dof_idx)
