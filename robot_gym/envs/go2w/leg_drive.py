"""Effective motor-side encoder response fitted to the 003 frequency response at 12–38 Hz."""

import math

import torch


class StandTargetRates:
    """Pool issued leg targets only across consecutive hard, zero-command ticks of the same episode."""

    def __init__(self, leg_tensor):
        self.rate = torch.zeros_like(leg_tensor)
        self.previous_stand = torch.zeros_like(leg_tensor[:, 0], dtype=torch.bool)
        self.previous_valid = torch.zeros_like(self.previous_stand)
        self.sums = leg_tensor.new_zeros(6, dtype=torch.float64)

    def reset(self, ids):
        self.previous_stand[ids] = False
        self.previous_valid[ids] = False

    def add(self, stand, rate):
        valid = stand & self.previous_stand
        pair = valid & self.previous_valid
        power = rate.square().sum(-1)
        self.sums += torch.stack((valid.sum(), (valid * power).sum(), pair.sum(),
                                  (pair * (rate * self.rate).sum(-1)).sum(),
                                  (pair * power).sum(), (pair * self.rate.square().sum(-1)).sum()))
        self.rate.copy_(rate)
        self.previous_valid = valid
        self.previous_stand = stand

    def collect(self):
        ticks, power, pairs, dot, now, before = self.sums.tolist()
        self.sums.zero_()
        out = {"hard_stand_ticks": ticks, "hard_stand_pairs": pairs}
        if ticks:
            out["hard_stand_target_rms_rad_s"] = math.sqrt(power / (ticks * self.rate.shape[1]))
        if pairs and now * before > 0:
            out["hard_stand_target_alternation"] = dot / math.sqrt(now * before)
        return out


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
        self.measure_effort = getattr(env.cfg, "config_version", 0) >= 15 and not env.cfg.env.play_mode
        if self.measure_effort:
            # Same relative calf weight as the historical stand-load index.
            families = [env.joint_names[i].split("_")[1] for i in self.legs]
            self.load_weights = self.kp.new_tensor([.25 if f == "calf" else 1. for f in families])
            self.hips = [i for i, f in enumerate(families) if f == "hip"]
            self.squares = torch.zeros_like(self.kp)
            self.positive_power = self.kp.new_zeros(len(self.kp))
        self.kd = torch.zeros_like(self.kp)
        self.slow = torch.zeros_like(self.kp)
        self.fresh = torch.ones_like(self.delay, dtype=torch.bool)
        self.state = self.kp.new_zeros(*self.kp.shape, 2)
        self.transition = self.kp.new_zeros(*self.kp.shape, 2, 3)
        self.completed_updates = 0
        self.scale = torch.zeros_like(self.delay, dtype=self.kp.dtype)
        self.metrics = (StandTargetRates(self.kp) if "ramp_updates" in settings and not env.cfg.env.play_mode
                        else None)

    def reset(self, env, ids):
        n = len(ids)
        c = self.settings
        stiffness = 1.
        if env.cfg.env.play_mode:
            scale = self.kp.new_full((n,), c["evaluation_scale"])
            self.delay[ids] = c["evaluation_delay_steps"]
            stiffness = c.get("evaluation_stiffness", 1.)
        elif "ramp_updates" in c:
            progress = min(1., self.completed_updates / c["ramp_updates"])
            low, high = c["scale_range"]
            scale = self.kp.new_empty(n).uniform_(.65 + progress * (low - .65), 1. + progress * (high - 1.))
            scale *= torch.rand_like(scale) >= c["rigid_fraction"]
            low, high = c["stiffness_range"]
            stiffness = self.kp.new_empty(n, 1).uniform_(1. + progress * (low - 1.), 1. + progress * (high - 1.))
            # Mix two discrete uniform grids smoothly, keeping every delay a whole physics step.
            low, high = c["delay_steps_range"]
            upper = torch.where(torch.rand_like(scale) < progress, high, 2)
            self.delay[ids] = low + (torch.rand_like(scale) * (upper - low + 1)).long()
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
        self.reset_response(ids, scale, kp, kd, stiffness)
        # The delayed handover starts from the measured pose and zero wheel speed.
        self.targets[ids] = 0.
        self.targets[ids[:, None], self.legs] = env.dof_pos[ids][:, self.legs]

    def reset_response(self, ids, scale, kp, kd, stiffness=1.):
        # Discretize J*x'' + (c+kd)*x' + (k+kp)*x = rigid_PD - slow_torque.
        # The hip and thigh fits reach J=0. The small inertia floor matches the Isaac fit.
        k, c, inertia = self.nominal.unbind(-1)
        enabled = scale[:, None] > 0
        factor = torch.where(enabled, scale[:, None], 1.)
        inertia = inertia.clamp_min(1e-5) / factor
        system = torch.zeros(len(ids), len(k), 3, 3, dtype=torch.float64, device=kp.device)
        system[..., 0, 1] = 1.
        system[..., 1, 0] = -(k * stiffness / factor + kp) / inertia
        system[..., 1, 1] = -(c / factor + kd) / inertia
        system[..., 1, 2] = inertia.reciprocal()
        self.transition[ids] = torch.linalg.matrix_exp(system * self.dt)[..., :2, :].float() * enabled[..., None, None]
        self.kp[ids], self.kd[ids] = kp, kd
        self.state[ids] = 0.
        self.fresh[ids] = True
        self.scale[ids] = scale
        if self.metrics is not None:
            self.metrics.reset(ids)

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
        if self.measure_effort:
            self.squares.zero_()
            self.positive_power.zero_()
        self.previous_targets, self.targets = self.targets, actions * env.action_scale
        self.targets[:, self.legs] += env.default_dof_pos[:, self.legs]
        self.targets[:, self.wheels] = self.targets[:, self.wheels].clamp(-self.wheel_limit, self.wheel_limit)
        if self.metrics is not None:
            stand = (env.commands == 0).all(dim=1) & (self.scale >= 1.) & (self.delay >= 2)
            self.metrics.add(stand, (self.targets[:, self.legs] - self.previous_targets[:, self.legs]) / env.dt)

    def apply(self, env, substep):
        targets = torch.where((self.delay > substep)[:, None], self.previous_targets, self.targets)
        q = env.robot.get_dofs_position(env.p_control_dof_idx)
        dq = env.robot.get_dofs_velocity(env.p_control_dof_idx)
        torque = self.torque(targets[:, self.legs], q, dq)
        env.robot.control_dofs_force(torque, env.p_control_dof_idx)
        if self.measure_effort:
            self.squares.addcmul_(torque, torque)
            self.positive_power.add_((torque * dq).relu().sum(dim=1))
        env.robot.control_dofs_velocity(targets[:, self.wheels], env.v_control_dof_idx)
