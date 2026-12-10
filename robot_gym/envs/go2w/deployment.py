"""Go2-W deployment contract for inference and export."""

import torch
from torch import nn


QUIET_STAND_FILTER = dict(previous_weight=.65, max_unweighted_lag_rad=.015,
                          gyro_fade_rad_s=[.12, .4], gravity_xy_fade=[.08, .18],
                          clock_fade=[0., .25], requires_zero_command=True, requires_upright=True)


class QuietStandPolicy(nn.Module):
    """Bound the lag from the raw policy, using the last action actually issued at 50 Hz."""

    def __init__(self, policy, joint_names, scales):
        super().__init__()
        self.policy = policy
        settings = QUIET_STAND_FILTER
        self.weight = settings["previous_weight"]
        self.gyro_low, self.gyro_high = settings["gyro_fade_rad_s"]
        self.gravity_low, self.gravity_high = settings["gravity_xy_fade"]
        self.clock_high = settings["clock_fade"][1]
        # A zero limit passes the four wheel velocities through exactly.
        limits = [0. if n.endswith("_foot_joint") else settings["max_unweighted_lag_rad"] / scales[n]
                  for n in joint_names]
        self.register_buffer("delta_limit", torch.tensor(limits, dtype=torch.float32))

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        target, velocity = self.policy(history)
        frame = history[:, -1]
        # Measured 55-field Go2-W history. These are native units before normalization.
        gyro = torch.linalg.vector_norm(frame[:, :3], dim=1, keepdim=True)
        gravity_xy = torch.linalg.vector_norm(frame[:, 3:5], dim=1, keepdim=True)
        clock = torch.linalg.vector_norm(frame[:, 53:55], dim=1, keepdim=True)
        quiet = (frame[:, 6:9] == 0).all(dim=1, keepdim=True) & (frame[:, 5:6] < 0.)
        weight = self.weight * quiet * (1. - clock / self.clock_high).clamp(0., 1.)
        weight = weight * ((self.gyro_high - gyro) / (self.gyro_high - self.gyro_low)).clamp(0., 1.)
        weight = weight * ((self.gravity_high - gravity_xy) / (self.gravity_high - self.gravity_low)).clamp(0., 1.)
        previous = frame[:, 37:53]
        lag = (target - previous).clamp(-self.delta_limit, self.delta_limit)
        return target - weight * lag, velocity


def transfer_contract(env):
    from robot_gym.utils.diagnostics import contact_solver_settings, sha256
    dr = env.cfg.domain_rand
    armature = {"armature_kg_m2": dr.armature_range,
                "armature_sampling": "independent per environment leg/wheel groups; symmetric; constant across resets"}
    assumptions = "Development armature preset/range and zero passive terms, not identified hardware; mass uncertainty scales base inertia proportionally; COM shift is separate uncertainty"
    if env.cfg.config_version >= 10:
        armature = {"armature_groups": dr.armature_groups, "armature_kg_m2_by_group": dr.armature_range,
                    "armature_sampling": "one independent uniform draw per environment and joint family, fixed across resets"}
        assumptions = "Go2 identification prior for leg armature; Go2-W model prior for wheel armature. No local drive identification. Mass uncertainty scales base inertia proportionally."
    metadata = {
        "task": "go2w",
        "asset": {"file": env.urdf_reader.robot_file_name,
                  "sha256": sha256(env.urdf_reader.robot_file_path_absolute),
                  "source_commit": env.cfg.asset.source_commit,
                  "wheel_radius_m": env.cfg.asset.contact_height},
        "nominal_armature_kg_m2": dict(env.cfg.control.armature),
        "nominal_passive_terms": {name: {"stiffness_Nm_per_rad": env.cfg.control.passive_stiffness,
                                          "damping_Nm_s_per_rad": env.cfg.control.passive_damping,
                                          "frictionloss_Nm": (env.cfg.control.passive_frictionloss[name]
                                              if isinstance(env.cfg.control.passive_frictionloss, dict)
                                              else env.cfg.control.passive_frictionloss)} for name in env.joint_names},
        "training_randomization": {**armature,
                                   "action_delay_policy_steps": list(env.cfg.domain_rand.action_delay_steps_range),
                                   "action_delay_ms": [1000 * env.dt * n for n in env.cfg.domain_rand.action_delay_steps_range]},
        "velocity": {"source": "simulator-derived", "frame": "body axes",
                     "reference_point": "authored base-link origin", "sample_timing": "current policy boundary",
                     "genesis_getter": "RigidEntity.get_vel(relative=True), world axes then inverse base quaternion",
                     "transport": "getter already transports to authored origin; no second COM transport"},
        "physics_substeps": env.cfg.sim.substeps, "decimation": env.cfg.control.decimation,
        "integrator": env.sim.rigid_solver._integrator.name,
        "solver": {"constraint_solver": str(env.sim.rigid_solver._options.constraint_solver),
                   "iterations": env.cfg.sim.iterations, "ls_iterations": env.cfg.sim.ls_iterations,
                   **contact_solver_settings(env.sim.rigid_solver)},
        "assumptions": assumptions,
    }
    if env.cfg.config_version >= 12:
        drive = env.cfg.control.leg_drive
        metadata["assumptions"] = ("Effective encoder compliance fitted to Go2-W 003 telemetry at 12–38 Hz. "
                                   "Leg and wheel armatures retain the Go2 and Go2-W model priors. "
                                   "Mass uncertainty scales base inertia proportionally.")
        randomization = metadata["training_randomization"]
        randomization["action_delay_physics_steps"] = list(drive["delay_steps_range"])
        randomization["action_delay_ms"] = [1000 * env.cfg.sim.dt * n for n in drive["delay_steps_range"]]
        metadata["simulated_leg_drive"] = dict(drive)
        metadata["leg_velocity_filter"] = env.cfg.velocity_estimator["leg_velocity_filter"]
        metadata["leg_velocity_filter_location"] = "Controller, once per policy tick before history append; first sample passes through."
    return metadata
