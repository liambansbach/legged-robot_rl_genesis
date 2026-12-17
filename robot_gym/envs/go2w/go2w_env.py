"""Go2-W rolling and stepping with a navigation-oriented command mixture."""

import math
import torch
from genesis.utils.geom import inv_quat, transform_by_quat

from robot_gym.envs.base.legged_robot import LeggedRobot
from . import go2w_config
from .phase import POSTURE_CLOCK_MODES


def lateral_wheel_center_velocity(link_quat, link_vel, link_ang, geometry):
    """World-frame cylinder-center velocity along its horizontal axle (m/s).

    Genesis get_links_vel(relative=True) already refers to the authored origin.
    Transport once to the collision center. This is a scrubbing surrogate, not
    material-point tire slip; wheel spin about a centered axle contributes zero.
    """
    from robot_gym.utils.diagnostics import rotate_wxyz
    offset = rotate_wxyz(link_quat, geometry[0])
    center_velocity = link_vel + torch.linalg.cross(link_ang, offset)
    lateral = rotate_wxyz(link_quat, geometry[1]).clone()
    lateral[..., 2] = 0
    lateral = lateral / lateral.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (center_velocity * lateral).sum(dim=-1)


def fixed_sensor_frames(path):
    """Authored fixed transforms; frame names do not supply RGB calibration."""
    import xml.etree.ElementTree as ET
    import numpy as np
    from robot_gym.utils.diagnostics import urdf_link_poses
    tree = ET.parse(path).getroot()
    parents = {j.find("child").get("link"): j for j in tree.findall("joint")}
    poses = urdf_link_poses(path, {})
    result = {}
    for name in ("front_realsense", "radar", "front_realsense_body"):
        chain, link = [], name
        while link != "base_link":
            joint = parents[link]
            if joint.get("type") != "fixed":
                raise ValueError(f"Sensor {name} is not rigidly attached to base_link")
            chain.append(joint.get("name"))
            link = joint.find("parent").get("link")
        transform = np.linalg.inv(poses["base_link"]) @ poses[name]
        result[name] = {"translation_m": transform[:3, 3].tolist(),
                        "rotation": transform[:3, :3].tolist(), "fixed_chain": chain[::-1]}
    return result


def rigid_sensor_state(base_position, base_quaternion, linear_body, angular_body, offsets):
    """World positions/velocities from authored-base origin state, transported once."""
    from robot_gym.utils.diagnostics import rotate_wxyz
    offsets = offsets.to(device=base_position.device, dtype=base_position.dtype)
    offset_world = rotate_wxyz(base_quaternion[:, None], offsets)
    velocity_body = linear_body[:, None] + torch.cross(angular_body[:, None].expand_as(offset_world),
                                                       offsets.expand_as(offset_world), dim=-1)
    return base_position[:, None] + offset_world, rotate_wxyz(base_quaternion[:, None], velocity_body)


def unique_contact_count(ids, valid):
    """Count a link/pair once per boundary, regardless of manifold multiplicity."""
    ordered = torch.where(valid, ids, -1).sort(dim=1).values
    first = torch.ones_like(ordered, dtype=torch.bool)
    first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    return ((ordered >= 0) & first).sum(dim=1)


def undesired_self_contacts(contacts, link_start, allowed_pairs, force_threshold):
    """Named robot pairs only; symmetric cached mask excludes adjacent links."""
    a, b = contacts['link_a'] - link_start, contacts['link_b'] - link_start
    count = allowed_pairs.shape[0]
    valid = contacts['valid_mask'] & (a >= 0) & (a < count) & (b >= 0) & (b < count)
    valid &= contacts['force_a'].norm(dim=-1) > force_threshold
    valid &= allowed_pairs[a.clamp(0, count-1), b.clamp(0, count-1)]
    return unique_contact_count(torch.minimum(a, b) * count + torch.maximum(a, b), valid)


def navigation_commands(families, ranges, cfg):
    """Core/edge/reserve command draws; stand and precision stay inside core."""
    n, device = len(families), families.device
    sampling = cfg.sampling
    names = ('lin_vel_x', 'lin_vel_y', 'ang_vel_yaw')
    core = torch.tensor([ranges[name] for name in names], device=device)
    reserve = torch.tensor([sampling['reserve_ranges'][name] for name in names], device=device)
    cmd = core[:, 0] + torch.rand((n, 3), device=device) * (core[:, 1] - core[:, 0])
    active = torch.stack(((families == 1) | (families == 2) | (families == 4) | (families == 6),
                          (families == 5) | (families == 6),
                          (families == 2) | (families == 3) | (families == 4) | (families == 6)), dim=1)
    for family, axis, limits in ((5, 1, cfg.pure_lateral_magnitude_range),
                                 (3, 2, cfg.pure_yaw_magnitude_range)):
        u = 2 * torch.rand(n, device=device) - 1
        cmd[:, axis] = torch.where(families == family,
            (limits[0] + (limits[1] - limits[0]) * u.abs()) * torch.where(u < 0, -1., 1.), cmd[:, axis])
    precision = torch.tensor(sampling['precision_ranges'], device=device)
    cmd = torch.where((families == 4)[:, None],
        precision[:, 0] + torch.rand((n, 3), device=device) * (precision[:, 1] - precision[:, 0]), cmd)
    cmd *= active

    tier = torch.multinomial(torch.tensor(sampling['tier_probabilities'], device=device), n, replacement=True)
    tier[(families == 0) | (families == 4)] = 0
    headroom = sampling.get('mixed_wheel_budget_m_s')
    mixed = active.sum(dim=1) > 1
    if headroom is not None:
        # Expand isolated axes first. Mixed requests stay inside the core envelope.
        tier = torch.where(mixed & (tier == 2), 0, tier)
    # Select only one active axis, uniformly, then choose its signed limit.
    axis = torch.rand((n, 3), device=device).masked_fill(~active, -1).argmax(dim=1)
    sign = torch.randint(0, 2, (n,), device=device)
    edge, outer = core[axis, sign], reserve[axis, sign]
    # A reserve draw is strictly outside core, even for a zero uniform draw.
    inner = torch.nextafter(edge, outer)
    extended = inner + torch.rand(n, device=device) * (outer - inner)
    rows = torch.arange(n, device=device)
    cmd[rows, axis] = torch.where(tier == 1, edge,
                                 torch.where(tier == 2, extended, cmd[rows, axis]))
    if headroom is not None:
        # Budget lateral stepping alongside the outer-wheel turn speed.
        speed = cmd[:, 0].abs() + cmd[:, 1].abs() + sampling['wheel_half_track_m'] * cmd[:, 2].abs()
        cmd *= torch.where(mixed, headroom / speed.clamp_min(headroom), 1.)[:, None]
    return cmd, tier


def horizontal_push_force(draws, mixture):
    """One tier, magnitude and azimuth per event; draws are independent U[0,1)."""
    # Round each cumulative boundary to the simulation dtype only once.
    probabilities = mixture['probabilities']
    boundaries = draws.new_tensor([sum(probabilities[:i]) for i in range(1, len(probabilities))])
    limits = draws.new_tensor(mixture['magnitude_ranges_n'])
    tier = torch.bucketize(draws[:, 0].contiguous(), boundaries, right=True)
    magnitude = limits[tier, 0] + draws[:, 1] * (limits[tier, 1] - limits[tier, 0])
    angle = 2 * torch.pi * draws[:, 2] - torch.pi
    force = torch.stack((magnitude * angle.cos(), magnitude * angle.sin(), torch.zeros_like(magnitude)), dim=1)
    # Keep the vector norm inside the configured cap even at float32 roundoff.
    cap = torch.nextafter(limits[:, 1].max(), draws.new_zeros(()))
    force *= (cap / force.norm(dim=1).clamp_min(cap)).unsqueeze(1)
    return force, tier


def push_moment(force, height):
    """World-frame moment of a horizontal force applied vertically above the COM."""
    return torch.stack((-height * force[:, 1], height * force[:, 0], torch.zeros_like(height)), dim=-1)


class Go2WEnv(LeggedRobot):
    add_arguments = staticmethod(go2w_config.add_arguments)
    configure = staticmethod(go2w_config.configure)
    restore_saved_config = staticmethod(go2w_config.restore_saved_config)
    validate_training = staticmethod(go2w_config.validate_training)
    critic_width_for_version = staticmethod(go2w_config.critic_width)

    @staticmethod
    def configure_evaluation(cfg, args):
        trial = getattr(args, "feedback_test", None)
        if trial is not None:
            if len(trial) not in (3, 4):
                raise ValueError("Expected --feedback_test COMPLIANCE DELAY_MS DQ_WEIGHT [STIFFNESS_FACTOR]")
            scale, delay_ms, weight = trial[:3]
            stiffness = trial[3] if len(trial) == 4 else 1.
            delays = (0., 5., 10., 15., 20.) if cfg.config_version >= 15 else (0., 5., 10., 15.)
            if not (0 <= scale <= 1.5 and delay_ms in delays and 0 <= weight < 1 and 0 < stiffness < math.inf):
                raise ValueError(f"Expected compliance in [0,1.5], delay in {delays} ms, dq weight in [0,1) and positive stiffness")
            if cfg.config_version < 12:
                go2w_config.enable_hardware_feedback(cfg)
            cfg.control.leg_drive.update(evaluation_scale=scale, evaluation_delay_steps=int(delay_ms / 5))
            if len(trial) == 4 or cfg.config_version >= 13:
                cfg.control.leg_drive["evaluation_stiffness"] = stiffness
            cfg.velocity_estimator["leg_velocity_filter"] = weight
        retry = getattr(args, "posture_retry_s", None)
        if retry is not None:
            dt = cfg.sim.dt * cfg.control.decimation
            if cfg.phase_observation_mode != "command_or_rolling_posture" or getattr(args, "export", False):
                raise ValueError("--posture_retry_s requires rolling posture replay without export")
            if not dt <= retry < math.inf or not math.isclose(retry / dt, round(retry / dt)):
                raise ValueError("--posture_retry_s requires whole, positive policy ticks")
            cfg.phase_guidance["posture_retry_s"] = retry
        cfg.phase_guidance["randomize_reset"] = False
        cfg.control.armature_override = None
        cfg.control.quiet_stand_filter = getattr(args, "quiet_stand_filter", False)
        if cfg.control.quiet_stand_filter and (cfg.config_version < 10 or not cfg.velocity_estimator):
            raise ValueError("Quiet-stand filtering requires a schema-10 actor and velocity estimator")
        if cfg.control.quiet_stand_filter and getattr(args, "velocity_source", None) == "truth":
            raise ValueError("Quiet-stand filtering applies to the estimated policy")
        if getattr(cfg.init_state, "stand_reset", None) and getattr(args, "eval_mode", None) not in (
            "recovery_screen", "rolling_transitions"
        ):
            cfg.init_state.stand_reset["probabilities"] = [1., 0., 0.]
            cfg.terrain.mode = "plane"

    def setup_runner(self, runner):
        if getattr(self.cfg, "training_resume", None) and runner.logger.log_dir is not None:
            from .evaluation.diagnostics import check_continuation_output
            check_continuation_output(runner.checkpoint_path, runner.logger.log_dir)
        from .phase import project_log_std
        runner.std_projection_hook = project_log_std(runner.alg.optimizer, runner.alg.actor.distribution)

    def finalize_runner_loading(self, runner, train_cfg, args):
        """Verify native full-state restoration and registered scales before learning."""
        if self.cfg.config_version >= 15:
            runner.alg.training_drive = self.leg_drive
            self.leg_drive.completed_updates = runner.alg.stage_counts.get("joint_updates", 0)
            if self.leg_drive.completed_updates:
                self.reset()  # Draw the first episode from the restored drive curriculum.
        if not args.resume:
            return
        import math
        from robot_gym.utils.helpers import class_to_dict
        from .evaluation.training_diagnostics import verify_resume_state
        state = verify_resume_state(runner, runner.checkpoint_path)
        scales = class_to_dict(self.cfg.rewards.scales)
        expected = {k: v if k in self.cfg.rewards.discrete_reward_names else v * self.dt
                    for k, v in scales.items() if v}
        if (self.reward_scales.keys() != expected.keys()
                or any(not math.isclose(self.reward_scales[k], v, rel_tol=0., abs_tol=1e-12)
                       for k, v in expected.items())):
            raise ValueError("Registered reward scales must apply policy dt exactly once")
        self.resume_validation = {
            "before_updates": True, "learning_state": state,
            "config_version": self.cfg.config_version,
            "common_tracking": dict(self.cfg.rewards.common_tracking),
            "unscaled_reward_scales": scales, "runtime_reward_scales": dict(self.reward_scales),
            "normalizer_counts": {name: int(getattr(runner.alg, name).obs_normalizer.count)
                                  for name in ("actor", "critic")},
        }
        print("Verified full native learning state and reward scales before updates.", flush=True)

    def install_training_diagnostics(self, runner, log_dir):
        from pathlib import Path
        from .evaluation.training_diagnostics import TrainingDiagnostics
        TrainingDiagnostics(runner, self, Path(log_dir) / "diagnostics.jsonl")

    def training_metadata(self):
        from .deployment import transfer_contract
        from .straight_motion import CRITIC_REFERENCE_FIELDS, CRITIC_RECOVERY_FIELDS
        resume = self.cfg.training_resume
        return {
            "initialization": (resume["state"] if resume
                               else "fresh actor/critic/normalizers/std/Adam; local iteration zero"),
            "training_resume": resume,
            "resume_validation": getattr(self, "resume_validation", None),
            "parameter_source": "robot_gym/envs/go2w/go2w_config.py",
            "config_version": self.cfg.config_version,
            "common_tracking": dict(self.cfg.rewards.common_tracking),
            "geometric_supervision": {
                "actor_inputs": self.num_obs, "critic_inputs": self.num_privileged_obs,
                "critic_relative_fields": list(CRITIC_REFERENCE_FIELDS),
                "critic_recovery_fields": list(CRITIC_RECOVERY_FIELDS) if self.cfg.config_version >= 6 else [],
                "parameters": dict(self.cfg.straight_motion),
                "reference": "Fixed command-onset line/heading; any changed command (including speed) or episode reset relatches; identical values, pushes, getters and PPO boundaries do not",
                "bootstrap": "Native RSL-RL 5.5.1 timeouts use pre-step transition values with the old reference; next observations use the reset reference; rollout-end values use the current reference",
                "runtime_reward_scales": {k: self.reward_scales[k] for k in
                                          ('tracking_yaw', 'straight_cross_track', 'straight_heading')},
            },
            "phase_observation_mode": self.cfg.phase_observation_mode,
            "deployment_contract": transfer_contract(self),
            "runtime_armature_min_max_kg_m2": [float(self.armature_samples.min()), float(self.armature_samples.max())],
        }

    def command_envelope(self):
        """Body commands covered by navigation_commands(); None if the run predates the wheel budget.

        Single axes may reach the reserve ranges. Combined axes stay inside the required
        ranges and the wheel budget. See deployment_history.limit_command.
        """
        sampling = self.cfg.commands.sampling
        if sampling.get('mixed_wheel_budget_m_s') is None:
            return None
        names = ('lin_vel_x', 'lin_vel_y', 'ang_vel_yaw')
        return dict(single_axis_ranges=[list(sampling['reserve_ranges'][n]) for n in names],
                    mixed_ranges=[list(getattr(self.cfg.commands.ranges, n)) for n in names],
                    mixed_wheel_budget_m_s=sampling['mixed_wheel_budget_m_s'],
                    yaw_lever_arm_m=sampling['wheel_half_track_m'],
                    units=['m/s', 'm/s', 'rad/s'])

    def wrap_estimated_policy(self, model):
        if not getattr(self.cfg.control, "quiet_stand_filter", False):
            return model
        from .deployment import QuietStandPolicy
        return QuietStandPolicy(model, self.joint_names, self.cfg.control.action_scale)

    def export_metadata(self):
        from .deployment import transfer_contract
        metadata = {"observation_order": ["body_linear_velocity", "body_angular_velocity",
                    "projected_gravity", "body_velocity_command", "leg_position_error",
                    "joint_velocity", "previous_clipped_action"]}
        if self.cfg.control.armature is not None:
            metadata.update(transfer_contract(self))
        if getattr(self.cfg.control, "quiet_stand_filter", False):
            from .deployment import QUIET_STAND_FILTER
            metadata["quiet_stand_filter"] = dict(QUIET_STAND_FILTER)
        metadata["wheel_velocity_target_limit"] = self.cfg.control.wheel_velocity_target_limit
        metadata["observation_order"] += ["phase_sin", "phase_cos"]
        metadata.update(
            config_version=self.cfg.config_version,
            training_tracking_kernel=self.cfg.rewards.common_tracking['precision_kernel'],
            actor_input_dim=self.num_obs,
            privileged_inputs_exported=False,
            height_reference_m=self.cfg.rewards.base_height_target,
            reset_spawn_clearance_m=self.cfg.init_state.pos[2] - self.cfg.rewards.base_height_target,
            phase={**self.cfg.phase_guidance,
                   "inference_reset_phase": 0.,
                   "training_reset": "zero" if getattr(self.cfg.init_state, 'stand_reset', None) else "uniform [0,1)",
                   "timing": "Action at boundary phase p; reward scores p after four held-target physics steps; then advance p by policy_dt/period modulo 1. Episode reset replaces phase; getters and command changes never advance/reset it.",
                   "observation": "slots 56:58 = sin(2*pi*p), cos(2*pi*p), unscaled and noiseless before embedded normalizer",
                   "reflection": "sagittal: p -> p+.5, both sin/cos negate"},
            wheel_thigh_dx_reference_m=self.cfg.rewards.phase_objective["wheel_thigh_dx_reference_m"],
        )
        metadata['phase']['timing'] += (" The first inference follows reset immediately."
            if getattr(self.cfg.init_state, 'stand_reset', None) else " Initial environment reset includes one zero-action policy tick.")
        mode = self.cfg.phase_observation_mode
        metadata["phase"]["observation_mode"] = mode
        if mode == "command_demand" or mode in POSTURE_CLOCK_MODES:
            metadata["phase"]["observation"] = "slots 56:58 = demand * [sin(2*pi*p), cos(2*pi*p)] before embedded normalizer"
            metadata["phase"]["demand"] = {"lateral_start_full_m_s": [.01, .05], "yaw_start_full_rad_s": [.10, .25],
                "combination": "max of clipped linear ramps, then smoothstep d*d*(3-2*d); invariant under sagittal reflection"}
            if mode in POSTURE_CLOCK_MODES:
                rolling = mode == "command_or_rolling_posture"
                metadata["phase"]["stand_correction"] = {
                    "helper": "deployment_history.posture_phase_features",
                    "inputs": ("Zero lateral/yaw step demand at any longitudinal speed" if rolling else "Exactly zero commanded velocities")
                              + "; maximum absolute received hip encoder offset from its reference in radians.",
                    "activation": "Smoothstep between posture_gate_rad, combined by max with command demand. Hold amplitude through diagonal swing.",
                    "budget": "Two periods per correction; rearm after half a period below the lower hip threshold or "
                              + ("a lateral/yaw stepping command." if rolling else "a moving command."),
                    "state": "Zero [amplitude, used ticks, quiet ticks] and phase at handover. Commit returned state and advance phase only after issuing the action.",
                    "estimator": "Insert clock into the same acquired sensor frame before history padding/append. Command refresh recomputes only newest live slots."}
        sampling = self.cfg.commands.sampling
        from robot_gym.utils.helpers import class_to_dict
        metadata['navigation_commands'] = {
            'required_ranges': class_to_dict(self.cfg.commands.ranges),
            'training_sampling': sampling,
            'units': ['m/s', 'm/s', 'rad/s'],
            'reserve_rule': ('Isolated axis expansions; arc/mixed draws stay in core with wheel headroom'
                             if 'mixed_wheel_budget_m_s' in sampling else
                             'One selected active axis outside required; other axes inside required'),
        }
        mixture = self.cfg.domain_rand.push_force_mixture
        metadata['body_push_events'] = {
            'force_mixture': mixture,
            'interval_s': self.cfg.domain_rand.push_interval_range_s,
            'duration_s': self.cfg.domain_rand.push_duration_range_s,
            'height_above_base_com_m': getattr(self.cfg.domain_rand, 'push_height_range_m', None),
            'application': ('Half at COM, half above it; constant world wrench with moment r x F'
                            if getattr(self.cfg.domain_rand, 'push_height_range_m', None) else
                            'Fixed horizontal force at base-link COM'),
            'impulse': 'Force norm times sampled physics ticks times physics dt; reset may truncate an event',
        }
        metadata['command_envelope'] = {
            'required': class_to_dict(self.cfg.commands.ranges),
            'navigation_handoff_yaw_rad_s': [-1.25, 1.25],
            'reserve_yaw_rad_s': sampling['reserve_ranges']['ang_vel_yaw'],
            'status': 'Required yaw +/-1.0 differs from navigation +/-1.25. Reserve draws do not establish a tested envelope; see matched screen.'}
        trained = self.command_envelope()
        if trained is not None:
            metadata['command_envelope']['trained'] = dict(
                trained, limiter='deployment_history.limit_command(command, trained)',
                note='Apply after joystick or navigation scaling. A per-axis box alone admits combined commands never sampled in training.')
        metadata['hardware_mapping'] = ('Policy order interleaves each wheel; the SDK example groups 12 legs then 4 wheels. '
                                        'Deployment integration must verify motor permutation.')
        metadata['action_semantics'] = ('Bounded dimensionless actions become P-leg position targets and V-wheel speed targets, '
                                       'not final motor torques')
        return metadata

    def validate_asset(self):
        from .go2w_config import check_target_intervals
        check_target_intervals(self.cfg, self.urdf_reader)
        import math
        p = self.cfg.phase_guidance
        if (self.cfg.env.num_observations != 58 or self.cfg.env.num_actions != 16
                or not math.isfinite(p["period_s"]) or p["period_s"] <= self.cfg.sim.dt * self.cfg.control.decimation
                or not .5 < p["stance_fraction"] < 1 or not 0 < p["apex_m"] < float("inf")
                or set(p["offsets"]) != set(self.cfg.asset.foot_link_names)):
            raise ValueError("Go2-W requires 58/16 dimensions, finite phase timing/height and all four named wheels")
        offsets = p["offsets"]
        if (offsets["FL_foot"] != offsets["RR_foot"] or offsets["FR_foot"] != offsets["RL_foot"]
                or (offsets["FR_foot"] - offsets["FL_foot"]) % 1 != .5):
            raise ValueError("Go2-W sagittal symmetry requires half-cycle diagonal offsets")
        if self.cfg.control.armature is not None:
            radii = [float(self.urdf_reader.root.find(
                f"link[@name='{name}']/collision/geometry/cylinder").get("radius"))
                for name in self.cfg.asset.foot_link_names]
            if len(set(radii)) != 1:
                raise ValueError("Go2-W contact-height metadata requires equal wheel radii")
            self.cfg.asset.contact_height = radii[0]

    def _build_control_tensors(self):
        super()._build_control_tensors()
        self.leg_action_indices = [
            i
            for i, n in enumerate(self.joint_names)
            if self.cfg.control.control_type[n] == "P"
        ]
        self.wheel_action_indices = [
            i
            for i, n in enumerate(self.joint_names)
            if self.cfg.control.control_type[n] == "V"
        ]
        if self.cfg.config_version >= 15:
            self.action_limits = self.action_scale.new_tensor(go2w_config.action_limits(self.cfg, self.joint_names))
        if getattr(self.cfg.init_state, 'stand_reset', None):
            self._init_stand_resets()
        probabilities = [
            self.cfg.commands.stand_command_probability,
            *self.cfg.commands.moving_mixture_probabilities,
        ]
        if (
            len(probabilities) != 7
            or min(probabilities) < 0
            or abs(sum(probabilities) - 1) > 1e-6
        ):
            raise ValueError(
                "Go2-W command mixture requires seven nonnegative probabilities summing to one"
            )
        self.command_mixture = torch.tensor(probabilities, device=self.device)
        if getattr(self.cfg.env, "record_command_families", False):
            self.diagnostic_command_families = torch.full(
                (self.num_envs,), -1, dtype=torch.long, device=self.device
            )
        low, high = self.cfg.commands.pure_lateral_magnitude_range
        y_min, y_max = self.cfg.commands.ranges.lin_vel_y
        if not 0 < low <= high <= min(-y_min, y_max):
            raise ValueError(
                "Pure-lateral magnitudes must fit both signs of the command range"
            )

    def _init_buffers(self):
        super()._init_buffers()
        if self.cfg.config_version >= 12:
            from .leg_drive import LegDrive
            self.leg_drive = LegDrive(self, self.cfg.control.leg_drive)
        self.quiet_sensors = None
        if getattr(self.cfg.noise, 'quiet_trace', None):
            from pathlib import Path
            from .sensors import QuietSensors
            path = Path(self.urdf_reader.robot_file_path_absolute).parent.parent / self.cfg.noise.quiet_trace
            self.quiet_sensors = QuietSensors(path, self.joint_names, self.num_envs, self.device,
                                              getattr(self.cfg.noise, 'velocity_input_error', None),
                                              session_dq_bias=self.cfg.config_version >= 15)
        if hasattr(self, 'reset_kind'):
            self.hip_error_ticks = torch.zeros_like(self.reset_kind)
            self.hip_settle_ticks = torch.zeros_like(self.reset_kind)
            self.catch_settle_ticks = torch.zeros_like(self.reset_kind)
            self.recovery_ticks = torch.zeros_like(self.reset_kind)
            self.relief_ticks = torch.zeros_like(self.reset_kind)
            self.posture_correction = torch.zeros_like(self.reset_kind, dtype=torch.bool)
            self.balance_catch = torch.zeros_like(self.posture_correction)
            self.recovering = torch.zeros_like(self.posture_correction)
            self.recovery_relief = torch.zeros(self.num_envs, device=self.device)
            self.catch_armed = torch.ones_like(self.recovering)
            self.catch_outside_disturbance = torch.zeros_like(self.recovering)
            self.disturbance_ticks_left = torch.zeros_like(self.reset_kind)
            self.hip_squared_load = torch.zeros(self.num_envs, len(self.hip_indices), device=self.device)
            self.hip_peak_load = torch.zeros_like(self.hip_squared_load)
            self.hip_loaded_ticks = torch.zeros_like(self.hip_squared_load, dtype=torch.long)
            self.hip_load_samples = torch.zeros_like(self.reset_kind)
        from .straight_motion import StraightMotionReference
        self.straight_reference = StraightMotionReference(self.num_envs, self.device, self.cfg.straight_motion)
        self.command_sampling_tier = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.push_event_tier = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.push_event_duration_steps = torch.zeros_like(self.push_event_tier)
        self.push_event_impulse_ns = torch.zeros(self.num_envs, device=self.device)
        c = self.cfg.rewards.reference_pose
        if self.cfg.config_version < 15:
            self.reference_pose_scales = torch.tensor(
                [c['scales_rad'][self.joint_names[i].split('_')[1]] for i in self.leg_action_indices],
                device=self.device)
        if "stand_calf_rad" in c:
            calves = [j for j, i in enumerate(self.leg_action_indices) if self.joint_names[i].endswith("_calf_joint")]
            lower, upper = self.dof_pos_limits[[self.leg_action_indices[j] for j in calves]].unbind(1)
            if not ((lower <= c["stand_calf_rad"]) & (c["stand_calf_rad"] <= upper)).all():
                raise ValueError("Stand calf reward reference is outside the robot's joint limits")
            self.stand_reference_legs = self.default_dof_pos[:, self.leg_action_indices].clone()
            self.stand_reference_legs[:, calves] = c["stand_calf_rad"]
        # Resolve names/adjacency once. Physical self-collision remains enabled.
        names = {link.name: link.idx_local for link in self.robot.links}
        self.self_contact_pairs = ~torch.eye(len(names), dtype=torch.bool, device=self.device)
        for joint in self.urdf_reader.root.findall('joint'):
            a, b = joint.find('parent').get('link'), joint.find('child').get('link')
            if a in names and b in names:
                self.self_contact_pairs[names[a], names[b]] = False
                self.self_contact_pairs[names[b], names[a]] = False
        self.undesired_self_pair_count = torch.zeros(self.num_envs, device=self.device)
        self.nonfoot_ground_link_count = torch.zeros(self.num_envs, device=self.device)
        offset = fixed_sensor_frames(self.urdf_reader.robot_file_path_absolute)["front_realsense"]["translation_m"]
        self.sensor_offsets = torch.tensor([offset, [offset[0], -offset[1], offset[2]]], device=self.device)
        self.sensor_vz_squared = torch.zeros(self.num_envs, device=self.device)
        self.command_hold_kind = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        from robot_gym.utils.diagnostics import wheel_cylinders

        self.wheel_geometry = wheel_cylinders(
            self.urdf_reader.robot_file_path_absolute,
            self.cfg.asset.foot_link_names,
            self.device,
        )
        self.wheel_clearance = torch.zeros_like(self.current_ankle_heights)
        self.wheel_normal_force = torch.zeros_like(self.wheel_clearance)
        self.loaded_wheels = torch.zeros_like(self.foot_contacts)
        self.wheel_center_lateral_speed = torch.zeros_like(self.wheel_clearance)
        if getattr(self.cfg.init_state, 'stand_reset', None) or self.height_samples is not None:
            self.wheel_contact_lateral_speed = torch.zeros_like(self.wheel_clearance)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        clock_fields = 4 if self.cfg.phase_guidance.get("posture_retry_s") else 3
        self.gait_state = self.phase.new_zeros((self.num_envs, clock_fields))
        self.next_gait_state = torch.zeros_like(self.gait_state)
        self.hip_obs_columns = [12 + i for i, j in enumerate(self.leg_action_indices)
                                if self.joint_names[j].endswith('_hip_joint')]
        self.phase_offsets = torch.tensor([self.cfg.phase_guidance["offsets"][n]
                                           for n in self.cfg.asset.foot_link_names], device=self.device)
        self.thigh_link_indices_local = [self.robot.get_link(n.replace("_foot", "_thigh")).idx_local
                                        for n in self.cfg.asset.foot_link_names]
        self.wheel_thigh_dx = torch.zeros_like(self.wheel_clearance)
        self.desired_swing = torch.zeros_like(self.wheel_clearance)
        self.desired_clearance = torch.zeros_like(self.wheel_clearance)
        if self.cfg.config_version >= 9:
            self.swing_envelope = torch.zeros_like(self.wheel_clearance)
            self.swing_priority = torch.zeros_like(self.wheel_clearance)
        self.dx_reference = torch.tensor(self.cfg.rewards.phase_objective["wheel_thigh_dx_reference_m"], device=self.device)
        # Nominal model weight per four supports; independent of DR samples.
        self.nominal_support_load = sum(float(m.get("value")) for m in
            self.urdf_reader.root.findall("link/inertial/mass")) * abs(self.cfg.sim.gravity[2]) / 4

    def _init_stand_resets(self):
        cfg = self.cfg.init_state.stand_reset
        self.reset_kind = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.hip_indices = [self.joint_names.index(side + '_hip_joint') for side in ('FL', 'FR', 'RL', 'RR')]
        self.reset_templates = torch.tensor([
            [row[name] if i in self.leg_action_indices else 0. for i, name in enumerate(self.joint_names)]
            for row in cfg['templates_rad'].values()], device=self.device)
        self.reset_probabilities = torch.tensor(cfg['probabilities'], device=self.device)
        if self.cfg.config_version >= 6:
            self.hip_outward_sign = self.reset_templates.new_tensor([1., -1., 1., -1.])
            self.hip_outward_low = self.reset_templates.new_tensor([.02, .02, .09, .09])
            self.hip_outward_high = self.reset_templates.new_tensor([.08, .08, .18, .18])

    # Policy step and contact state

    def _update_robot_state(self, *, refresh_contacts=True):
        super()._update_robot_state(refresh_contacts=refresh_contacts)
        sensor, velocity = rigid_sensor_state(self.base_pos, self.base_quat, self.base_lin_vel,
                                         self.base_ang_vel, self.sensor_offsets)
        normal_velocity = ((velocity * self.terrain_surface(sensor[..., :2])[1]).sum(dim=-1)
                           if getattr(self, "height_samples", None) is not None else velocity[..., 2])
        self.sensor_vz_squared[:] = normal_velocity.square().mean(1)
        from robot_gym.utils.diagnostics import (
            cylinder_clearance,
            link_reposition_velocity,
        )

        wheel_quat = self.robot.get_links_quat(self.foot_link_indices_local)
        self.wheel_clearance[:] = cylinder_clearance(
            self.foot_pos,
            wheel_quat,
            *self.wheel_geometry,
            surface=self.terrain_surface if getattr(self, "height_samples", None) is not None else None,
        )
        wheel_ang = self.robot.get_links_ang(self.foot_link_indices_local)
        self.wheel_center_lateral_speed[:] = lateral_wheel_center_velocity(
            wheel_quat, self.foot_lin_vel, wheel_ang, self.wheel_geometry,
        )
        from robot_gym.utils.diagnostics import rotate_wxyz
        if refresh_contacts and hasattr(self, 'wheel_contact_lateral_speed'):
            from robot_gym.utils.diagnostics import contact_lateral_speed
            self.wheel_contact_lateral_speed[:] = contact_lateral_speed(
                self.wheel_ground_contacts, self.foot_link_indices, self.foot_pos, self.foot_lin_vel,
                wheel_ang, rotate_wxyz(wheel_quat, self.wheel_geometry[1]))
        center = self.foot_pos + rotate_wxyz(wheel_quat, self.wheel_geometry[0])
        thigh = self.robot.get_links_pos(self.thigh_link_indices_local, relative=True)
        self.wheel_thigh_dx[:] = rotate_wxyz(inv_quat(self.base_quat)[:, None], center - thigh)[..., 0]
        if self.cfg.env.capture_precision:
            # Capture at the same boundary as the reward, before selective reset.
            self.wheel_link_quat = wheel_quat
            self.wheel_center_body = rotate_wxyz(inv_quat(self.base_quat)[:, None], center - self.base_pos[:, None])
            self.wheel_reposition_velocity_body = link_reposition_velocity(
                self.foot_pos, self.foot_lin_vel, self.base_pos, self.base_quat,
                self.base_lin_vel, self.base_ang_vel,
            )

    def _update_ground_contacts(self, contacts):
        from robot_gym.utils.diagnostics import summed_normal_force

        if getattr(self.cfg, "physics_state_version", 1) >= 2:
            self.nonfoot_ground_link_count = self.nonfoot_contact_count
            self.wheel_normal_force[:] = self.foot_normal_force
            self.loaded_wheels[:] = self.foot_normal_force > self.cfg.rewards.contact_force_threshold
            if hasattr(self, 'wheel_contact_lateral_speed'):
                self.wheel_ground_contacts = contacts
            return

        # This getter is already filtered to the ground. Count named links, not points.
        links = torch.cat((contacts['link_a'], contacts['link_b']), dim=1)
        valid = torch.cat((contacts['valid_mask'], contacts['valid_mask']), dim=1)
        valid &= (links >= self.robot.link_start) & (links < self.robot.link_end)
        valid &= ~torch.isin(links, self.foot_link_indices)
        load = contacts["normal_load"].repeat(1, 2)
        valid &= load > self.cfg.rewards.contact_force_threshold
        self.nonfoot_ground_link_count = unique_contact_count(links, valid)

        self.wheel_normal_force[:] = summed_normal_force(
            contacts, self.foot_link_indices
        )
        self.loaded_wheels[:] = (
            self.wheel_normal_force > self.cfg.rewards.contact_force_threshold
        )
        if hasattr(self, 'wheel_contact_lateral_speed'):
            self.wheel_ground_contacts = contacts

    def _compute_fallen_mask(self):
        return super()._compute_fallen_mask() | self.base_contact

    def update_task_state(self):
        self.straight_reference.advance(self.base_pos, self.base_quat, self.dt)
        if hasattr(self, 'recovering'):
            self._update_recovery()
            # Descriptive window only: pushed wheels and spontaneous catches share the same objective.
            if self.cfg.env.capture_transitions or getattr(self, 'training_diagnostics', None) is not None:
                pushed = self.active_push_force.ne(0).any(dim=(1, 2)) | self.active_push_torque.ne(0).any(dim=(1, 2))
                self.disturbance_ticks_left = torch.where(pushed, math.ceil(1. / self.dt),
                                                         (self.disturbance_ticks_left - 1).clamp_min(0))
                self.catch_outside_disturbance = self.balance_catch & (self.disturbance_ticks_left == 0)
            hip_load = self.torques[:, self.hip_indices].abs()
            self.hip_load_samples.add_(1)
            self.hip_squared_load.add_(hip_load.square())
            torch.maximum(self.hip_peak_load, hip_load, out=self.hip_peak_load)
            self.hip_loaded_ticks.add_(hip_load > self.cfg.rewards.recovery['hip_load_threshold_nm'])
        diagnostics = getattr(self, 'training_diagnostics', None)
        if diagnostics is not None:
            for key, value in self.straight_reference.diagnostics().items():
                diagnostics.add(key, value)
        from .phase import targets
        c = self.cfg.phase_guidance
        swing, clearance = targets(
            self.phase, self.commands, self.phase_offsets, c["stance_fraction"], c["apex_m"], self._step_demand())
        if self.cfg.config_version >= 9:
            swing = self._alignment_swing(swing)
            clearance = c["apex_m"] * swing
        self.desired_swing, self.desired_clearance = swing, clearance
        contacts = self.robot.get_contacts(exclude_self_contact=False, is_padded=True)
        self.undesired_self_pair_count = undesired_self_contacts(
            contacts, self.robot.link_start, self.self_contact_pairs,
            self.cfg.rewards.contact_force_threshold)

    def _alignment_swing(self, swing):
        """Set each wheel's minimum lift from its slope-adjusted hip error at swing onset."""
        low, high = self.cfg.phase_guidance["posture_gate_rad"]
        excess = (self.stand_hip_error - low).clamp(0., high - low)
        priority = excess / excess.amax(dim=1, keepdim=True).clamp_min(1e-6)
        # Keep the selected wheel through its swing even if the hip straightens in the air.
        ongoing = (self.swing_envelope > 0) & (swing > 0)
        priority = torch.where(ongoing, self.swing_priority, priority)
        self.swing_priority.copy_(torch.where(self._alignment_command()[:, None], priority, 1.))
        self.swing_envelope.copy_(swing)
        return swing * self.swing_priority

    def _alignment_command(self):
        """Standing or rolling with no requested lateral/yaw gait."""
        from .phase import demand
        return demand(self.commands) == 0

    def _update_recovery(self):
        c = self.cfg.rewards.recovery
        stand = self._stand_mask().bool()
        error = (self.dof_pos[:, self.hip_indices] - self.default_dof_pos[:, self.hip_indices]).abs()
        if self.cfg.config_version >= 7:
            # A level body can need unequal leg angles on a slope. Use the collision
            # surface for reward tolerance only; body gravity still drives balance.
            normal = self.ground_normal
            slope = torch.atan2(normal[:, :2].norm(dim=1), normal[:, 2])
            allowance = (.5 * slope).clamp_max(c['hip_exit_rad'])
            error = (error - allowance[:, None]).clamp_min(0.)
            self.stand_hip_error = error
        hip_error = error.amax(1)
        align = self._alignment_command() if self.cfg.config_version >= 9 else stand
        self.hip_error_ticks = (self.hip_error_ticks + 1) * (align & (hip_error > c['hip_enter_rad']))
        self.hip_settle_ticks = (self.hip_settle_ticks + 1) * (hip_error < c['hip_exit_rad'])
        settle = math.ceil(c['settle_s'] / self.dt)
        self.posture_correction |= self.hip_error_ticks >= math.ceil(c['hip_persistence_s'] / self.dt)
        self.posture_correction &= align & (self.hip_settle_ticks < settle)

        # Gravity remains body-referenced. A static 4-degree slope is inside the exit band.
        tilt = self.projected_gravity[:, :2].norm(dim=1)
        rate = self.base_ang_vel[:, :2].norm(dim=1)
        quiet = (tilt < math.sin(c['tilt_exit_rad'])) & (rate < c['rate_exit_rad_s'])
        self.catch_settle_ticks = (self.catch_settle_ticks + 1) * quiet
        trigger = (tilt > math.sin(c['tilt_enter_rad'])) | (rate > c['rate_enter_rad_s'])
        new_catch = trigger & ~self.balance_catch
        self.balance_catch |= trigger
        self.balance_catch &= self.catch_settle_ticks < settle
        was_recovering = self.recovering
        self.recovering = self.posture_correction | self.balance_catch
        self.recovery_ticks = (self.recovery_ticks + 1) * self.recovering
        relief_active = self.balance_catch if self.cfg.config_version >= 8 else self.recovering
        self.recovery_relief = relief_active.float()
        if 'relief_period_s' in c:
            if self.cfg.config_version >= 6 or 'moving_catch_cost' in c:
                # Rapid recurrences share a budget. A full quiet period re-arms a new catch,
                # independently of simulated pushes, command direction and terrain.
                rearmed = self.catch_settle_ticks >= math.ceil(c['relief_period_s'] / self.dt)
                self.relief_ticks = torch.where(new_catch & self.catch_armed, 1,
                                                self.relief_ticks + relief_active.long())
                self.relief_ticks.masked_fill_(rearmed & ~relief_active, 0)
                self.catch_armed = (self.catch_armed & ~new_catch) | rearmed
            else:
                self.relief_ticks = torch.where(new_catch, 1, self.relief_ticks + 1) * self.recovering
            elapsed = self.relief_ticks * self.dt / c['relief_period_s']
            self.recovery_relief *= (2. - elapsed).clamp(0., 1.)
        if self.command_resampling_enabled and getattr(self, '_fixed_command', None) is None:
            # Give an ongoing zero-command correction up to 3 s, then observe the settled stop.
            extend = stand & self.recovering & (self.recovery_ticks <= math.ceil(3. / self.dt))
            self.command_steps_left = torch.where(extend, self.command_steps_left.clamp_min(2), self.command_steps_left)
            settled = stand & was_recovering & ~self.recovering
            self.command_steps_left = torch.where(settled, self.command_steps_left.clamp_min(math.ceil(1. / self.dt)),
                                                  self.command_steps_left)

    def capture_task_state(self):
        state = self.straight_reference.diagnostics()
        if hasattr(self, 'terrain_kind'):
            state['terrain_kind'] = self.terrain_kind.clone()
        if hasattr(self, 'wheel_contact_lateral_speed'):
            state['wheel_contact_lateral_speed'] = self.wheel_contact_lateral_speed.clone()
        if hasattr(self, 'recovering'):
            for name in ('reset_kind', 'posture_correction', 'balance_catch', 'recovering', 'catch_outside_disturbance'):
                state[name] = getattr(self, name).clone()
            if self.cfg.config_version >= 7:
                state['stand_hip_error'] = self.stand_hip_error.clone()
        if hasattr(self, 'push_event_duration_steps'):
            for name in ('push_event_tier', 'push_event_duration_steps', 'push_event_impulse_ns'):
                state[name] = getattr(self, name).clone()
        if hasattr(self, 'command_sampling_tier'):
            state['command_sampling_tier'] = self.command_sampling_tier.clone()
        state.update(undesired_self_pair_count=self.undesired_self_pair_count.clone(),
                     nonfoot_ground_link_count=self.nonfoot_ground_link_count.clone())
        state.update(phase=self.phase.clone(), desired_clearance=self.desired_clearance.clone(),
                     desired_swing=self.desired_swing.clone(), wheel_thigh_dx=self.wheel_thigh_dx.clone(),
                     gait_demand=self._step_demand().clone())
        if self.cfg.env.capture_precision:
            state["wheel_center_body"] = self.wheel_center_body.clone()
        if getattr(self.cfg.env, "capture_closed_loop", False):
            # Preserve the issued/delayed action and cached loads before reset clears them.
            state["applied_actions"] = self.applied_actions.clone()
            state["wheel_normal_force"] = self.wheel_normal_force.clone()
            state["loaded_wheels"] = self.loaded_wheels.clone()
        if getattr(self.cfg.env, "capture_precision", False):
            for name in ("wheel_clearance", "wheel_link_quat", "wheel_reposition_velocity_body", "wheel_center_lateral_speed"):
                state[name] = getattr(self, name).clone()
        return state

    def _post_physics_step_callback(self):
        if self.cfg.phase_observation_mode in POSTURE_CLOCK_MODES:
            self.gait_state.copy_(self.next_gait_state)
        super()._post_physics_step_callback()
        # Reward/capture used the phase observed by the action just integrated.
        # Only now advance to the next boundary. Getters never advance phase.
        self.phase.add_(self.dt / self.cfg.phase_guidance["period_s"]).remainder_(1.)

    # Episode reset

    def reset(self):
        if not getattr(self.cfg.init_state, 'stand_reset', None):
            return super().reset()
        # First inference at handover sees measured q, zero issued action and phase zero.
        self.reset_idx(self.all_env_ids)
        self.reset_buf.zero_()
        self.time_out_buf.zero_()
        self._update_robot_state()
        self.compute_observations()
        return self.get_observations(), self.extras

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if getattr(self, 'quiet_sensors', None) is not None and self.add_noise:
            self.quiet_sensors.reset(env_ids, self.common_step_counter)
        if hasattr(self, 'recovering'):
            # A new episode has no preceding motion command to release.
            self.commands[env_ids] = 0.
            ticks = self.hip_load_samples[env_ids, None].clamp_min(1)
            rms = (self.hip_squared_load[env_ids] / ticks).sqrt().mean(0)
            peak = self.hip_peak_load[env_ids].amax(0)
            duration = self.hip_loaded_ticks[env_ids].float().mean(0) * self.dt
        super().reset_idx(env_ids)
        if getattr(self, 'leg_drive', None) is not None:
            self.leg_drive.reset(self, env_ids)
        if hasattr(self, 'recovering'):
            for col, joint in enumerate(self.hip_indices):
                leg = self.joint_names[joint].split('_')[0]
                self.extras['episode'][f'{leg}_hip_rms_Nm'] = rms[col]
                self.extras['episode'][f'{leg}_hip_peak_Nm'] = peak[col]
                self.extras['episode'][f'{leg}_hip_above_threshold_s'] = duration[col]
            self.hip_squared_load[env_ids] = 0.
            self.hip_peak_load[env_ids] = 0.
            self.hip_loaded_ticks[env_ids] = 0
            self.hip_load_samples[env_ids] = 0
            for timer in (self.hip_error_ticks, self.hip_settle_ticks, self.catch_settle_ticks,
                          self.recovery_ticks, self.relief_ticks, self.posture_correction, self.balance_catch,
                          self.recovering, self.recovery_relief):
                timer[env_ids] = 0
            self.catch_armed[env_ids] = True
            self.catch_outside_disturbance[env_ids] = False
            self.disturbance_ticks_left[env_ids] = (self.reset_kind[env_ids] != 0).long() * math.ceil(1. / self.dt)
            if self.command_resampling_enabled and getattr(self, '_fixed_command', None) is None:
                post_stand = env_ids[self.reset_kind[env_ids] != 0]
                self._hold_standing(post_stand, self.cfg.commands.long_stand_duration_range)
        # Shared reset has changed simulator pose, but cached base buffers still
        # describe the terminal state. Latch only these environments at their
        # actual new pose, after the terminal reward/capture has completed.
        self.straight_reference.set_command(
            self.commands, self.robot.get_pos(), self.robot.get_quat(), env_ids, reset=True)
        self.phase[env_ids] = (torch.rand(len(env_ids), device=self.device)
                              if self.cfg.phase_guidance["randomize_reset"] else 0.)
        if self.cfg.phase_observation_mode in POSTURE_CLOCK_MODES:
            self.gait_state[env_ids] = 0
        if self.cfg.config_version >= 9:
            self.swing_envelope[env_ids] = 0
            self.swing_priority[env_ids] = 0
        # Installed Genesis 1.4.1 Scene.reset restores state, retaining DOF info
        # (including build-time armature samples) and link mass/COM/inertia.
        self.wheel_clearance[env_ids] = 0
        self.wheel_normal_force[env_ids] = 0
        self.loaded_wheels[env_ids] = False
        self.wheel_center_lateral_speed[env_ids] = 0
        if hasattr(self, 'wheel_contact_lateral_speed'):
            self.wheel_contact_lateral_speed[env_ids] = 0

    def _sample_reset_positions(self, env_ids):
        if not hasattr(self, 'reset_templates'):
            return super()._sample_reset_positions(env_ids)
        cfg = self.cfg.init_state.stand_reset
        n = len(env_ids)
        override = getattr(self, 'reset_kind_override', None)
        kind = (torch.multinomial(self.reset_probabilities, n, replacement=True) if override is None
                else override[env_ids])
        self.reset_kind[env_ids] = kind
        source = torch.randint(len(self.reset_templates), (n,), device=self.device)
        residual = self.reset_templates[source]
        # Preserve the measured four-leg stance and both side signs on each axle.
        scale = torch.empty(n, 2, device=self.device).uniform_(*cfg['hip_axle_scale'])
        residual[:, self.hip_indices] *= scale.repeat_interleave(2, dim=1)
        residual *= (kind != 0)[:, None]
        amplitude = self.cfg.init_state.joint_position_noise
        if self.cfg.config_version >= 5 and amplitude:
            legs = self.leg_action_indices
            residual[:, legs] += torch.empty(n, len(legs), device=self.device).uniform_(-amplitude, amplitude)
        hips = residual[:, self.hip_indices]
        if self.cfg.config_version >= 6 and amplitude:
            # Keep the measured outward stance even at the ends of the jitter interval.
            outward = (hips * self.hip_outward_sign).clamp(min=self.hip_outward_low, max=self.hip_outward_high)
            hips = torch.where((kind != 0)[:, None], self.hip_outward_sign * outward, hips)
        side = torch.randint(4, (n, 1), device=self.device)
        challenge = torch.empty(n, 1, device=self.device).uniform_(*cfg['challenge_hip_rad'])
        selected = hips.gather(1, side)
        hips.scatter_(1, side, torch.where(kind[:, None] == 2, challenge * selected.sign(), selected))
        residual[:, self.hip_indices] = hips
        # Matched material comparisons request identical starts for named screen rows.
        pairs = getattr(self, 'reset_pairs', None)
        if pairs and len(env_ids) == self.num_envs and torch.equal(env_ids, self.all_env_ids):
            source, target = zip(*pairs)
            residual[list(target)] = residual[list(source)]
            self.reset_kind[list(target)] = self.reset_kind[list(source)]
        return self.default_dof_pos + residual

    def _reset_root_states(self, env_ids):
        super()._reset_root_states(env_ids)
        if not (getattr(self.cfg.init_state, 'stand_reset', None) or self.height_samples is not None):
            return
        from robot_gym.utils.diagnostics import cylinder_clearance
        # Genesis setters refresh forward kinematics without integrating any environment.
        feet = self.robot.get_links_pos(self.foot_link_indices_local, envs_idx=env_ids)
        quat = self.robot.get_links_quat(self.foot_link_indices_local, envs_idx=env_ids)
        gaps = cylinder_clearance(feet, quat, *self.wheel_geometry,
                                  surface=self.terrain_surface, vertical=True)
        pos = self.robot.get_pos(envs_idx=env_ids)
        clearance = self.cfg.init_state.pos[2] - self.cfg.rewards.base_height_target
        pos[:, 2] += clearance - gaps.amin(dim=1)
        self.robot.set_pos(pos, envs_idx=env_ids, zero_velocity=False)

    def _refresh_after_reset(self, env_ids):
        # Genesis clears only these rows' manifolds. Preserve custom contact hooks
        # and historical replay, and query normally for instrumented measurements.
        if (type(self) is not Go2WEnv or getattr(self.cfg, "physics_state_version", 1) < 2
                or getattr(self, "physics_diagnostics", None) is not None):
            return super()._refresh_after_reset(env_ids)
        self.foot_contacts[env_ids] = False
        self.foot_normal_force[env_ids] = 0.
        self.base_contact[env_ids] = False
        self.nonfoot_contact_count[env_ids] = 0.
        if hasattr(self, "wheel_ground_contacts"):
            self.wheel_ground_contacts["valid_mask"][env_ids] = False
            self.wheel_ground_contacts["normal_load"][env_ids] = 0.
        self._update_robot_state(refresh_contacts=False)

    # Commands, actuators and disturbances

    def _reset_command_timer(self, env_ids):
        n = len(env_ids)
        if not n:
            return
        cfg = self.cfg.commands
        short = self._sample_interval_steps(
            cfg.short_command_duration_range, n, self.dt
        )
        sustained = self._sample_interval_steps(
            cfg.sustained_command_duration_range, n, self.dt
        )
        # Duration is independent of command family, balancing fast response with sustained tracking.
        use_sustained = (
            torch.rand(n, device=self.device) < cfg.sustained_command_probability
        )
        self.command_steps_left[env_ids] = torch.where(use_sustained, sustained, short)

    def _resample_commands(self, env_ids):
        from .phase import step_demand

        if self._apply_fixed_command(env_ids):
            return
        self._reset_command_timer(env_ids)
        n = len(env_ids)
        if not n:
            return
        families = torch.multinomial(self.command_mixture, n, replacement=True)
        release = self.cfg.commands.sampling.get('release_probability', 0.)
        if release:
            moving = (self.commands[env_ids] != 0).any(dim=1)
            families = families.masked_fill(moving & (torch.rand(n, device=self.device) < release), 0)
        if hasattr(self, "diagnostic_command_families"):
            self.diagnostic_command_families[env_ids] = families
        elif getattr(self, "training_diagnostics", None) is not None:
            self.training_diagnostics.command_families[env_ids] = families
        cmd, tier = navigation_commands(families, self.command_ranges, self.cfg.commands)
        if hasattr(self, 'command_sampling_tier'):
            self.command_sampling_tier[env_ids] = tier
        cmd[:, :2] *= (
            torch.linalg.vector_norm(cmd[:, :2], dim=1)
            > self.cfg.commands.linear_deadzone
        ).unsqueeze(1)
        cmd[:, 2] *= cmd[:, 2].abs() > self.cfg.commands.yaw_deadzone
        if self.cfg.config_version >= 9:
            # Give a stepping robot time to realign during forward or reverse rolling.
            straight = (cmd[:, 0] != 0) & (cmd[:, 1:] == 0).all(dim=1)
            handoff = straight & (step_demand(self.commands[env_ids]) > 0)
            min_ticks = math.ceil(2 * self.cfg.phase_guidance['period_s'] / self.dt)
            self.command_steps_left[env_ids] = torch.maximum(self.command_steps_left[env_ids], handoff * min_ticks)
        self.commands[env_ids] = cmd
        stand_ids = env_ids[families == 0]
        long_ids = stand_ids[
            torch.rand(len(stand_ids), device=self.device)
            < self.cfg.commands.long_stand_probability
        ]
        self.command_steps_left[long_ids] = self._sample_interval_steps(
            self.cfg.commands.long_stand_duration_range, len(long_ids), self.dt
        )
        cfg = self.cfg.commands
        if release:
            self._hold_standing(env_ids[moving & (families == 0)], cfg.long_stand_duration_range)
        # These are segment probabilities. Preserve already drawn 8-15 s holds.
        eligible = ((families == 3) | (families == 5) | (families == 6))
        eligible &= step_demand(self.commands[env_ids]) > 0
        eligible &= self.command_steps_left[env_ids] < round(cfg.holds["long_hold_s"][0] / self.dt)
        selected = env_ids[eligible & (torch.rand(n, device=self.device) < cfg.discovery_segment_probability)]
        self.command_steps_left[selected] = self._sample_interval_steps(
            cfg.discovery_segment_duration_range, len(selected), self.dt)
        c = self.cfg.commands.holds
        self.command_hold_kind[env_ids] = 0
        family_names = ('stand', 'straight', 'arc', 'yaw', 'precision', 'lateral', 'mixed')
        eligible_ids = torch.tensor([family_names.index(name) for name in c['eligible_families']],
                                    device=self.device)
        eligible = torch.isin(families, eligible_ids)
        draw = torch.rand(n, device=self.device)
        p = c["long_hold_probability"]
        for kind, mask, duration in (
            (1, eligible & (draw < p), c["long_hold_s"]),
            (2, eligible & (draw >= p) & (draw < p+c["extended_hold_probability"]), c["extended_hold_s"]),
        ):
            selected = env_ids[mask]
            self.command_steps_left[selected] = self._sample_interval_steps(duration, len(selected), self.dt)
            self.command_hold_kind[selected] = kind
        self.straight_reference.set_command(self.commands, self.base_pos, self.base_quat, env_ids)

    def _hold_standing(self, ids, duration_range):
        """Allow time to settle on takeover and after a push during a sampled stand."""
        self.commands[ids] = 0.
        duration = self._sample_interval_steps(duration_range, len(ids), self.dt)
        self.command_steps_left[ids] = torch.maximum(self.command_steps_left[ids], duration)
        self.command_sampling_tier[ids] = 0
        if hasattr(self, 'diagnostic_command_families'):
            self.diagnostic_command_families[ids] = 0

    def set_commands(self, commands):
        """Diagnostic command batches; use the same boundary latch as sampling.

        Call before recomputing observations/action selection. Identical values
        do nothing to the reference. This setter never corrects a command.
        """
        self.commands[:] = torch.as_tensor(commands, dtype=self.commands.dtype, device=self.device)
        self.straight_reference.set_command(self.commands, self.base_pos, self.base_quat, self.all_env_ids)

    def set_fixed_command(self, command):
        super().set_fixed_command(command)
        if command is None:
            # Unpinning changes the critic's remaining-time convention, not the anchor.
            self.compute_observations()

    def _apply_fixed_command(self, env_ids=None):
        applied = super()._apply_fixed_command(env_ids)
        if applied:
            ids = self.all_env_ids if env_ids is None else env_ids
            self.straight_reference.set_command(self.commands, self.base_pos, self.base_quat, ids)
        return applied

    def _sample_pushes(self):
        mixture = self.cfg.domain_rand.push_force_mixture
        self.next_push_steps -= 1
        ids = (self.next_push_steps <= 0).nonzero().flatten()
        if not len(ids):
            return
        dr = self.cfg.domain_rand
        force, tier = horizontal_push_force(torch.rand((len(ids), 3), device=self.device), mixture)
        self.push_force[ids, 0] = force
        self.push_torque[ids] = 0.
        height_range = getattr(dr, 'push_height_range_m', None)
        if height_range:
            low, high = height_range
            height = low + (high - low) * torch.rand(len(ids), device=self.device)
            height *= torch.rand(len(ids), device=self.device) < 0.5
            self.push_torque[ids, 0] = push_moment(force, height)
            if self.command_resampling_enabled:
                standing = ids[(self.commands[ids] == 0).all(dim=1)]
                self._hold_standing(standing, self.cfg.commands.long_stand_duration_range)
        duration = self._sample_interval_steps(dr.push_duration_range_s, len(ids), self.cfg.sim.dt)
        self.push_steps_left[ids] = duration
        self.next_push_steps[ids] = self._sample_interval_steps(dr.push_interval_range_s, len(ids), self.dt)
        self.push_event_tier[ids] = tier
        self.push_event_duration_steps[ids] = duration
        impulse = force.norm(dim=1) * duration * self.cfg.sim.dt
        self.push_event_impulse_ns[ids] = impulse
        diagnostics = getattr(self, 'training_diagnostics', None)
        if diagnostics is not None:
            # Event-weighted records, once per draw; never once per reapplication.
            diagnostics.add('push_event_tier_fraction', torch.nn.functional.one_hot(tier, 3))
            diagnostics.add('push_event_duration_physics_ticks', duration)
            diagnostics.add('push_event_impulse_ns', impulse)

    # Observations

    def velocity_estimator_spec(self):
        """Wheel angles stay excluded; all wheel speeds and issued actions remain."""
        legs, joints = len(self.leg_action_indices), self.num_actions
        mode = self.cfg.phase_observation_mode
        phase = f'{mode}_phase' if mode in POSTURE_CLOCK_MODES else 'demand_phase'
        blocks = [("body_gyro", 3, "rad/s", self.obs_scales.ang_vel),
                  ("projected_gravity", 3, "unit vector", 1.),
                  ("command", 3, "m/s, m/s, rad/s", self.commands_scale.tolist()),
                  ("leg_position_offset", legs, "rad", self.obs_scales.dof_pos),
                  ("joint_velocity", joints, "rad/s", self.obs_scales.dof_vel),
                  ("previous_issued_clipped_action", joints, "dimensionless", 1.),
                  (phase, 2, "dimensionless", 1.)]
        from robot_gym.utils.velocity_estimator import feature_spec
        return feature_spec(self, blocks, {"command", "previous_issued_clipped_action", phase})

    def _get_noise_scale_vec(self, cfg):
        self.add_noise = cfg.noise.add_noise
        n = cfg.noise.noise_scales
        scale = torch.zeros(self.num_obs, device=self.device)
        if cfg.config_version < 6:
            scale[:3] = n.lin_vel * self.obs_scales.lin_vel
            scale[3:6] = n.ang_vel * self.obs_scales.ang_vel
            scale[6:9] = n.gravity
        scale[12:24] = n.dof_pos * self.obs_scales.dof_pos
        scale[24:40] = n.dof_vel * self.obs_scales.dof_vel
        scale[24 + torch.tensor(self.wheel_action_indices, device=self.device)] = (
            n.wheel_vel * self.obs_scales.dof_vel
        )
        return scale * cfg.noise.noise_level

    def measured_observations(self, clean):
        sample = clean
        drive = getattr(self, 'leg_drive', None)
        if drive is not None:
            sample = clean.clone()
            sample[:, 12:24] += drive.state[..., 0] * self.obs_scales.dof_pos
            sample[:, [24 + i for i in self.leg_action_indices]] += drive.state[..., 1] * self.obs_scales.dof_vel
        sensors = getattr(self, 'quiet_sensors', None)
        if sensors is None:
            return super().measured_observations(sample)
        if self.add_noise:
            sample = sensors.observe(sample, self.common_step_counter, self.noise_scale_vec,
                                     self.obs_scales, self.cfg.noise.noise_level)
        history = getattr(self, 'sensor_history', None)
        if history is None:
            return sample
        self.velocity_target = self.base_lin_vel.clone()
        return history.observe(sample, None, self.common_step_counter)

    def compute_observations(self):
        # Truth remains available for supervision, critic and rewards. Substitution
        # happens in the inference/PPO composition, never in base_lin_vel.
        self.obs_buf = torch.cat(
            (
                self.base_lin_vel * self.obs_scales.lin_vel,
                self.base_ang_vel * self.obs_scales.ang_vel,
                self.projected_gravity,
                self.commands * self.commands_scale,
                (self.dof_pos - self.default_dof_pos)[:, self.leg_action_indices]
                * self.obs_scales.dof_pos,
                self.dof_vel * self.obs_scales.dof_vel,
                self.actions,
            ),
            dim=-1,
        )
        from .phase import clock_observation, posture_clock_state
        mode = self.cfg.phase_observation_mode
        gated = mode in POSTURE_CLOCK_MODES
        # Acquire hip encoders first. With an estimator these may be held or delayed.
        clock = clock_observation(self.phase, self.commands, 'unconditional' if gated else mode)
        self.obs_buf = torch.cat((self.obs_buf, clock), dim=-1)
        clean = self.obs_buf
        history = getattr(self, 'sensor_history', None)
        fresh = ~history.valid if gated and history is not None else None
        measured = self.measured_observations(clean)
        if measured is not None:
            self.obs_buf = measured
        elif self.add_noise:
            self.obs_buf += (
                2 * torch.rand_like(self.obs_buf) - 1
            ) * self.noise_scale_vec
        if gated:
            hip_error = self.obs_buf[:, self.hip_obs_columns] / self.obs_scales.dof_pos
            self.next_gait_state.copy_(posture_clock_state(self.phase, self.commands, hip_error,
                                                          self.gait_state, self.cfg.phase_guidance, self.dt, mode))
            clock = clock * self.next_gait_state[:, :1]
            self.obs_buf[:, -2:] = clock
            clean[:, -2:] = clock
            if history is not None:
                # The clock is live controller state. Pad the first genuine frame
                # after reset; subsequent refreshes change only the newest frame.
                history.history[:, -1, -2:] = clock
                history.history[fresh, :, -2:] = clock[fresh, None]
                history.initial_frame[fresh, -2:] = clock[fresh]
        relative = self.straight_reference.critic_features(self.command_steps_left, self.command_resampling_enabled, self.dt)
        fields = [clean if measured is not None else self.obs_buf, relative]
        if self.cfg.config_version >= 6:
            fields.append(self._recovery_critic_features())
        self.privileged_obs_buf = torch.cat(fields, dim=-1)

    def _recovery_critic_features(self):
        """Bounded, sagittally invariant state of the recovery objective and command hold."""
        c = self.cfg.rewards.recovery
        return torch.stack((self.posture_correction, self.balance_catch, self.recovery_relief,
            self.hip_error_ticks * (self.dt / c['hip_persistence_s']),
            self.hip_settle_ticks * (self.dt / c['settle_s']),
            self.catch_settle_ticks * (self.dt / c['relief_period_s']),
            self.recovery_ticks * (self.dt / 3.),
            self.relief_ticks * (self.dt / (2 * c['relief_period_s'])), self.catch_armed), dim=-1).clamp_(0., 1.)

    # Rewards

    def _step_demand(self):
        from .phase import demand
        if self.cfg.phase_observation_mode in POSTURE_CLOCK_MODES:
            return self.next_gait_state[:, 0]
        return demand(self.commands)

    def _tracking_axis(self, axis):
        from .phase import broad_precision_tracking
        actual = self.base_lin_vel[:, axis] if axis < 2 else self.base_ang_vel[:, 2]
        c = self.cfg.rewards.common_tracking
        return broad_precision_tracking(self.commands[:, axis] - actual, c['broad_scales'][axis],
                                        c['precision_scales'][axis], c['beta'][axis], c['precision_kernel'])

    def _phased_cost(self, cost):
        if hasattr(self, 'recovering'):
            return cost * (1. - self.recovery_relief)
        return cost

    def _reward_straight_cross_track(self):
        return self.straight_reference.cross_track_cost()

    def _reward_straight_heading(self):
        return self.straight_reference.heading_cost()

    def _reward_tracking_x(self):
        return self._tracking_axis(0)

    def _reward_tracking_y(self):
        return self._tracking_axis(1)

    def _reward_tracking_yaw(self):
        return self._tracking_axis(2)

    def _reward_phase_clearance(self):
        from .phase import clearance_error, huber
        c = self.cfg.rewards.phase_objective
        scale = c["clearance_scale_m"]
        upper = self.swing_envelope * self.cfg.phase_guidance["apex_m"] if self.cfg.config_version >= 9 else None
        cost = clearance_error(self.wheel_clearance, self.desired_clearance, scale, upper)
        if self.cfg.config_version >= 8:
            # During a catch, charge the missed planned lift but allow any foot to land.
            planted = huber(self.desired_clearance / scale).mean(dim=1)
            return torch.lerp(cost, planted, self.recovery_relief)
        cost = self._phased_cost(cost)
        if self.cfg.config_version == 7:
            from .phase import corrective_clearance_error
            limits = self.cfg.rewards.recovery
            band = limits['hip_enter_rad'] - limits['hip_exit_rad']
            urgency = ((self.stand_hip_error - limits['hip_exit_rad']) / band).clamp(0., 1.)
            correction = corrective_clearance_error(self.wheel_clearance, self.wheel_normal_force,
                urgency * c['correction_clearance_m'], scale, self.cfg.rewards.contact_force_threshold,
                self.nominal_support_load, c['unload_share'], 1. - self.balance_catch * self.recovery_relief)
            cost = torch.where(self.posture_correction, correction, cost)
        return cost

    def _reward_phase_support(self):
        from .phase import support_error
        cost = support_error(self.wheel_normal_force, self.desired_swing, self.nominal_support_load,
                             self.swing_envelope if self.cfg.config_version >= 9 else None)
        if self.cfg.config_version >= 8:
            # The nominal-load baseline removes the benefit of triggering a catch to skip swing.
            return torch.lerp(cost, self.desired_swing.mean(dim=1), self.recovery_relief)
        return self._phased_cost(cost)

    def _reward_wheel_corridor(self):
        from .phase import corridor_error
        c = self.cfg.rewards.phase_objective
        swing = self.swing_envelope if self.cfg.config_version >= 9 else self.desired_swing
        cost = corridor_error(self.wheel_thigh_dx, self.dx_reference, swing,
                              c["corridor_stance_m"], c["corridor_swing_m"], c["corridor_scale_m"])
        # Repositioning guidance is active only for requested stepping.
        return self._phased_cost(self._step_demand() * cost)

    def _reward_reference_height(self):
        from .phase import huber
        c = self.cfg.rewards.phase_objective
        height = getattr(self, 'base_clearance', self.base_pos[:, 2])
        error = torch.relu((height - self.cfg.rewards.base_height_target).abs() - c["height_tolerance_m"])
        return huber(error / c["height_scale_m"])

    def _reward_hip_alignment(self):
        # Only discourage lateral splay. The policy can choose thigh/calf angles under load.
        from .phase import huber
        c = self.cfg.rewards.reference_pose
        hips = huber(self.stand_hip_error / c['scales_rad']['hip'])
        weight = torch.maximum(self._stand_mask(), c['rolling_hip_fraction'] * self._alignment_command())
        return weight * .5 * (hips.sum(dim=1) + hips.amax(dim=1))

    def _reward_reference_pose(self):
        from .phase import reference_pose_error
        legs = self.leg_action_indices
        reference = self.default_dof_pos[:, legs]
        if hasattr(self, 'stand_reference_legs'):
            reference = torch.where((self.commands[:, :3] == 0).all(dim=1, keepdim=True),
                                    self.stand_reference_legs, reference)
        cost = reference_pose_error(self.dof_pos[:, legs], reference,
                                    self.reference_pose_scales, self.commands, self.cfg.rewards.reference_pose)
        if hasattr(self, 'recovering'):
            from .phase import huber
            hip = self.hip_indices
            scale = self.cfg.rewards.reference_pose['scales_rad']['hip']
            if self.cfg.config_version >= 8:
                # Each corrected hip contributes even when a second hip is equally far out.
                hips = huber(self.stand_hip_error / scale)
                hip_cost = .5 * (hips.sum(dim=1) + hips.amax(dim=1))
                move = self._posture_motion()
                cost *= 1. - move * (1. - self.cfg.rewards.recovery['free_joint_fraction'])
                weight = self._stand_mask()
                if self.cfg.config_version >= 9:
                    rolling = self.cfg.rewards.reference_pose['rolling_hip_fraction']
                    weight = torch.maximum(weight, rolling * self._alignment_command())
                return cost + weight * hip_cost + .25 * self.balance_catch
            if self.cfg.config_version >= 7:
                hip_cost = huber(self.stand_hip_error.amax(1) / scale)
            else:
                worst = (self.dof_pos[:, hip] - self.default_dof_pos[:, hip]).abs().amax(1)
                hip_cost = .5 * huber(worst / scale)
            cost = torch.lerp(cost, cost * self.cfg.rewards.recovery['free_joint_fraction'], self.recovery_relief)
            # Keep worst-hip error expensive throughout a stand and charge time spent recovering.
            cost = cost + self._stand_mask() * hip_cost + .25 * self.recovering
            if 'moving_catch_cost' in self.cfg.rewards.recovery:
                cost += self.cfg.rewards.recovery['moving_catch_cost'] * self.balance_catch * self._step_demand()
        return cost

    def _posture_motion(self):
        """Relax the leg pose during an alignment step or a short emergency catch."""
        align = self._alignment_command() if self.cfg.config_version >= 9 else self._stand_mask()
        return torch.maximum(align * self._step_demand(), self.recovery_relief)

    def _reward_wheel_rate_zero(self):
        # Suppress wheel spinning/slipping at rest, separately from body tracking.
        cost = self._stand_mask() * self.dof_vel[:, self.wheel_action_indices].square().mean(dim=1)
        if hasattr(self, 'recovering'):
            motion = self._posture_motion() if self.cfg.config_version >= 8 else self.recovery_relief
            cost = torch.lerp(cost, self.cfg.rewards.recovery['wheel_rate_fraction'] * cost, motion)
        return cost

    def _reward_contact_safety(self):
        return (self.nonfoot_ground_link_count + self.undesired_self_pair_count).clamp(max=4)

    def _reward_sensor_vertical_velocity(self):
        # Actual left-imager location and its virtual sagittal mirror, along the local normal.
        return self.sensor_vz_squared

    def _reward_lateral_wheel_scrub(self):
        speed = getattr(self, 'wheel_contact_lateral_speed', self.wheel_center_lateral_speed)
        if self.cfg.config_version >= 7:
            # Integrated over policy time, this charges lateral sliding distance.
            # Slow dragging costs as much per metre as fast dragging.
            contact = (self.wheel_normal_force / self.cfg.rewards.contact_force_threshold).clamp(0., 1.)
            return (contact * speed.abs()).mean(dim=1) / self.cfg.rewards.scrub_speed_scale_m_s
        weight = self._step_demand()
        if hasattr(self, 'posture_correction') and 'posture_scrub_fraction' in self.cfg.rewards.recovery:
            correction = self.posture_correction * self.cfg.rewards.recovery['posture_scrub_fraction']
            weight = torch.maximum(weight, correction) * (1. - self.balance_catch * self.recovery_relief)
        return weight * (self.loaded_wheels * speed.square()).mean(dim=1)

    def _reward_insufficient_support(self):
        required = 2 - self.recovery_relief if hasattr(self, 'recovering') else 2
        support = self.loaded_wheels if getattr(self.cfg, "physics_state_version", 1) >= 2 else self.wheel_normal_force > 6
        return torch.relu(required - support.sum(dim=1)).square()

    def _reward_normalized_effort(self):
        # Clipped instantaneous P/V control effort; an effort surrogate, not measured mechanical energy.
        effort = (self.torques / self.torque_limits).square()
        if self.cfg.config_version >= 11:
            legs = effort[:, self.leg_action_indices].mean(dim=1) + effort[:, self.hip_indices].amax(dim=1)
            return self._leg_motion_cost_fraction() * legs + effort[:, self.wheel_action_indices].mean(dim=1)
        cost = effort[:, self.leg_action_indices].mean(dim=1) + effort[:, self.wheel_action_indices].mean(dim=1)
        if hasattr(self, 'hip_indices'):
            cost += effort[:, self.hip_indices].amax(dim=1)
        return cost

    def _reward_leg_action_rate(self):
        if self.cfg.config_version >= 15:
            return self._target_change(self.leg_action_indices)
        cost = (self.actions - self.last_actions)[:, self.leg_action_indices].square().sum(dim=1)
        if self.cfg.config_version >= 10:
            quiet = self._stand_mask() * (1. - self._posture_motion())
            base = self._leg_motion_cost_fraction() if self.cfg.config_version >= 11 else 1.
            cost *= base + (self.cfg.rewards.quiet_stand_rate_multiplier - 1.) * quiet
        return cost

    def _leg_motion_cost_fraction(self):
        return 1. - (1. - self.cfg.rewards.recovery['free_joint_fraction']) * self._posture_motion()

    def _target_change(self, indices):
        delta = (self.actions - self.last_actions) * self.action_scale
        return delta[:, indices].square().sum(dim=1)

    def _reward_action_excess(self):
        # A saturated actuator hides exploration from physical slew costs. Only
        # charge the part of a request that no actuator could execute.
        excess = (self.requested_actions - self.actions) / self.action_limits
        return excess.square().sum(dim=1)

    def _reward_motor_load(self):
        # Keep a load cost even at zero velocity. Extra weight on the hottest hip proxy.
        d = self.leg_drive
        leg = (d.squares * d.load_weights).sum(dim=1) + d.squares[:, d.hips].amax(dim=1)
        return leg / self.cfg.control.decimation + self.torques[:, self.wheel_action_indices].square().sum(dim=1)

    def _reward_positive_power(self):
        # Legs sampled at the four PD updates, wheel control force at the policy boundary.
        wheels = self.wheel_action_indices
        wheel_power = (self.torques[:, wheels] * self.dof_vel[:, wheels]).relu().sum(dim=1)
        return self.leg_drive.positive_power / self.cfg.control.decimation + wheel_power

    def _reward_stand_hip_effort(self):
        # A sustained load on just one abduction motor also incurs a cost.
        squared = self.torques[:, self.hip_indices].square()
        weight = self._stand_mask()
        if self.cfg.config_version >= 11:
            weight = weight * (1. - self._posture_motion())
        return weight * .5 * (squared.mean(dim=1) + squared.amax(dim=1))

    def _reward_wheel_action_rate(self):
        if self.cfg.config_version >= 15:
            return self._target_change(self.wheel_action_indices)
        return (self.actions - self.last_actions)[:, self.wheel_action_indices].square().sum(dim=1)
