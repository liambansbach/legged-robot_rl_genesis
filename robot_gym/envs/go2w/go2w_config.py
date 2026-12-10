"""The single current Go2-W training configuration.

Edit parameters here for the next experiment. Every run saves its resolved
config.yaml; historical training presets are deliberately not reconstructed.
"""

import copy
import math
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from robot_gym.envs.base.base_config import BaseConfig
from robot_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO
from .straight_motion import CRITIC_REFERENCE_FIELDS, CRITIC_RECOVERY_FIELDS


SIDES = ("FL", "FR", "RL", "RR")
# One numeric reference for action offsets, q-q_ref observations, pose reward,
# nominal resets and measured-URDF FK. Wheel angles are excluded from pose cost.
JOINT_REFERENCE = {"hip": 0.0, "thigh": 0.70, "calf": -1.40, "foot": 0.0}
LEG_JOINTS = [f"{side}_{joint}_joint" for side in SIDES for joint in JOINT_REFERENCE if joint != "foot"]
WHEEL_JOINTS = [f"{side}_foot_joint" for side in SIDES]
# Rounded bilateral Go2 SysID family means (IIT DLS Lab, IsaacLab fit).
# The wheel has only a Go2-W model prior. See docs/go2w_training.md.
JOINT_ARMATURE = {"hip": .017, "thigh": .019, "calf": .036, "foot": .010}
MEASURED_URDF = "go2w_measured_ed8dc93.urdf"
MEASURED_SHA256 = "d298cc7bf4894e869840bdab9ac60f09548d998444018e61854636cff46b1d8c"
SPAWN_CLEARANCE = 0.003  # Reset clearance, never added to the reward height.


def joint_reference():
    """Independent named copy of the canonical reference for all four legs."""
    return {f"{side}_{joint}_joint": angle for side in SIDES
            for joint, angle in JOINT_REFERENCE.items()}


def stand_residuals(fr, fl, rr, rl):
    """Audit motor order. Each triple is measured q minus that source's own reference."""
    return {f"{side}_{joint}_joint": value
            for side, triple in zip(("FR", "FL", "RR", "RL"), (fr, fl, rr, rl))
            for joint, value in zip(("hip", "thigh", "calf"), triple)}


@lru_cache(maxsize=2)
def reference_geometry(with_centers=False):
    """Design geometry from the measured URDF; no simulation or equilibrium claim."""
    from robot_gym.utils.urdf_reader import URDFReader
    from robot_gym.utils.diagnostics import urdf_link_poses, wheel_cylinders
    path = URDFReader(MEASURED_URDF).robot_file_path_absolute
    names = [f"{side}_foot" for side in ("FL", "FR", "RL", "RR")]
    offset, axis, radius, width = [x.cpu().numpy() for x in wheel_cylinders(path, names)]
    poses = urdf_link_poses(path, joint_reference())
    centers = np.array([poses[n][:3, 3] + poses[n][:3, :3] @ offset[i] for i, n in enumerate(names)])
    axes = np.array([poses[n][:3, :3] @ axis[i] for i, n in enumerate(names)])
    gaps = centers[:, 2] - radius * np.sqrt(np.maximum(0, 1 - axes[:, 2] ** 2)) - width * abs(axes[:, 2])
    height = float(-gaps.min())
    if np.ptp(gaps) > 1e-4:
        raise ValueError("Go2-W reference has inconsistent wheel floor gaps")
    dx = [float(centers[i, 0] - poses[n.replace('_foot', '_thigh')][0, 3]) for i, n in enumerate(names)]
    return (height, dx, centers.tolist()) if with_centers else (height, dx)


def check_target_intervals(cfg, reader=None):
    """Candidate offsets must remain at least 0.02 rad inside the authored hard limits."""
    from robot_gym.utils.urdf_reader import URDFReader

    root = (reader or URDFReader(cfg.asset.robot_file)).root
    intervals = {}
    for name in LEG_JOINTS:
        limit = root.find(f"joint[@name='{name}']/limit")
        lower, upper = float(limit.get("lower")), float(limit.get("upper"))
        offset = cfg.control.action_scale[name] * cfg.normalization.clip_actions
        nominal = cfg.init_state.default_joint_angles[name]
        low, high = nominal - offset, nominal + offset
        if not np.isfinite([lower, upper, low, high]).all() or not (
            lower + 0.02 <= low <= high <= upper - 0.02
        ):
            raise ValueError(
                f"{name}: target [{low}, {high}] violates URDF [{lower}, {upper}] with 0.02 rad margin"
            )
        intervals[name] = [low, high]
    return intervals


class GO2WCfg(BaseConfig):
    def __init__(self):
        super().__init__()
        height, dx, centers = reference_geometry(with_centers=True)
        self.init_state.pos = [0.0, 0.0, height + SPAWN_CLEARANCE]
        self.rewards.base_height_target = height
        self.rewards.phase_objective["wheel_thigh_dx_reference_m"] = list(dx)
        self.commands.sampling["wheel_half_track_m"] = (centers[0][1] - centers[1][1]) / 2

    config_version = 11
    physics_state_version = 3
    seed = 1
    training_resume = None
    velocity_estimator = None

    class env:
        capture_precision = False
        capture_transitions = False
        episode_length_s = 60.0
        num_actions = 16
        num_envs = 4096
        num_observations = 58
        num_privileged_obs = num_observations + len(CRITIC_REFERENCE_FIELDS) + len(CRITIC_RECOVERY_FIELDS)
        play_mode = False
        record_command_families = True
        send_timeouts = True

    class terrain(LeggedRobotCfg.terrain):
        horizontal_scale = 0.1
        patch_size_m = [12., 20.]
        mixed = {
            'options': ['flat_terrain', 'random_uniform_terrain', 'wave_terrain', 'pyramid_sloped_terrain', 'pyramid_stairs_terrain', 'stepping_stones_terrain', 'fractal_terrain'],
            'probs': [0.05, 0.2, 0.2, 0.2, 0.1, 0.2, 0.05],
        }
        mode = 'mild'
        name = 'go2w_training_terrain'

    class commands:
        # Required navigation envelope. Reserve limits belong only to sampling.
        curriculum = False
        num_commands = 3
        class ranges:
            ang_vel_yaw = [-1.0, 1.0]
            lin_vel_x = [-0.3, 1.0]
            lin_vel_y = [-0.3, 0.3]

        stand_threshold = 1e-06
        linear_deadzone = 0.01
        yaw_deadzone = 0.01
        stand_command_probability = 0.15
        moving_mixture_probabilities = [0.2, 0.07, 0.2, 0.1, 0.2, 0.08]
        # Order: straight, arc, pure yaw, precision, pure lateral, mixed.
        pure_lateral_magnitude_range = [0.02, 0.3]
        pure_yaw_magnitude_range = [0.05, 1.0]
        short_command_duration_range = [0.5, 1.0]
        sustained_command_duration_range = [1.5, 3.0]
        sustained_command_probability = 0.3
        long_stand_probability = 0.25
        long_stand_duration_range = [5.0, 8.0]
        discovery_segment_probability = 0.8
        discovery_segment_duration_range = [3.0, 6.0]
        sampling = {
            'tier_probabilities': [0.8, 0.1, 0.1],
            'reserve_ranges': {
                'lin_vel_x': [-1.0, 1.5],
                'lin_vel_y': [-0.6, 0.6],
                'ang_vel_yaw': [-1.5, 1.5],
            },
            'precision_ranges': [[-0.063, 0.108], [0.0, 0.0], [-0.16, 0.16]],
            'release_probability': 0.20,
            'mixed_wheel_budget_m_s': 1.30,  # Rolling limit is 18 rad/s * 0.09167 m.
        }
        holds = {
            'eligible_families': ['stand', 'straight', 'arc', 'yaw', 'lateral'],
            'long_hold_probability': 0.04,
            'extended_hold_probability': 0.015,
            'long_hold_s': [8.0, 15.0],
            'extended_hold_s': [20.0, 30.0],
        }

    class init_state:
        angular_velocity_noise = 0.
        default_joint_angles = joint_reference()  # FL/FR/RL/RR all use JOINT_REFERENCE above.
        # Bounded physical reset variation (rad and rad/s), separate from encoder noise.
        joint_position_noise = 0.025
        joint_velocity_noise = 0.05
        linear_velocity_noise = 0.
        orientation_noise = [0.015, 0.035, math.pi]
        stand_reset = {
            'probabilities': [0.5, 0.4, 0.1],  # Nominal, observed stance, unilateral stress.
            'templates_rad': {
                'hardware_001': stand_residuals(
                    (-.02676, -.00664, -.09497), (+.02652, +.00986, -.10867),
                    (-.11145, -.01144, -.10061), (+.11179, -.00771, -.09674)),
                'physx_002': stand_residuals(
                    (-.0550, -.02620, -.0670), (+.0592, -.02580, -.0675),
                    (-.1622, -.05220, -.1250), (+.1673, -.05215, -.1244)),
            },
            'hip_axle_scale': [.9, 1.05],
            'challenge_hip_rad': [.20, .30],
        }
        rot = [1.0, 0.0, 0.0, 0.0]

    class control:
        # Fixed reference offsets for P legs; velocity targets for V wheels.
        action_scale = {**{name: {"hip": .30, "thigh": .35, "calf": .40}[name.split("_")[1]]
                                     for name in LEG_JOINTS}, **dict.fromkeys(WHEEL_JOINTS, 18.0)}
        armature = {name: JOINT_ARMATURE[name.split("_")[1]] for name in LEG_JOINTS + WHEEL_JOINTS}
        armature_override = None
        control_type = {**dict.fromkeys(LEG_JOINTS, "P"), **dict.fromkeys(WHEEL_JOINTS, "V")}
        damping = {**dict.fromkeys(LEG_JOINTS, .8), **dict.fromkeys(WHEEL_JOINTS, 1.0)}
        decimation = 4
        dof_vel_limits = {name: 20.07 if "calf" in name else 30.1 for name in LEG_JOINTS + WHEEL_JOINTS}
        passive_damping = 0.0
        passive_frictionloss = 0.0
        passive_stiffness = 0.0
        stiffness = {**dict.fromkeys(LEG_JOINTS, 25.0), **dict.fromkeys(WHEEL_JOINTS, 0.0)}
        wheel_velocity_target_limit = 20.0

    class asset:
        contact_height = 0.09167
        default_armature = 0.01
        file_format = 'urdf'
        foot_link_names = ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']
        hip_abduction_indices = [0, 4, 8, 12]
        joint_names = list(joint_reference())
        links_to_keep = None
        merge_fixed_links = True
        name = 'go2w'
        robot_file = MEASURED_URDF
        robot_name = 'go2w'
        sha256 = MEASURED_SHA256
        source_commit = 'ed8dc93b3065a8e2a3a5919f032ed4690529117c'

    class domain_rand:
        action_delay_steps_range = [0, 2]
        added_mass_range = [-0.5, 1.5]
        armature_groups = [[f"{side}_{joint}_joint" for side in SIDES] for joint in JOINT_ARMATURE]
        armature_range = [[.85 * value, 1.15 * value] for value in JOINT_ARMATURE.values()]
        com_shift_range = [-0.015, 0.015]
        friction_links = ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']
        friction_range = [0.6, 1.4]
        kd_scale_range = [0.85, 1.15]
        kp_scale_range = [0.85, 1.15]
        push_duration_range_s = [0.1, 0.2]
        # Half of pushes act at the base COM, half above it (world vertical).
        push_height_range_m = [0.04, 0.14]
        push_force_mixture = {
            'probabilities': [0.60, 0.25, 0.15],
            'magnitude_ranges_n': [[20.0, 50.0], [50.0, 100.0], [100.0, 150.0]],
        }
        push_interval_range_s = [5.0, 10.0]
        push_robots = True
        randomize_action_delay = True
        randomize_armature = True
        randomize_base_mass = True
        randomize_com = True
        randomize_friction = True
        randomize_kd = True
        randomize_kp = True
        scale_base_inertia_with_mass = True

    class rewards:
        # Reward rates; the shared accumulator applies policy dt exactly once.
        # Termination is the sole discrete event penalty.
        common_tracking = {
            'precision_kernel': 'absolute_exponential',
            'broad_scales': [0.25, 0.15, 0.35],
            'precision_scales': [0.02, 0.03, 0.03],  # vx and vy in m/s, yaw rate in rad/s.
            'beta': [0.25, 0.25, 0.25],
        }
        contact_force_threshold = 8.0
        quiet_stand_rate_multiplier = 6.0
        scrub_speed_scale_m_s = .08
        discrete_reward_names = ['termination']
        only_positive_rewards = False
        phase_objective = {
            'height_tolerance_m': 0.015,
            'height_scale_m': 0.05,
            'clearance_scale_m': 0.035,
            'corridor_stance_m': 0.04,
            'corridor_swing_m': 0.09,
            'corridor_scale_m': 0.05,
        }
        reference_pose = {
            'scales_rad': {'hip': 0.08, 'thigh': 0.12, 'calf': 0.12},
            'lateral_full_m_s': 0.03,
            'yaw_full_rad_s': 0.25,
            'stepping_fraction': 0.05,
            'rolling_hip_fraction': 0.5,
        }
        recovery = {
            'hip_enter_rad': .075, 'hip_exit_rad': .045, 'hip_persistence_s': .20,
            'tilt_enter_rad': .18, 'tilt_exit_rad': .13,
            'rate_enter_rad_s': 1.2, 'rate_exit_rad_s': .7, 'settle_s': .20,
            'free_joint_fraction': .10, 'wheel_rate_fraction': .05,
            'relief_period_s': .8,
            'hip_load_threshold_nm': 10.,  # Descriptive load-duration threshold.
        }
        class scales:
            ang_vel_xy = -0.15
            contact_safety = -2.0
            dof_pos_limits = -2.0
            insufficient_support = -0.5
            lateral_wheel_scrub = -0.2
            leg_action_rate = -0.02
            normalized_effort = -0.03
            stand_hip_effort = -0.003  # Per Nm² of hip holding effort at zero command.
            orientation = -4.0
            phase_clearance = -2.0
            phase_support = -0.5
            reference_height = -1.0
            reference_pose = -0.5
            sensor_vertical_velocity = -1.0
            straight_cross_track = -0.13
            straight_heading = -0.15
            termination = -5.0
            torque_limits = -0.5
            tracking_x = 1.0
            tracking_y = 1.0
            tracking_yaw = 0.8
            wheel_action_rate = -0.005
            wheel_corridor = -0.5
            wheel_rate_zero = -0.1

        soft_dof_pos_limit = 0.9
        soft_dof_vel_limit = 1.0
        soft_torque_limit = 0.9


    phase_guidance = {
        'period_s': 0.8,
        'stance_fraction': 0.65,
        'apex_m': 0.06,
        'offsets': {'FL_foot': 0.0, 'FR_foot': 0.5, 'RL_foot': 0.5, 'RR_foot': 0.0},
        'randomize_reset': False,
        'posture_gate_rad': [.045, .075],  # Measured hip offset during standing or rolling, start/full.
    }
    phase_observation_mode = 'command_or_rolling_posture'
    # Training supervision only. Any changed command, including speed-only,
    # starts a segment; repeated identical values never move the reference.
    straight_motion = {
        'min_speed_m_s': 0.01,
        'yaw_zero_rad_s': 1e-6,  # Numerical zero, not a small-yaw command deadzone.
        'heading_projection_min': 1e-6,
        'cross_tolerance_m': 0.005,
        'cross_scale_m': 0.10,
        'heading_scale_rad': 0.10,
        'ramp_s': 0.5,
        'critic_time_scale_s': 30.0,
    }

    class termination:
        base_height_threshold = 0.33
        pitch_threshold = 0.5235987755982988
        roll_threshold = 0.5235987755982988

    class normalization:
        clip_actions = 1.0
        clip_observations = 100.0
        class obs_scales:
            ang_vel = 1.0
            dof_pos = 1.0
            dof_vel = 1.0
            lin_vel = 1.0

    class noise:
        add_noise = True
        quiet_trace = 'config/quiet_50hz.npz'
        # Body-velocity sensitivity prior (m/s). Combined RMS follows the released 002
        # stress screen; retain more error over an episode than redraw at each boundary.
        velocity_input_error = {'episode_bias': [.032, .023, .032], 'tick_noise': [.015, .008, .008]}
        noise_level = 1.0
        class noise_scales:
            # Moving-encoder residual envelope. Quiet gyro and attitude use the measured trace.
            dof_pos = 0.01
            dof_vel = 0.2
            wheel_vel = 0.5

    viewer = LeggedRobotCfg.viewer

    class sim(LeggedRobotCfg.sim):
        integrator = 'approximate_implicitfast'
        friction_cone = 'elliptic'
        impratio = 100.
        enable_self_collision = True
        batch_links_info = True
        batch_dofs_info = True


class GO2WCfgPPO(LeggedRobotCfgPPO):
    class actor(LeggedRobotCfgPPO.actor):
        distribution_cfg = {
            'class_name': 'GaussianDistribution',
            'init_std': 0.4,
            'std_type': 'log',
            'std_range': [0.1, 0.7],
            'learn_std': True,
        }

    class algorithm(LeggedRobotCfgPPO.algorithm):
        num_mini_batches = 8
        entropy_coef = 0.003
        gamma = 0.995
        learning_rate = 1e-4
        schedule = 'fixed'
        symmetry_cfg = {
            'data_augmentation_func': 'robot_gym.envs.go2w.go2w_symmetry:sagittal_augmentation',
            'use_data_augmentation': True,
            'use_mirror_loss': False,
            'mirror_loss_coeff': 0.0,
        }

    class runner(LeggedRobotCfgPPO.runner):
        num_steps_per_env = 64
        obs_groups = {'actor': ['policy'], 'critic': ['critic']}
        save_interval = 25
        max_iterations = 2000
        experiment_name = 'go2w'
        logger = 'tensorboard'
        wandb_project = 'go2w-locomotion'
        load_run = None
        checkpoint = None


def add_arguments(parser):
    parser.add_argument("--hardware_feedback", nargs="?", const=.5, type=float, metavar="DQ_WEIGHT",
                        help="Fine-tune a schema-11 pair on the measured drive and 5 ms delay grid, with optional leg velocity filtering (default 0.5)")
    parser.add_argument("--robust_feedback", type=float, metavar="GRADIENT_COEF",
                        help="Continue a schema-12 pair over wider drive conditions using a leg action gradient penalty")
    parser.add_argument("--feedback_test", nargs="+", type=float, metavar="VALUE",
                        help="Play/evaluate with COMPLIANCE DELAY_MS DQ_WEIGHT [STIFFNESS_FACTOR]")
    parser.add_argument("--quiet_stand_filter", action="store_true",
                        help="Play/evaluate/export a full Go2-W pair with bounded leg-target smoothing at rest")
    parser.add_argument("--init_stage_from", metavar="CHECKPOINT.pt",
                        help="Start truth PPO with the saved actor and normalizer, a fresh critic and Adam")
    parser.add_argument("--eval_mode", choices=("nominal", "recovery_screen", "rolling_transitions"), default="nominal")
    parser.add_argument("--screen_physics", choices=("saved", "current"), default="saved",
                        help="Wheel contact model for the recovery screen; saved uses the selected run")
    parser.add_argument("--screen_actuation", choices=("saved", "leg_pd", "leg_pd_armature"), default="saved",
                        help="Recovery/rolling screen only: test current leg gains, optionally with current armature")
    parser.add_argument("--screen_sensor_stress", action="store_true",
                        help="Recovery/rolling screen with a saved estimator: enable sensor noise, 20 ms delay and 40 ms hold")


def restore_saved_config(saved):
    """Restore complete supported settings, never fill missing physics with defaults.

    Preserve the saved precision kernel, handover sampler and recovery objective.
    """
    from robot_gym.utils.helpers import class_to_dict

    data = copy.deepcopy(saved)
    env = data["env_cfg"]
    env.setdefault("velocity_estimator", None)
    validate_schema(env)
    if data["train_cfg"]["runner"].get("obs_groups") != {"actor": ["policy"], "critic": ["critic"]}:
        raise ValueError("Go2-W requires separate actor and critic observation groups")
    if env['config_version'] == 2:
        # Resolve the implicit historical formula, without changing its coefficients.
        env['rewards']['common_tracking'].setdefault('precision_kernel', 'gaussian')
    active = {k for k, v in env["rewards"]["scales"].items() if v}
    expected = set(class_to_dict(GO2WCfg().rewards.scales))
    if env['config_version'] < 10:
        expected.remove('stand_hip_effort')
    if active != expected:
        raise ValueError("Unsupported saved Go2-W reward/phase contract; use its historical source checkout")

    # Older saved configurations predate exactly these optional settings.
    # Their absence keeps the original simulator and observation behavior.
    introduced = {4: {
        "env_cfg.init_state.stand_reset", "env_cfg.rewards.recovery", "env_cfg.noise.quiet_trace",
        "env_cfg.terrain.spawn_fractions", "env_cfg.terrain.relief_m", "env_cfg.terrain.ramp_degrees",
        "env_cfg.domain_rand.push_height_range_m", "env_cfg.commands.sampling.mixed_wheel_budget_m_s",
        "env_cfg.commands.sampling.release_probability", "env_cfg.commands.sampling.wheel_half_track_m",
    }, 5: {
        "env_cfg.rewards.recovery.posture_scrub_fraction", "env_cfg.rewards.recovery.relief_period_s",
        "env_cfg.terrain.patch_size_m",
    }, 6: {
        "env_cfg.physics_state_version", "env_cfg.noise.velocity_input_error",
        "env_cfg.rewards.recovery.moving_catch_cost", "env_cfg.terrain.wavelength_range_m",
        "env_cfg.terrain.relief_rms_m", "env_cfg.terrain.spawn_jitter_fraction",
    }, 7: {
        "env_cfg.rewards.scrub_speed_scale_m_s", "env_cfg.rewards.phase_objective.correction_clearance_m",
        "env_cfg.rewards.phase_objective.unload_share",
    }, 8: {
        "env_cfg.sim.impratio", "env_cfg.phase_guidance.posture_gate_rad",
    }, 9: {
        "env_cfg.rewards.reference_pose.rolling_hip_fraction",
    }, 10: {
        "env_cfg.rewards.scales.stand_hip_effort", "env_cfg.rewards.quiet_stand_rate_multiplier",
    }}
    excluded = {field: version for version, fields in introduced.items() if env["config_version"] < version
                for field in fields}

    def restore(template, values, path):
        result = SimpleNamespace()
        for key in class_to_dict(template):
            shape = getattr(template, key)
            field = f"{path}.{key}"
            if field in excluded:
                if key in values:
                    raise ValueError(f"{field} requires Go2-W schema {excluded[field]}")
                continue
            if key not in values:
                raise ValueError(f"Incomplete saved Go2-W config: missing {path}.{key}")
            value = values[key]
            if field == "env_cfg.terrain.terrain_kwargs":
                # Saved robot-specific terrain dictionaries may include extra Genesis generators.
                shape = class_to_dict(shape)
            if isinstance(shape, dict) and isinstance(value, dict):
                for subkey in value:
                    child = f"{field}.{subkey}"
                    if child in excluded:
                        raise ValueError(f"{child} requires Go2-W schema {excluded[child]}")
                missing = {f"{field}.{subkey}" for subkey in shape.keys() - value.keys()} - excluded.keys()
                if missing:
                    raise ValueError(f"Incomplete saved Go2-W config: missing fields {sorted(missing)}")
            if hasattr(shape, "__dict__"):
                value = restore(shape, value, path + "." + key)
            setattr(result, key, copy.deepcopy(value))
        if env["config_version"] < 6 and path == "env_cfg.noise.noise_scales":
            # These slots fed the historical additive noise vector used by pre-trace checkpoints.
            for key in ("lin_vel", "ang_vel", "gravity"):
                if key not in values:
                    raise ValueError(f"Incomplete saved Go2-W config: missing {path}.{key}")
                setattr(result, key, values[key])
        return result

    restored = restore(GO2WCfg(), env, "env_cfg")
    if env["config_version"] >= 12:
        restored.control.leg_drive = copy.deepcopy(env["control"]["leg_drive"])
    return restored, restore(GO2WCfgPPO(), data["train_cfg"], "train_cfg")


def critic_width(version):
    if version not in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13):
        raise ValueError("Go2-W training schema changed: use the checkpoint's historical source checkout; old rewards/critic inputs will not be replaced by current defaults")
    additional = len(CRITIC_RECOVERY_FIELDS) if version >= 6 else 0
    return 58 + len(CRITIC_REFERENCE_FIELDS) + additional


def validate_schema(saved):
    version = saved.get('config_version')
    dims = saved.get("env", {})
    width = critic_width(version)
    if version >= 12:
        drive = saved["control"]["leg_drive"]
        coefficients = drive["kcj"]
        if (set(coefficients) != {"hip", "thigh", "calf"} or any(
                len(row) != 3 or not all(math.isfinite(x) and x >= 0 for x in row) or row[1] == 0
                for row in coefficients.values())):
            raise ValueError("Invalid Go2-W drive stiffness, damping or inertia")
        if (saved["sim"]["dt"] != .005 or saved["control"]["decimation"] != 4
                or saved["domain_rand"]["action_delay_steps_range"] != [0, 0]
                or not (saved.get("velocity_estimator") or {}).get("enabled")
                or not 0 <= saved["velocity_estimator"]["leg_velocity_filter"] < 1
                or not 0 <= drive["rigid_fraction"] <= 1
                or not all(isinstance(step, int) and 0 <= step < 4
                           for step in [*drive["delay_steps_range"], drive["evaluation_delay_steps"]])
                or len(drive["delay_steps_range"]) != 2 or drive["delay_steps_range"][0] > drive["delay_steps_range"][1]
                or not 0 <= drive["evaluation_scale"] < math.inf or len(drive["scale_range"]) != 2
                or not 0 <= drive["scale_range"][0] <= drive["scale_range"][1] < math.inf
                or not 0 < drive["torque_mean_s"] < math.inf):
            raise ValueError("Invalid Go2-W hardware feedback or timing settings")
        if version == 13:
            low, high = drive["stiffness_range"]
            if (not 0 < low <= 1 <= high < math.inf or not 0 < drive["evaluation_stiffness"] < math.inf
                    or not isinstance(drive["ramp_updates"], int) or drive["ramp_updates"] <= 0
                    or not 0 <= saved["velocity_estimator"]["leg_gradient_coef"] < math.inf
                    or saved["velocity_estimator"]["stage"] != "finetune"):
                raise ValueError("Invalid robust Go2-W drive curriculum or gradient penalty")
    if (dims.get("num_observations"), dims.get("num_actions"), dims.get("num_privileged_obs")) != (58, 16, width):
        raise ValueError(f"Go2-W schema {version} requires 58 actor inputs, 16 actions and num_privileged_obs={width}")
    clock = 'command_or_rolling_posture' if version >= 9 else (
        'command_or_posture' if version == 8 else 'command_demand')
    if saved.get('phase_observation_mode') != clock:
        raise ValueError(f"Go2-W schema {version} requires the {clock} clock")
    physics = 3 if version >= 8 else 2
    if version >= 6 and (saved.get("physics_state_version") != physics or not saved["noise"].get("quiet_trace")):
        raise ValueError(f"Go2-W schema {version} requires physics_state_version={physics} and a quiet trace")
    if version in (5, 6) and 'posture_scrub_fraction' not in saved['rewards']['recovery']:
        raise ValueError("Missing saved Go2-W posture_scrub_fraction")
    if version in (6, 7) and 'moving_catch_cost' not in saved['rewards']['recovery']:
        raise ValueError("Missing historical moving-catch cost")
    if version >= 7:
        rewards = saved['rewards']
        c = rewards['recovery']
        phase = rewards['phase_objective']
        if not (0 < c['hip_exit_rad'] < c['hip_enter_rad'] and 0 < c['rate_exit_rad_s'] < c['rate_enter_rad_s']
                and 0 < rewards.get('scrub_speed_scale_m_s', 0) < float('inf')):
            raise ValueError("Invalid Go2-W recovery thresholds or scrub speed scale")
        if version == 7 and not (0 < phase.get('correction_clearance_m', 0) <= saved['phase_guidance']['apex_m']
                                 and 0 <= phase.get('unload_share', -1) < 1):
            raise ValueError("Invalid saved phase-free corrective clearance settings")
        if version >= 8:
            gate = saved['phase_guidance'].get('posture_gate_rad', [])
            if len(gate) != 2 or not 0 < gate[0] < gate[1] < math.pi:
                raise ValueError("Invalid Go2-W posture clock thresholds")
            if ('moving_catch_cost' in c or {'unload_share', 'correction_clearance_m'} & phase.keys()):
                raise ValueError("Phase-free correction settings belong to earlier Go2-W schemas")
            sim = saved['sim']
            if (sim['friction_cone'], sim.get('impratio'), sim['contact_resolution']) != ('elliptic', 100., 'convex'):
                raise ValueError("Go2-W physics version 3 requires elliptic friction, impratio=100 and convex contact")
        if version >= 9 and not 0 <= rewards['reference_pose'].get('rolling_hip_fraction', -1) <= 1:
            raise ValueError("Go2-W rolling hip reward fraction must be in [0, 1]")
        if version >= 10 and not 1 <= rewards.get('quiet_stand_rate_multiplier', 0) < float('inf'):
            raise ValueError("Go2-W quiet stand rate multiplier must be finite and at least one")
    kernel = saved.get('rewards', {}).get('common_tracking', {}).get('precision_kernel')
    if (version == 2 and kernel not in (None, 'gaussian')
            or version >= 3 and kernel != 'absolute_exponential'):
        raise ValueError("Go2-W saved schema and tracking precision kernel disagree")


def enable_hardware_feedback(cfg):
    if cfg.config_version != 11 or not cfg.velocity_estimator:
        raise ValueError("Hardware feedback requires a schema-11 actor/estimator pair")
    cfg.config_version = 12
    cfg.control.leg_drive = dict(
        # Stiffness [Nm/rad], damping [Nm·s/rad], effective inertia [kg·m²] in the fitted band.
        kcj={"hip": [119.6252, 1.2833, 0.], "thigh": [337.0186, 1.7395, 0.],
             "calf": [297.7573, 2.5954, .0193]}, torque_mean_s=.16,
        scale_range=[.65, 1.], rigid_fraction=.2, delay_steps_range=[0, 2],
        evaluation_scale=1., evaluation_delay_steps=1)
    cfg.domain_rand.action_delay_steps_range = [0, 0]
    cfg.control.passive_frictionloss = {**dict.fromkeys(LEG_JOINTS, 0.), **dict.fromkeys(WHEEL_JOINTS, .22)}
    cfg.velocity_estimator.update(leg_velocity_filter=.5, training_stress_fraction=0.)


def configure(env_cfg, train_cfg, args):
    """Select either the new truth stage or a full native training resume."""
    if getattr(args, "feedback_test", None) is not None:
        raise ValueError("--feedback_test is an evaluation setting")
    weight = getattr(args, "hardware_feedback", None)
    coefficient = getattr(args, "robust_feedback", None)
    if coefficient is not None:
        if not args.resume or weight is not None or not 0 <= coefficient < math.inf:
            raise ValueError("--robust_feedback requires a native resume and a finite nonnegative coefficient")
        if env_cfg is not None:
            if env_cfg.config_version != 12 or env_cfg.velocity_estimator["stage"] != "finetune":
                raise ValueError("Start robust feedback from a schema-12 fine-tuned pair; resume later runs without the stage flag")
            env_cfg.config_version = 13
            env_cfg.control.leg_drive.update(scale_range=[.5, 1.5], rigid_fraction=.15, delay_steps_range=[0, 3],
                                            stiffness_range=[.7, 2.], evaluation_stiffness=1., ramp_updates=150)
            env_cfg.velocity_estimator["leg_gradient_coef"] = coefficient
        if train_cfg is not None:
            train_cfg.runner.save_interval = 50
    if weight is not None and env_cfg is not None:
        if not args.resume:
            raise ValueError("--hardware_feedback requires --resume with a native actor/estimator pair")
        if not 0 <= weight < 1:
            raise ValueError("Leg velocity filter weight must be in [0,1)")
        enable_hardware_feedback(env_cfg)
        env_cfg.velocity_estimator["leg_velocity_filter"] = weight
    if env_cfg is not None and args.estimator_init and env_cfg.config_version >= 11 and not env_cfg.velocity_estimator:
        from robot_gym.utils.velocity_estimator import default_config
        env_cfg.velocity_estimator = default_config()
        env_cfg.velocity_estimator['training_stress_fraction'] = .5
    if args.init_stage_from:
        if (args.resume or args.estimator_init or any(getattr(args, k) is not None
                for k in ("load_run", "checkpoint", "estimator_stage", "velocity_source"))):
            raise ValueError("--init_stage_from starts a separate truth-input training run from one explicit checkpoint")
        parent = stage_parent(args.init_stage_from)
        args.resolved_checkpoint = parent["checkpoint"]
        args.resolved_config_path = parent["source_config"]
        if env_cfg is not None:
            env_cfg.training_resume = parent
        if train_cfg is not None:
            train_cfg.runner.checkpoint_load_cfg = dict(actor=True, critic=False, optimizer=False, iteration=False)
    elif args.resume:
        if args.load_run is None:
            raise ValueError("Go2-W --resume requires an explicit --load_run saved directory")
        if env_cfg is not None:
            env_cfg.training_resume = {"checkpoint": args.resolved_checkpoint, "state": "full native learning state"}
        if train_cfg is not None:
            train_cfg.runner.checkpoint_load_cfg = dict.fromkeys(("actor", "critic", "optimizer", "iteration"), True)


def stage_parent(filename):
    """Validate semantics before importing actor weights, including its normalizer."""
    from pathlib import Path
    import yaml
    from robot_gym.utils.diagnostics import sha256
    from robot_gym.utils.helpers import class_to_dict

    checkpoint = Path(filename).resolve(strict=True)
    config_path = checkpoint.with_name("config.yaml")
    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if saved.get("task", "go2w") != "go2w" or saved["env_cfg"]["asset"]["name"] != "go2w":
        raise ValueError("Stage parent must be a Go2-W checkpoint")
    parent, parent_train = restore_saved_config(saved)
    current, train = GO2WCfg(), GO2WCfgPPO()
    # Equal shapes alone cannot detect reordered actions or rescaled inputs.
    fields = ("asset.joint_names", "asset.robot_file", "asset.sha256", "init_state.default_joint_angles",
              "env.num_actions", "env.num_observations", "normalization", "control.action_scale",
              "control.control_type", "control.wheel_velocity_target_limit", "control.decimation", "sim.dt")
    for field in fields:
        source, target = parent, current
        for key in field.split("."):
            source, target = getattr(source, key), getattr(target, key)
        if class_to_dict(source) != class_to_dict(target):
            raise ValueError(f"Incompatible stage parent actor contract: {field}")
    # Keep the original gain guard except for the known 40/1 -> 25/0.8 plant change.
    def gains(control, name):
        return control.stiffness[name], control.damping[name]

    if any(gains(parent.control, n) != gains(current.control, n) for n in WHEEL_JOINTS):
        raise ValueError("Incompatible stage parent wheel gains")
    if any(gains(parent.control, n) != gains(current.control, n) for n in LEG_JOINTS):
        if parent.config_version >= 10 or any(gains(parent.control, n) != (40., 1.) for n in LEG_JOINTS):
            raise ValueError("Incompatible stage parent leg gains")
    if (any(parent.phase_guidance[k] != current.phase_guidance[k] for k in ("period_s", "stance_fraction", "offsets"))
            or class_to_dict(parent_train.actor) != class_to_dict(train.actor)):
        raise ValueError("Incompatible stage parent actor architecture or gait timing")
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                source_config=str(config_path), source_config_sha256=sha256(config_path),
                source_config_version=parent.config_version,
                source_kp=parent.control.stiffness, source_kd=parent.control.damping,
                phase_observation_mode=parent.phase_observation_mode,
                posture_gate_rad=parent.phase_guidance.get('posture_gate_rad'),
                state="parent actor, observation normalizer and action std; fresh critic, critic normalizer and Adam; local iteration zero")


def validate_training(args, env_cfg, train_cfg):
    """Fail before simulator construction for accidental checkpoint initialization."""
    from robot_gym.utils.helpers import class_to_dict
    validate_schema(class_to_dict(env_cfg))
    if args.resume:
        expected = dict.fromkeys(("actor", "critic", "optimizer", "iteration"), True)
        if (not getattr(args, "resolved_checkpoint", None) or not train_cfg.runner.resume
                or train_cfg.runner.checkpoint_load_cfg != expected):
            raise ValueError("Go2-W resume must restore models, normalizers, std, Adam and iteration")
    else:
        if getattr(args, "init_stage_from", None):
            if (env_cfg.velocity_estimator is not None or train_cfg.runner.resume or
                    train_cfg.runner.checkpoint_load_cfg != dict(actor=True, critic=False, optimizer=False, iteration=False)):
                raise ValueError("Go2-W stage initialization requires native truth PPO and an actor-only load")
        elif (train_cfg.runner.resume or getattr(args, "resolved_checkpoint", None)
                or any(getattr(args, k, None) is not None for k in ("load_run", "checkpoint"))
                or any(getattr(train_cfg.runner, k) is not None for k in
                       ("load_run", "checkpoint", "resume_path", "checkpoint_load_cfg"))):
            raise ValueError("Fresh Go2-W training must not load a checkpoint or learning state")
        if env_cfg.init_state.default_joint_angles != joint_reference():
            raise ValueError("Go2-W requires the canonical four-leg reference")
        height, _ = reference_geometry()
        if (not math.isclose(env_cfg.rewards.base_height_target, height, abs_tol=1e-9, rel_tol=0.)
                or not math.isclose(env_cfg.init_state.pos[2], height + SPAWN_CLEARANCE, abs_tol=1e-9, rel_tol=0.)):
            raise ValueError("Go2-W reference height and spawn must derive from the measured URDF")
    if (env_cfg.env.num_privileged_obs != critic_width(env_cfg.config_version)
            or train_cfg.runner.obs_groups != {'actor': ['policy'], 'critic': ['critic']}):
        raise ValueError(f"Go2-W requires an isolated 58-input actor and {critic_width(env_cfg.config_version)}-input critic")
    c = env_cfg.straight_motion
    if (not all(math.isfinite(v) for v in c.values())
            or any(c[k] <= 0 for k in ('min_speed_m_s', 'heading_projection_min', 'cross_scale_m',
                                      'heading_scale_rad', 'ramp_s', 'critic_time_scale_s'))
            or not 0 <= c['yaw_zero_rad_s'] < env_cfg.commands.yaw_deadzone
            or not 0 <= c['cross_tolerance_m'] < c['cross_scale_m']):
        raise ValueError("Invalid straight-motion physical scales or numerical-zero thresholds")
    families = {'stand', 'straight', 'arc', 'yaw', 'precision', 'lateral', 'mixed'}
    if not set(env_cfg.commands.holds['eligible_families']) <= families:
        raise ValueError("Unknown long-hold command family")
