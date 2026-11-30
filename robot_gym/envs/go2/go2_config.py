import numpy as np

from robot_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class GO2Cfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        # base_lin_vel(3) + base_ang_vel(3) + projected_gravity(3)
        # + commands(3) + dof_pos(12) + dof_vel(12) + actions(12) = 48
        num_envs = 4096
        num_observations = 48
        num_actions = 12
        num_privileged_obs = None
        episode_length_s = 20.0
        send_timeouts = True

    class terrain(LeggedRobotCfg.terrain):
        mode = "plane"

        curriculum = False

        spawn_flat_radius_sub = 0
        border_flat = False

        name = "go2_training_terrain"

        class mixed:
            options = [
                "flat_terrain",
                "random_uniform_terrain",
                "wave_terrain",
                "pyramid_sloped_terrain",
                "pyramid_stairs_terrain",
                "stepping_stones_terrain",
                "fractal_terrain",
            ]
            probs = [0.05, 0.2, 0.2, 0.2, 0.1, 0.2, 0.05]

    class commands(LeggedRobotCfg.commands):
        curriculum = False
        max_curriculum = 1.5
        num_commands = 3
        resampling_time = 10.0

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.0, 1.0]
            lin_vel_y = [-0.4, 0.4]
            ang_vel_yaw = [-1.0, 1.0]

    class init_state(LeggedRobotCfg.init_state):
        pos = (0.0, 0.0, 0.35) # x,y,z [m]
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,   # [rad]
            'RL_hip_joint': 0.1,   # [rad]
            'FR_hip_joint': -0.1 ,  # [rad]
            'RR_hip_joint': -0.1,   # [rad]

            'FL_thigh_joint': 0.8,     # [rad]
            'RL_thigh_joint': 1.0,   # [rad]
            'FR_thigh_joint': 0.8,     # [rad]
            'RR_thigh_joint': 1.0,   # [rad]

            'FL_calf_joint': -1.5,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]
            'FR_calf_joint': -1.5,  # [rad]
            'RR_calf_joint': -1.5,    # [rad]
        }

    class control(LeggedRobotCfg.control):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = 20.0  # Nm/rad
        damping = 0.12 * np.sqrt(stiffness)  # Nm s/rad
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.2
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4

    class asset(LeggedRobotCfg.asset):
        robot_file = "go2.urdf"
        name = "go2"
        robot_name = "go2"
        file_format = "urdf"
        foot_link_names = ["FL_foot", "RL_foot", "FR_foot", "RR_foot"]
        contact_height = 0.025
        hip_abduction_indices = [0, 3, 6, 9]

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_friction = True
        friction_range = [0.7, 1.3]

        randomize_base_mass = True
        added_mass_range = [-0.2, 0.4]

        randomize_com = True
        com_shift_range = [-0.02, 0.02]

        push_robots = True
        push_interval_range_s = [5.0, 9.0]
        push_force_range = [15.0, 35.0]

        randomize_kp = True
        kp_scale_range = [0.75, 1.25]

        randomize_kd = True
        kd_scale_range = [0.75, 1.25]

        randomize_action_delay = True
        action_delay_steps_range = [0, 1]

    class rewards(LeggedRobotCfg.rewards):
        only_positive_rewards = True

        # base reward hyperparameters
        soft_dof_pos_limit = 0.9
        base_height_target = 0.32
        tracking_sigma = 0.25
        soft_dof_vel_limit = 1.0
        soft_torque_limit = 0.9
        contact_force_threshold = 8.0 # [N]

        # Swing-foot clearance
        clearance_target = 0.03 # m, target foot clearance during swing phase
        clearance_sigma = 0.015


        class scales(LeggedRobotCfg.rewards.scales):
            # --- tracking ---
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.6

            # --- general stability penalties from base ---
            lin_vel_z = -0.1
            ang_vel_xy = -0.05
            orientation = -0.5
            base_height = -5.0

            # --- smoothness / effort ---
            torques = -0.0002
            dof_vel = -2.0e-4
            dof_acc = -2.5e-7
            action_rate = -0.01

            # --- limits / termination ---
            termination = -10.0
            dof_pos_limits = -2.0
            dof_vel_limits = -0.0
            torque_limits = -0.5

            # --- gait / base rewards ---
            feet_air_time = 0.0
            stand_still = 0.5
            feet_slide = -0.15

            # --- swing-foot clearance and survival ---
            foot_swing_clearance = 0.2
            survive = 0.05

    class termination(LeggedRobotCfg.termination):
        base_height_threshold = 0.22
        roll_threshold = 35.0 * np.pi / 180.0
        pitch_threshold = 35.0 * np.pi / 180.0

    class noise(LeggedRobotCfg.noise):
        add_noise = True
        noise_level = 1.0

        class noise_scales(LeggedRobotCfg.noise.noise_scales):
            dof_pos = 0.015
            dof_vel = 1.0
            lin_vel = 0.1
            ang_vel = 0.15
            gravity = 0.05


class GO2CfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        num_mini_batches = 8

    class runner(LeggedRobotCfgPPO.runner):
        num_steps_per_env = 48
        max_iterations = 2000
        experiment_name = "go2"
        wandb_project = "go2-walking"
