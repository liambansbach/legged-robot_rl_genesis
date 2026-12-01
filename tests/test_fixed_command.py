"""Exercise real command/reset/observation paths with only physics calls stubbed."""

from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import unittest

import torch

from robot_gym.envs import *  # noqa: F401,F403
from robot_gym.scripts.play import configure_fixed_command, should_export_policy
from robot_gym.utils import get_args, task_registry
from robot_gym.utils.helpers import class_to_dict


COMMANDS = [
    (0, 0, 0),
    (0.5, 0, 0),
    (0, 0.25, 0),
    (0, 0, 0.4),
    (0, 0, 1.0),
    (0.5, 0, 0.8),
]


class FixedCommandTests(unittest.TestCase):
    def test_posture_clock_uses_received_encoders_and_pads_only_reset_history(self):
        from robot_gym.utils.velocity_estimator import SensorHistory, default_config
        e = self.make_env("go2w")
        e.num_actions = e.actions.shape[1]
        e.set_fixed_command((.4, 0., 0.))
        e.sensor_history = SensorHistory(e.num_envs, e.velocity_estimator_spec(),
                                         dict(default_config(), sensor_delay_steps=1), e.device)
        hip = e.joint_names.index('RL_hip_joint')
        e.dof_pos[0, hip] = .09
        e.compute_observations()
        history = e.sensor_history.history
        torch.testing.assert_close(history[0, :, -1], torch.ones(5))
        torch.testing.assert_close(history[1:, :, -1], torch.zeros(2, 5))
        with torch.inference_mode():
            e._post_physics_step_callback()
        e.common_step_counter += 1
        e.dof_pos[0, hip] = 0.
        e.compute_observations()
        self.assertAlmostEqual(e.obs_buf[0, e.hip_obs_columns[2]].item(), e.obs_scales.dof_pos * .09)
        self.assertEqual(e.privileged_obs_buf[0, e.hip_obs_columns[2]].item(), 0.)
        self.assertAlmostEqual(e.obs_buf[0, -2:].norm().item(), 1.)
        before, state = history.clone(), e.next_gait_state.clone()
        e.compute_observations()
        torch.testing.assert_close(history, before)
        torch.testing.assert_close(e.next_gait_state, state)
        e.reset_idx(torch.tensor([1]))
        e.commands[1] = 0.
        e.dof_pos[1, hip] = .08
        e.compute_observations()
        torch.testing.assert_close(history[[0, 2]], before[[0, 2]])
        torch.testing.assert_close(history[1, :, -2:], e.obs_buf[1, -2:].expand(5, -1))
        self.assertEqual(e.obs_buf[1, -1].item(), 1.)

    def test_export_is_opt_in(self):
        with patch.object(sys, "argv", ["play", "--task", "go2w"]):
            args = get_args()
        self.assertFalse(should_export_policy(args))
        with patch.object(sys, "argv", ["play", "--task", "go2w", "--export"]):
            self.assertTrue(should_export_policy(get_args()))

    def make_env(self, task):
        cls = task_registry.get_task_class(task)
        e = cls.__new__(cls)
        e.cfg, _ = task_registry.get_cfgs(task)
        e.cfg.commands.curriculum = False
        e.cfg.domain_rand.randomize_friction = False
        e.cfg.env.play_mode = True
        e.cfg.env.capture_transitions = False
        e.cfg.env.send_timeouts = False
        e.cfg.viewer.print_debug_velocities = False
        e.device, e.num_envs, e.dt = torch.device("cpu"), 3, 0.02
        e.all_env_ids = torch.arange(e.num_envs)
        e.privileged_obs_buf = None
        e.num_obs = e.cfg.env.num_observations
        e.joint_names = list(e.cfg.init_state.default_joint_angles)
        e.joint_dof_idx = list(range(len(e.joint_names)))
        e._build_control_tensors()
        e.commands, e.commands_scale = torch.zeros(3, 3), torch.tensor([2.0, 3.0, 4.0])
        e.command_ranges = class_to_dict(e.cfg.commands.ranges)
        e.command_steps_left = torch.zeros(3, dtype=torch.long)
        e.command_resampling_enabled = True
        e.obs_scales = e.cfg.normalization.obs_scales
        e.base_lin_vel = e.base_ang_vel = e.projected_gravity = torch.zeros(3, 3)
        e.base_pos, e.base_quat = (
            torch.zeros(3, 3),
            torch.tensor([[1.0, 0, 0, 0]]).expand(3, -1),
        )
        e.robot = Mock()
        e.robot.get_pos.return_value = e.base_pos
        e.robot.get_quat.return_value = e.base_quat
        e.default_dof_pos = torch.zeros(1, len(e.joint_names))
        e.dof_pos = torch.zeros(3, len(e.joint_names))
        for name in (
            "dof_vel",
            "actions",
            "last_actions",
            "last_dof_vel",
            "applied_actions",
        ):
            setattr(e, name, torch.zeros_like(e.dof_pos))
        e.feet_air_time = torch.zeros(3, 4)
        e.prev_foot_contacts = torch.zeros(3, 4, dtype=torch.bool)
        e.foot_contacts = torch.zeros_like(e.prev_foot_contacts)
        e.foot_normal_force = torch.zeros_like(e.feet_air_time)
        e.base_contact = torch.zeros(3, dtype=torch.bool)
        e.nonfoot_contact_count = torch.zeros(3, dtype=torch.long)
        e.action_history = torch.zeros(3, 2, len(e.joint_names))
        e.push_force = torch.zeros(3, 1, 3)
        e.push_torque = torch.zeros_like(e.push_force)
        for name in (
            "episode_length_buf",
            "reset_buf",
            "push_steps_left",
            "next_push_steps",
        ):
            setattr(e, name, torch.zeros(3, dtype=torch.long))
        e.episode_sums, e.extras = {}, {}
        e.sim, e.velocity_arrow_visualizer = Mock(), Mock()
        for name in (
            "_reset_dofs",
            "_reset_root_states",
            "_update_robot_state",
            "_sample_action_delay",
            "check_termination",
        ):
            setattr(e, name, Mock())
        e.common_step_counter, e.headless, e.add_noise = 0, False, False
        if task == "go2w":
            from robot_gym.envs.go2w.straight_motion import StraightMotionReference, CRITIC_RECOVERY_FIELDS
            e._recovery_critic_features = Mock(return_value=torch.zeros(3, len(CRITIC_RECOVERY_FIELDS)))
            e.straight_reference = StraightMotionReference(e.num_envs, e.device, e.cfg.straight_motion)
            e.phase = torch.zeros(3)
            e.gait_state = torch.zeros(3, 3)
            e.next_gait_state = torch.zeros_like(e.gait_state)
            e.swing_priority = torch.zeros(3, 4)
            e.swing_envelope = torch.zeros_like(e.swing_priority)
            e.hip_obs_columns = [12 + i for i, j in enumerate(e.leg_action_indices)
                                 if e.joint_names[j].endswith('_hip_joint')]
            e.phase_offsets = torch.tensor([0., .5, .5, 0.])
            e.wheel_clearance = torch.zeros(3, 4)
            e.wheel_normal_force = torch.zeros(3, 4)
            e.wheel_center_lateral_speed = torch.zeros(3, 4)
            e.loaded_wheels = torch.zeros(3, 4, dtype=torch.bool)
            e.command_hold_kind = torch.zeros(3, dtype=torch.long)
            e.command_sampling_tier = torch.zeros(3, dtype=torch.long)
            e.update_task_state = Mock()
        return e

    def test_fixed_commands_survive_resampling_reset_and_reach_policy_and_viewer(self):
        for task in ("dodo", "go2", "go2w"):
            e = self.make_env(task)
            ranges = class_to_dict(e.cfg.commands.ranges)
            for command in COMMANDS:
                with self.subTest(task=task, command=command):
                    configure_fixed_command(
                        e,
                        SimpleNamespace(
                            command_vx=command[0],
                            command_vy=command[1],
                            command_yaw=command[2],
                        ),
                    )
                    expected = torch.tensor(command, dtype=torch.float).expand(3, -1)
                    torch.testing.assert_close(e.commands, expected)
                    torch.testing.assert_close(
                        e.obs_buf[:, 9:12], expected * e.commands_scale
                    )
                    self.assertFalse(e.command_resampling_enabled)
                    # Exercise actual sampler guards: the family sampler must never run.
                    with patch(
                        "torch.multinomial",
                        side_effect=AssertionError("family sampling in fixed mode"),
                    ):
                        e._resample_commands(torch.arange(3))
                        e.reset_idx(torch.tensor([0, 2]))
                        e.post_physics_step()  # includes selective reset, observation rebuild and arrows
                    torch.testing.assert_close(e.commands, expected)
                    torch.testing.assert_close(
                        e.obs_buf[:, 9:12], expected * e.commands_scale
                    )
                    torch.testing.assert_close(
                        e.velocity_arrow_visualizer.update.call_args.kwargs["commands"],
                        expected,
                    )
            self.assertEqual(class_to_dict(e.cfg.commands.ranges), ranges)

    def test_cli_omitted_axes_zero_command_and_disabled_mode(self):
        e = self.make_env("go2w")
        before = e.commands.clone()
        with patch.object(sys, "argv", ["play"]):
            configure_fixed_command(e, get_args())
        self.assertTrue(e.command_resampling_enabled)
        self.assertIsNone(getattr(e, "_fixed_command", None))
        torch.testing.assert_close(e.commands, before)
        for flags, expected in [
            (["--command_yaw", "0.4"], (0, 0, 0.4)),
            (["--command_vx", "0"], (0, 0, 0)),
        ]:
            with patch.object(sys, "argv", ["play", *flags]):
                configure_fixed_command(e, get_args())
            torch.testing.assert_close(
                e.commands, torch.tensor(expected, dtype=torch.float).expand(3, -1)
            )
        e.set_fixed_command(None)
        self.assertTrue(e.command_resampling_enabled)
        with patch.object(e, "_reset_command_timer") as timer:
            e._resample_commands(torch.arange(3))
        timer.assert_called_once()
        for command in [(1, 2), (0, 0, float("nan")), (float("inf"), 0, 0)]:
            with self.assertRaises(ValueError):
                e.set_fixed_command(command)
