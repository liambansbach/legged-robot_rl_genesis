"""Focused CPU checks for the explicit phase-guided interface and objective."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tensordict import TensorDict

from robot_gym.envs.base.legged_robot import LeggedRobot
from robot_gym.envs.go2w.go2w_config import joint_reference
from robot_gym.envs.go2w.go2w_env import Go2WEnv
from robot_gym.envs.go2w.go2w_symmetry import mirror_observations
from robot_gym.envs.go2w.phase import targets, clearance_error, support_error, corridor_error
from robot_gym.utils import task_registry
from robot_gym.utils.helpers import class_to_dict


def registered_config():
    return task_registry.get_cfgs('go2w')


class PhaseTests(unittest.TestCase):
    def test_stalled_clock_retries_once_and_matches_portable_state(self):
        import numpy as np
        from robot_gym.envs.go2w.phase import posture_clock_state
        from robot_gym.utils.deployment_history import posture_phase_features
        mode = 'command_or_rolling_posture'
        cfg = dict(registered_config()[0].phase_guidance, observation_mode=mode, posture_retry_s=1.5)
        state = torch.tensor([[0., 80., 0., 0.]]).repeat(4, 1)
        portable = state.numpy().copy()
        hits = []
        for tick in range(340):
            cmd, hip = torch.zeros(4, 3), torch.full((4, 4), .075)
            phase = torch.full((4,), (tick % 40) / 40.)
            if tick == 70:
                cmd[1, 0] = .01
            if tick == 20:
                hip[2] = .074
            if tick == 90:
                cmd[0, 0] = .1  # Rolling cannot release the latch.
                cmd[3, 2] = .2  # A regular gait can.
            if 280 <= tick < 300:
                hip[0] = .045
            actual = posture_clock_state(phase, cmd, hip, state, cfg, .02, mode)
            torch.testing.assert_close(actual, posture_clock_state(phase, cmd, hip, state, cfg, .02, mode))
            _, portable = posture_phase_features(phase.numpy(), cmd.numpy(), hip.numpy(), portable, cfg, .02)
            np.testing.assert_allclose(actual.numpy(), portable, atol=1e-6)
            hits.extend((tick, i) for i in torch.where((state[:, 3] < 75) & (actual[:, 3] == 75))[0].tolist())
            if tick == 74:
                self.assertEqual(actual[0].tolist(), [1., 1., 0., 75.])
            if tick == 299:
                self.assertEqual(actual[0, 1:].tolist(), [0., 20., 0.])
            state = actual
        self.assertEqual(hits, [(74, 0), (74, 3), (95, 2), (145, 1), (245, 3)])


    def test_longer_correction_window_preserves_rearm_and_has_a_finite_cutoff(self):
        from robot_gym.envs.go2w.phase import posture_clock_state
        guidance = registered_config()[0].phase_guidance
        phase = torch.zeros(1)
        cmd = torch.zeros(1, 3)
        hip = torch.full((1, 4), .12)
        def step(previous, error, ticks=None):
            return posture_clock_state(phase, cmd, error, previous, guidance, .02,
                                       correction_limit_ticks=ticks)
        expired = torch.tensor([[0., 80., 0.]])
        self.assertEqual(step(expired, hip)[0, 0].item(), 0.)
        self.assertEqual(step(expired, hip, 160)[0, 0].item(), 1.)
        stopped = torch.tensor([[0., 160., 0.]])
        self.assertEqual(step(stopped, hip, 160)[0, 0].item(), 0.)
        for _ in range(20):
            stopped = step(stopped, torch.zeros_like(hip), 160)
        self.assertEqual(stopped[0, 1].item(), 0.)
        self.assertEqual(step(stopped, hip, 160)[0, 0].item(), 1.)

    def test_measured_clock_completion_rearm_timeout_and_portable_parity(self):
        import numpy as np
        from robot_gym.envs.go2w.phase import posture_clock_state, clock_observation
        from robot_gym.utils.deployment_history import posture_phase_features
        guidance = dict(registered_config()[0].phase_guidance, posture_gate_rad=[.045, .075])
        cmd = torch.zeros(3, 3)
        cmd[1, 0] = .4
        state = torch.zeros(3, 3)
        for tick in range(140):
            phase = torch.full((3,), (tick % 40) / 40.)
            error = torch.zeros(3, 4)
            # First swing finishes after its hip clears. The last row stays
            # offset for >2 cycles, then clears and can request another step.
            error[0, 0] = .06 if tick < 10 else 0.
            error[1, 2] = .15
            error[2, 1] = 0. if 97 <= tick < 120 else .12
            actual = posture_clock_state(phase, cmd, error, state, guidance, .02)
            clock = clock_observation(phase, cmd, 'command_or_posture', actual[:, 0])
            portable, next_state = posture_phase_features(phase.numpy(), cmd.numpy(), error.numpy(),
                                                          state.numpy(), guidance, .02)
            np.testing.assert_allclose(portable, clock.numpy(), atol=2e-6)
            np.testing.assert_allclose(next_state, actual.numpy(), atol=2e-6)
            mirror = posture_clock_state((phase + .5) % 1., cmd, -error.flip((1,)), state, guidance, .02)
            torch.testing.assert_close(actual, mirror)
            self.assertEqual(float(actual[1, 0]), 0.)  # A genuine forward command.
            if tick in (0, 10, 19):
                self.assertAlmostEqual(float(actual[0, 0]), .5, places=5)
            if tick >= 20:
                self.assertEqual(float(actual[0, 0]), 0.)
            if tick in (0, 79, 120):
                self.assertEqual(float(actual[2, 0]), 1.)
            if 80 <= tick < 120:
                self.assertEqual(float(actual[2, 0]), 0.)
            state = actual

    def test_rolling_correction_transitions_budget_and_portable_parity(self):
        import numpy as np
        from robot_gym.envs.go2w.phase import posture_clock_state, clock_observation, demand
        from robot_gym.utils.deployment_history import posture_phase_features
        cfg, _ = registered_config()
        mode = cfg.phase_observation_mode
        guidance = dict(cfg.phase_guidance, observation_mode=mode)
        cmd = torch.tensor([[.4, 0., 0.], [-.3, -.01, .10], [.4, .05, 0.],
                            [-.2, 0., -.16], [.5, 0., .10]])
        cmd[4, 2] = torch.nextafter(cmd[4, 2], torch.tensor(1.))
        state = torch.zeros(5, 3)
        previous = state.numpy().copy()
        for tick in range(125):
            phase = torch.full((5,), (tick % 40) / 40.)
            error = torch.full((5, 4), .12)
            if tick >= 10:
                # Release straight and lateral motion during a swing with aligned hips.
                cmd[0] = 0.
                cmd[2] = cmd.new_tensor([-.2, .005, 0.])
                error[[0, 2]] = 0.
            if tick == 50:
                cmd[1, 0] = .2  # Reversal inside the deadband keeps the budget.
            if 82 <= tick < 101 or 102 <= tick < 122:
                error[1] = 0.
            actual = posture_clock_state(phase, cmd, error, state, guidance, .02, mode)
            driver_command = cmd.numpy().astype(np.float64)
            driver_command[1, 2] = .1000000001  # Within half a float32 ULP of the endpoint.
            portable, previous = posture_phase_features(phase.numpy(), driver_command, error.numpy(),
                                                        previous, guidance, .02)
            clock = clock_observation(phase, cmd, mode, actual[:, 0])
            np.testing.assert_allclose(portable, clock.numpy(), atol=2e-6)
            np.testing.assert_allclose(previous, actual.numpy(), atol=2e-6)
            torch.testing.assert_close(actual[3:, 0], demand(cmd[3:]), rtol=0, atol=0)
            self.assertTrue((actual[3:, 1] == 0).all())
            self.assertTrue((actual[[0, 2], 0] == float(tick < 20)).all())
            self.assertEqual(float(actual[1, 0]), float(tick < 80 or tick >= 122))
            state = actual

    def test_exact_kernel_zero_symmetry_monotonic_bounded_and_large_errors(self):
        from robot_gym.envs.go2w.phase import broad_precision_tracking, huber
        e = torch.tensor([0., 1e-9, .003, .005, .01, .03, .06, .1, .5, 1., 2.], dtype=torch.float64)
        for scale in (.25, .15, .35):
            r = broad_precision_tracking(e, scale, .03, .25)
            expected = 1 - huber(e/scale) + .25*torch.expm1(-e/.03)
            torch.testing.assert_close(r, expected, rtol=0, atol=0)
            self.assertEqual(float(r[0]), 1.)
            self.assertTrue((r[:-1] > r[1:]).all())
            torch.testing.assert_close(r, broad_precision_tracking(-e, scale, .03, .25))
            precision = 1 - huber(e/scale) - r
            self.assertTrue(((precision >= 0) & (precision <= .25+1e-14)).all())
            self.assertAlmostEqual(float(r[-2]-r[-1]), 1/scale, places=12)
            old = broad_precision_tracking(e, scale, .03, .25, 'gaussian')
            torch.testing.assert_close(old, 1-huber(e/scale)+.25*torch.expm1(-.5*(e/.03).square()))
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            broad_precision_tracking(e, .25, .03, .25, 'typo')

    def test_phase_mirror_and_double_support(self):
        p = torch.arange(80) / 80
        command = torch.tensor([[0., .3, .8]]).expand(80, -1)
        offsets = torch.tensor([0., .5, .5, 0.])
        swing, height = targets(p, command, offsets, .65, .04)
        reflected = command * torch.tensor([1., -1., -1.])
        other, other_h = targets((p + .5) % 1, reflected, offsets, .65, .04)
        torch.testing.assert_close(other, swing[:, [1, 0, 3, 2]], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(other_h, height[:, [1, 0, 3, 2]], atol=1e-6, rtol=1e-5)
        self.assertTrue(((swing > 1e-6).sum(1) <= 2).all())
        self.assertTrue(((swing == 0).sum(1) == 4).any())
        _, stop = targets(p, torch.zeros_like(command), offsets, .65, .04)
        self.assertEqual(stop.count_nonzero(), 0)
        names = list(joint_reference())
        env = SimpleNamespace(num_obs=58, num_actions=16, joint_names=names,
                              leg_action_indices=[i for i, n in enumerate(names) if not n.endswith("foot_joint")])
        obs = TensorDict({"policy": torch.randn(80, 58)}, batch_size=[80])
        mirrored = mirror_observations(env, obs)
        torch.testing.assert_close(mirrored["policy"][:, 56:], -obs["policy"][:, 56:])
        torch.testing.assert_close(mirror_observations(env, mirrored)["policy"], obs["policy"])

    def test_loaded_swing_gets_continuous_feedback_and_corridor(self):
        desired = torch.tensor([[.04, 0., 0., .04]])
        swing = desired / .04
        ground = clearance_error(torch.zeros_like(desired), desired, .04)
        lifting = clearance_error(desired * .5, desired, .04)
        self.assertGreater(float(ground), float(lifting))
        self.assertGreater(float(lifting), 0)
        full_load = torch.full_like(desired, 50.)
        less_load = full_load * (1 - .5 * swing)
        self.assertGreater(float(support_error(full_load, swing, 50)), float(support_error(less_load, swing, 50)))
        reference = torch.full_like(desired, .0086)
        opposed = reference + torch.tensor([[.12, .12, -.12, -.12]])
        rolling = corridor_error(opposed, reference, torch.zeros_like(swing), .04, .09, .05)
        moving = corridor_error(opposed, reference, torch.ones_like(swing), .04, .09, .05)
        self.assertGreater(float(rolling), float(moving))
        self.assertGreater(float(moving), 0)
        # The corridor has only an x input; y spread and z lift cannot enter it.
        self.assertEqual(float(corridor_error(reference, reference, swing, .04, .09, .05)), 0)
        # At a static strong lateral demand, tracking minus peak lift/load costs
        # remains positive (.8/s), while a fall costs -5 discretely.
        self.assertGreater(2.8 - 1.5 - float(ground) - .5 * float(support_error(full_load, swing, 50)), 0)

    def test_phase_boundary_reset_and_observation(self):
        cfg, _ = registered_config()
        env = Go2WEnv.__new__(Go2WEnv)
        env.cfg = cfg
        env.num_envs, env.device, env.dt = 2, "cpu", .02
        env.phase = torch.tensor([.2, .7])
        env.gait_state = torch.zeros(2, 3)
        env.next_gait_state = torch.zeros_like(env.gait_state)
        env.swing_priority = torch.ones(2, 4)
        env.swing_envelope = torch.full((2, 4), .5)
        env.hip_obs_columns = [12, 15, 18, 21]
        env.phase_offsets = torch.tensor([0., .5, .5, 0.])
        env.commands = torch.tensor([[0., .3, 0.], [0., -.3, 0.]])
        env.base_lin_vel = env.base_ang_vel = env.projected_gravity = torch.zeros(2, 3)
        env.default_dof_pos = env.dof_pos = env.dof_vel = env.actions = torch.zeros(2, 16)
        env.leg_action_indices = [i for i in range(16) if i % 4 != 3]
        env.obs_scales = SimpleNamespace(lin_vel=2., ang_vel=.25, dof_pos=1., dof_vel=.05)
        env.commands_scale = torch.ones(3)
        from robot_gym.envs.go2w.straight_motion import StraightMotionReference
        env.straight_reference = StraightMotionReference(2, "cpu", cfg.straight_motion)
        env.command_steps_left = torch.tensor([5, 10])
        env.command_resampling_enabled = True
        env.robot = SimpleNamespace(get_pos=lambda: torch.zeros(2, 3),
                                    get_quat=lambda: torch.tensor([[1., 0., 0., 0.]]).expand(2, -1))
        env.add_noise = False
        env._recovery_critic_features = lambda: torch.zeros(2, 9)
        env.compute_observations()
        before = env.obs_buf.clone()
        env.compute_observations()
        torch.testing.assert_close(before, env.obs_buf)
        from robot_gym.envs.go2w.phase import targets
        env.desired_swing, env.desired_clearance = targets(env.phase, env.commands, env.phase_offsets,
            cfg.phase_guidance['stance_fraction'], cfg.phase_guidance['apex_m'])
        with patch.object(LeggedRobot, "_post_physics_step_callback"):
            env._post_physics_step_callback()
        torch.testing.assert_close(env.phase, torch.tensor([.225, .725]))
        env.wheel_clearance = env.wheel_normal_force = torch.zeros(2, 4)
        env.loaded_wheels = torch.zeros(2, 4, dtype=torch.bool)
        env.wheel_center_lateral_speed = torch.zeros(2, 4)
        cfg.phase_guidance["randomize_reset"] = False
        with patch.object(LeggedRobot, "reset_idx"):
            env.reset_idx(torch.tensor([0]))
        torch.testing.assert_close(env.swing_priority, torch.tensor([[0.]*4, [1.]*4]))
        torch.testing.assert_close(env.swing_envelope, torch.tensor([[0.]*4, [.5]*4]))
        torch.testing.assert_close(env.phase, torch.tensor([0., .725]))
        env.commands.zero_()
        from robot_gym.envs.go2w.phase import targets
        env.desired_swing, env.desired_clearance = targets(env.phase, env.commands, env.phase_offsets,
            cfg.phase_guidance['stance_fraction'], cfg.phase_guidance['apex_m'])
        self.assertEqual(env.desired_clearance.count_nonzero(), 0)
        old = env.phase.clone()
        env.compute_observations()
        base = env.obs_buf.clone()
        env.base_lin_vel = torch.ones(2, 3)
        env.compute_observations()
        torch.testing.assert_close(env.obs_buf[:, :3] - base[:, :3], torch.full((2, 3), 2.))
        torch.testing.assert_close(env.obs_buf[:, 3:], base[:, 3:])
        torch.testing.assert_close(env.phase, old)

    def test_signed_reward_scaling(self):
        cfg, _ = registered_config()
        env = Go2WEnv.__new__(Go2WEnv)
        env.cfg, env.dt, env.num_envs, env.device = cfg, .02, 1, "cpu"
        env.reward_scales = class_to_dict(cfg.rewards.scales)
        env._prepare_reward_function()
        self.assertEqual(env.reward_scales["phase_clearance"], -.04)
        self.assertEqual(env.reward_scales["termination"], -5)
        self.assertNotIn("step_event", env.reward_names)
        env.reward_names = ["phase_clearance"]
        env.reward_functions = [lambda: torch.tensor([100.])]
        env.rew_buf = torch.zeros(1)
        env.reset_buf, env.time_out_buf = torch.tensor([True]), torch.tensor([False])
        env.compute_reward()
        self.assertAlmostEqual(float(env.rew_buf[0]), -9.)
        env.time_out_buf[:] = True
        env.compute_reward()
        self.assertAlmostEqual(float(env.rew_buf[0]), -4.)

    def test_imported_origin_center_transport_in_base_axes(self):
        from robot_gym.utils.diagnostics import rotate_wxyz
        env = Go2WEnv.__new__(Go2WEnv)
        cfg, _ = registered_config()
        env.cfg = cfg
        env.sensor_offsets = torch.zeros(2, 3)
        env.sensor_vz_squared = torch.zeros(1)
        env.foot_link_indices_local, env.thigh_link_indices_local = [0, 1, 2, 3], [4, 5, 6, 7]
        env.wheel_clearance = torch.zeros(1, 4)
        env.wheel_center_lateral_speed = torch.zeros(1, 4)
        env.wheel_thigh_dx = torch.zeros(1, 4)
        env.foot_lin_vel = torch.zeros(1, 4, 3)
        env.base_lin_vel = env.base_ang_vel = torch.zeros(1, 3)
        env.base_pos = torch.tensor([[2., -1., .8]])
        offset = torch.tensor([[.02, .03, -.01]]).expand(4, -1)
        axis = torch.tensor([[0., 1., 0.]]).expand(4, -1)
        env.wheel_geometry = (offset, axis, torch.full((4,), .09167), torch.full((4,), .025))
        center_body = torch.tensor([[[.3, .2, -.3], [.3, -.2, -.3], [-.1, .2, -.3], [-.1, -.2, -.3]]])
        thigh_body = center_body - torch.tensor([.1, .04, -.2])
        for capture, quat in ((False, [1., 0., 0., 0.]), (True, [.5, .5, .5, .5])):
            cfg.env.capture_precision = capture
            env.base_quat = torch.tensor([quat])
            wheel_quat = env.base_quat[:, None].expand(-1, 4, -1)
            env.foot_pos = env.base_pos[:, None] + rotate_wxyz(wheel_quat, center_body - offset)
            thigh = env.base_pos[:, None] + rotate_wxyz(wheel_quat, thigh_body)
            env.robot = SimpleNamespace(get_links_quat=lambda *a: wheel_quat,
                                        get_links_ang=lambda *a: torch.zeros(1, 4, 3),
                                        get_links_pos=lambda *a, **kw: thigh)
            with patch.object(LeggedRobot, "_update_robot_state"):
                env._update_robot_state()
            self.assertEqual(hasattr(env, "wheel_reposition_velocity_body"), capture)
            self.assertEqual(hasattr(env, "wheel_center_body"), capture)
            if capture:
                torch.testing.assert_close(env.wheel_center_body, center_body)
                torch.testing.assert_close(env.wheel_reposition_velocity_body, torch.zeros_like(env.foot_pos))
            torch.testing.assert_close(env.wheel_thigh_dx, torch.full((1, 4), .1), atol=3e-7, rtol=1e-5)



if __name__ == "__main__":
    unittest.main()
