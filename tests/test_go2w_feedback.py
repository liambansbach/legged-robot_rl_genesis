import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from robot_gym.envs.go2w.go2w_config import (
    GO2WCfg, GO2WCfgPPO, action_limits, check_target_intervals, restore_saved_config,
)
from robot_gym.envs.go2w.leg_drive import LegDrive, StandTargetRates
from robot_gym.envs.go2w.go2w_env import Go2WEnv
from robot_gym.utils.helpers import class_to_dict
from robot_gym.utils.deployment_history import PolicyHistory
from robot_gym.utils.velocity_estimator import SensorHistory


class FeedbackTests(unittest.TestCase):
    def test_scale_and_physical_limits_are_independent_and_named(self):
        cfg = GO2WCfg()
        names = list(reversed(cfg.asset.joint_names))
        scales = {"hip": .2, "thigh": .25, "calf": .25, "foot": 6.}
        physical = {"hip": .5, "thigh": .75, "calf": .5, "foot": 20.}
        self.assertEqual(cfg.normalization.clip_actions, 100.)
        intervals = check_target_intervals(cfg)
        for name, limit in zip(names, action_limits(cfg, names), strict=True):
            family = name.split("_")[1]
            scale = cfg.control.action_scale[name]
            self.assertEqual(scale, scales[family])
            self.assertAlmostEqual(limit * scale, physical[family])
            if family != "foot":
                offset = cfg.init_state.default_joint_angles[name]
                np.testing.assert_allclose(intervals[name], [offset - physical[family], offset + physical[family]])
        # Changing exploration should preserve the full reachable joint and wheel range.
        cfg.control.action_scale = {name: .5 * scale for name, scale in cfg.control.action_scale.items()}
        self.assertEqual(check_target_intervals(cfg), intervals)
        np.testing.assert_allclose(action_limits(cfg, names),
                                   [2 * physical[n.split("_")[1]] / scales[n.split("_")[1]] for n in names])
        cfg.control.leg_target_limit_rad["calf"] = 1.
        with self.assertRaisesRegex(ValueError, "calf"):
            check_target_intervals(cfg)

    def test_feedback_probe_changes_only_the_replay(self):
        saved = dict(env_cfg=class_to_dict(GO2WCfg()), train_cfg=class_to_dict(GO2WCfgPPO()))
        cfg, _ = restore_saved_config(saved)
        Go2WEnv.configure_evaluation(cfg, SimpleNamespace(feedback_test=[1.25, 20., .1, .8]))
        drive = cfg.control.leg_drive
        self.assertEqual((drive["evaluation_scale"], drive["evaluation_delay_steps"],
                          drive["evaluation_stiffness"]), (1.25, 4, .8))
        self.assertEqual(cfg.velocity_estimator["leg_velocity_filter"], .1)
        self.assertEqual(saved["env_cfg"]["velocity_estimator"]["leg_velocity_filter"], 0.)
        self.assertEqual(saved["env_cfg"]["control"]["leg_drive"]["evaluation_delay_steps"], 1)
        for delay in (-5., 7., 25.):
            with self.subTest(delay=delay), self.assertRaises(ValueError):
                Go2WEnv.configure_evaluation(cfg, SimpleNamespace(feedback_test=[1., delay, 0.]))

    def test_drive_charges_static_load_and_counts_only_positive_work_per_substep(self):
        cfg = GO2WCfg()
        env = SimpleNamespace(cfg=cfg, device="cpu", dt=.02, robot=Mock(),
                              p_control_dof_idx=[0, 1, 2], v_control_dof_idx=[3],
                              leg_action_indices=[0, 1, 2], wheel_action_indices=[3],
                              joint_names=["FL_calf_joint", "FL_hip_joint", "FL_thigh_joint", "FL_foot_joint"],
                              actions=torch.zeros(1, 4), action_scale=torch.ones(4),
                              action_delay_steps=torch.zeros(1, dtype=torch.long),
                              default_dof_pos=torch.zeros(1, 4), commands=torch.zeros(1, 3),
                              dof_vel_limits=torch.full((4,), 30.), torque_limits=torch.full((4,), 24.))
        drive = LegDrive(env, cfg.control.leg_drive)
        drive.set_targets(env, env.actions)
        env.robot.get_dofs_position.return_value = torch.zeros(1, 3)
        # A stationary loaded calf, alternating hip torque, and a braking thigh.
        env.robot.get_dofs_velocity.return_value = torch.tensor([[0., 1., -1.]])
        drive.torque = Mock(side_effect=[torch.tensor([[6., hip, 2.]]) for hip in (2., -2., 4., -4.)])
        for substep in range(cfg.control.decimation):
            drive.apply(env, substep)
        torch.testing.assert_close(drive.load_weights, torch.tensor([.25, 1., 1.]))
        torch.testing.assert_close(drive.squares / 4, torch.tensor([[36., 10., 4.]]))
        torch.testing.assert_close(drive.positive_power / 4, torch.tensor([1.5]))
        drive.set_targets(env, env.actions)
        self.assertFalse(drive.squares.any() or drive.positive_power.any())

    def test_legacy_stand_pose_preserves_moving_and_action_references(self):
        baseline = torch.tensor([[0., .7, -1.4] * 4])
        target = torch.tensor([[0., .7, -1.35] * 4])
        cfg = GO2WCfg()
        cfg.config_version = 14
        cfg.rewards.reference_pose.update(lateral_full_m_s=.03, yaw_full_rad_s=.25, stepping_fraction=.05)
        env = SimpleNamespace(cfg=cfg, leg_action_indices=list(range(12)),
                              commands=torch.tensor([[0., 0., 0.], [.01, 0., 0.], [0., 0., -.2]]),
                              default_dof_pos=baseline.clone(), stand_reference_legs=target,
                              reference_pose_scales=torch.full_like(target, .12),
                              dof_pos=torch.cat((target, baseline, baseline)))
        torch.testing.assert_close(Go2WEnv._reward_reference_pose(env), torch.zeros(3))
        env.dof_pos = torch.cat((baseline, target, target))
        self.assertTrue((Go2WEnv._reward_reference_pose(env) > 0).all())
        torch.testing.assert_close(env.default_dof_pos, baseline)

    def test_retry_is_only_enabled_by_explicit_rolling_replay(self):
        cfg = GO2WCfg()
        self.assertNotIn("posture_retry_s", cfg.phase_guidance)
        for seconds in (0., -.02, .021, float("inf")):
            with self.assertRaises(ValueError):
                Go2WEnv.configure_evaluation(cfg, SimpleNamespace(posture_retry_s=seconds))
        with self.assertRaises(ValueError):
            Go2WEnv.configure_evaluation(cfg, SimpleNamespace(posture_retry_s=1.5, export=True))
        Go2WEnv.configure_evaluation(cfg, SimpleNamespace(posture_retry_s=1.5))
        self.assertEqual(cfg.phase_guidance["posture_retry_s"], 1.5)

    def test_stand_target_rates_censor_reset_and_command_changes(self):
        monitor = StandTargetRates(torch.zeros(2, 1))
        stand = torch.tensor([True, True])
        monitor.add(stand, torch.zeros(2, 1))
        monitor.add(stand, torch.tensor([[2.], [1.]]))
        monitor.reset([1])
        monitor.add(stand, torch.tensor([[-2.], [99.]]))
        monitor.add(~stand, torch.ones(2, 1))
        result = monitor.collect()
        self.assertEqual(result["hard_stand_ticks"], 3)
        self.assertEqual(result["hard_stand_pairs"], 1)
        self.assertAlmostEqual(result["hard_stand_target_rms_rad_s"], 3**.5)
        self.assertAlmostEqual(result["hard_stand_target_alternation"], -1.)
        self.assertNotIn("hard_stand_target_alternation", monitor.collect())

    def test_drive_curriculum_at_start_midpoint_and_after_resume(self):
        cfg = GO2WCfg()
        settings = cfg.control.leg_drive
        n = 2048
        cfg.env.play_mode = cfg.sim.batch_dofs_info = False
        env = SimpleNamespace(leg_action_indices=[0], wheel_action_indices=[1], actions=torch.zeros(n, 2),
                              action_delay_steps=torch.zeros(n, dtype=torch.long), cfg=cfg, device="cpu",
                              dof_vel_limits=torch.ones(2), torque_limits=torch.ones(2),
                              joint_names=["FL_hip_joint", "FL_foot_joint"], dof_pos=torch.zeros(n, 2),
                              base_p_gains=torch.ones(2), base_d_gains=torch.ones(2))
        drive = LegDrive(env, settings)
        drive.reset_response = Mock()
        with torch.random.fork_rng(devices=[]):
            for count, progress in ((0, 0.), (100, .5), (200, 1.), (328, 1.)):
                torch.manual_seed(73)
                drive.completed_updates = count
                drive.reset(env, torch.arange(n))
                _, scale, _, _, stiffness = drive.reset_response.call_args.args
                active = scale[scale > 0]
                self.assertAlmostEqual(active.min().item(), .65 - .15 * progress, delta=.01)
                self.assertAlmostEqual(active.max().item(), 1. + .25 * progress, delta=.01)
                self.assertAlmostEqual((scale == 0).float().mean().item(), .15, delta=.025)
                self.assertAlmostEqual(stiffness.min().item(), 1. - .2 * progress, delta=.01)
                self.assertAlmostEqual(stiffness.max().item(), 1. + .4 * progress, delta=.01)
                self.assertAlmostEqual((drive.delay == 4).float().mean().item(), progress / 5, delta=.025)

    def test_encoder_feedback_reaches_history_without_a_quiet_trace(self):
        env = Go2WEnv.__new__(Go2WEnv)
        env.leg_action_indices = [i for i in range(16) if i % 4 != 3]
        env.leg_drive = SimpleNamespace(state=torch.ones(1, 12, 2))
        env.obs_scales = SimpleNamespace(dof_pos=2., dof_vel=.5)
        env.sensor_history = Mock()
        env.sensor_history.observe.side_effect = lambda sample, scale, tick: sample
        env.add_noise, env.common_step_counter = False, 0
        env.base_lin_vel = torch.zeros(1, 3)
        clean = torch.zeros(1, 58)
        measured = env.measured_observations(clean)
        self.assertTrue(torch.all(clean == 0.))
        torch.testing.assert_close(measured[:, 12:24], torch.full((1, 12), 2.))
        torch.testing.assert_close(measured[:, 24:40], torch.tensor([[.5, .5, .5, 0.] * 4]))

    def test_controller_filter_matches_history_on_refresh_hold_and_partial_reset(self):
        names = ["FL_hip_joint", "FL_foot_joint"]
        spec = dict(feature_indices=[0, 1, 2], live_feature_indices=[2], feature_joint_order=names,
                    fields=[dict(name="joint_velocity", start=0, stop=2)])
        cfg = dict(history_length=5, sensor_hold_steps=2, sensor_delay_steps=1, leg_velocity_filter=.5)
        sim = SensorHistory(2, spec, cfg, "cpu")
        raw = SensorHistory(2, spec, dict(cfg, leg_velocity_filter=0.), "cpu")
        portable = PolicyHistory(2, 5, 3, [2], leg_dq_columns=[0], leg_velocity_filter=.5)
        for tick in range(10):
            obs = torch.full((2, 3), float(tick))
            observed = raw.observe(obs, None, tick)
            portable.append(observed.numpy())
            sim.observe(obs, None, tick)
            np.testing.assert_array_equal(sim.history.numpy(), portable.values)
            if tick == 6:
                sim.reset([0])
                raw.reset([0])
                portable.reset([0])
            changed = obs + 10.
            portable.refresh(raw.observe(changed, None, tick).numpy())
            sim.observe(changed, None, tick)
            np.testing.assert_array_equal(sim.history.numpy(), portable.values)

    def test_step_response_and_selective_drive_reset(self):
        env = SimpleNamespace(leg_action_indices=[0], wheel_action_indices=[1], actions=torch.zeros(2, 2),
                              action_delay_steps=torch.zeros(2, dtype=torch.long),
                              cfg=SimpleNamespace(sim=SimpleNamespace(dt=.005), control=SimpleNamespace(wheel_velocity_target_limit=20.)),
                              dof_vel_limits=torch.tensor([30., 30.]), torque_limits=torch.tensor([24., 24.]),
                              joint_names=["FL_hip_joint", "FL_foot_joint"], device="cpu")
        drive = LegDrive(env, dict(kcj={"hip": [119.6252, 1.2833, 0.]}, torque_mean_s=.16))
        zeros = torch.zeros(2, 1)
        ids = torch.arange(2)
        drive.reset_response(ids, torch.tensor([0., 1.]), zeros + 25., zeros + .8)
        drive.torque(zeros, zeros, zeros)
        torque = drive.torque(zeros + .1, zeros, zeros)
        self.assertAlmostEqual(torque[0].item(), 2.5)
        self.assertTrue(0 < torque[1].item() < 2.5)
        self.assertTrue(torch.all(drive.state[0] == 0))
        kept = drive.state[1].clone()
        drive.reset_response(ids[:1], torch.ones(1), zeros[:1]+25., zeros[:1]+.8)
        torch.testing.assert_close(drive.state[1], kept)

        # Multiplying k in the effective system must preserve damping, inertia and PD gain.
        original = drive.nominal.clone()
        drive.reset_response(ids, torch.full((2,), .85), zeros + 25., zeros + .8, torch.full_like(zeros, .7))
        scaled = drive.transition.clone()
        drive.nominal[:, 0] *= .7
        drive.reset_response(ids, torch.full((2,), .85), zeros + 25., zeros + .8)
        torch.testing.assert_close(drive.transition, scaled)
        drive.nominal.copy_(original)

        # Two environments latch the new wheel and leg targets at different physics steps.
        env.robot = Mock()
        env.p_control_dof_idx, env.v_control_dof_idx = [0], [1]
        env.robot.get_dofs_position.return_value = env.robot.get_dofs_velocity.return_value = zeros
        env.action_scale = torch.tensor([[.2, 6.]])
        env.default_dof_pos = torch.zeros(1, 2)
        drive.reset_response(ids, torch.zeros(2), zeros + 25., zeros + .8)
        drive.delay[:] = torch.tensor([1, 4])
        drive.set_targets(env, torch.full_like(env.actions, 2.))
        for substep in range(4):
            active = (drive.delay <= substep).float()[:, None]
            drive.apply(env, substep)
            torch.testing.assert_close(env.robot.control_dofs_force.call_args.args[0], 10. * active)
            torch.testing.assert_close(env.robot.control_dofs_velocity.call_args.args[0], 12. * active)
        # A full 20 ms delay holds the preceding target across all four physics steps.
        drive.set_targets(env, torch.zeros_like(env.actions))
        drive.apply(env, 1)
        torch.testing.assert_close(env.robot.control_dofs_force.call_args.args[0], torch.tensor([[0.], [10.]]))
        torch.testing.assert_close(env.robot.control_dofs_velocity.call_args.args[0], torch.tensor([[0.], [12.]]))
