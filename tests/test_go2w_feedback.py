import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from robot_gym.envs.go2w.leg_drive import LegDrive, StandTargetRates
from robot_gym.envs.go2w.go2w_config import GO2WCfg, GO2WCfgPPO, configure, enable_hardware_feedback, restore_saved_config
from robot_gym.envs.go2w.go2w_env import Go2WEnv
from robot_gym.utils.helpers import class_to_dict
from robot_gym.utils.deployment_history import PolicyHistory
from robot_gym.utils.velocity_estimator import SensorHistory, default_config


class FeedbackTests(unittest.TestCase):
    def test_robust_stage_round_trip_and_fixed_stiffness(self):
        cfg, train = GO2WCfg(), GO2WCfgPPO()
        cfg.velocity_estimator = dict(default_config(), stage="finetune")
        enable_hardware_feedback(cfg)
        args = SimpleNamespace(robust_feedback=.001, resume=True, estimator_init=False, init_stage_from=None,
                               load_run="run", resolved_checkpoint="run/model.pt")
        configure(cfg, train, args)
        data = dict(env_cfg=class_to_dict(cfg), train_cfg=class_to_dict(train))
        restored, restored_train = restore_saved_config(data)
        self.assertEqual(data["env_cfg"], class_to_dict(restored))
        self.assertEqual(restored_train.runner.save_interval, 50)
        Go2WEnv.configure_evaluation(restored, SimpleNamespace(feedback_test=[1.5, 15, .5, .7]))
        self.assertEqual(restored.control.leg_drive["evaluation_stiffness"], .7)
        self.assertEqual(restored.control.leg_drive["evaluation_delay_steps"], 3)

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
        cfg.velocity_estimator = default_config()
        enable_hardware_feedback(cfg)
        settings = dict(cfg.control.leg_drive, ramp_updates=150, scale_range=[.5, 1.5],
                        stiffness_range=[.7, 2.], delay_steps_range=[0, 3], rigid_fraction=.15)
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
            for count, progress in ((0, 0.), (75, .5), (150, 1.), (328, 1.)):
                torch.manual_seed(73)
                drive.completed_updates = count
                drive.reset(env, torch.arange(n))
                _, scale, _, _, stiffness = drive.reset_response.call_args.args
                active = scale[scale > 0]
                self.assertAlmostEqual(active.min().item(), .65 - .15 * progress, delta=.01)
                self.assertAlmostEqual(active.max().item(), 1. + .5 * progress, delta=.01)
                self.assertAlmostEqual((scale == 0).float().mean().item(), .15, delta=.025)
                self.assertAlmostEqual(stiffness.min().item(), 1. - .3 * progress, delta=.01)
                self.assertAlmostEqual(stiffness.max().item(), 1. + progress, delta=.01)
                self.assertAlmostEqual((drive.delay == 3).float().mean().item(), progress / 4, delta=.025)

    def test_feedback_stage_round_trips_without_changing_parent(self):
        cfg = GO2WCfg()
        cfg.velocity_estimator = default_config()
        train = class_to_dict(GO2WCfgPPO())
        before = class_to_dict(cfg)
        enable_hardware_feedback(cfg)
        after = class_to_dict(cfg)
        for saved in (before, after):
            restored, _ = restore_saved_config(dict(env_cfg=saved, train_cfg=train))
            self.assertEqual(class_to_dict(restored), saved)
        self.assertEqual(after["domain_rand"]["armature_range"], before["domain_rand"]["armature_range"])
        self.assertTrue(all(after["control"]["passive_frictionloss"][name] ==
                            (.22 if name.endswith("_foot_joint") else 0.) for name in cfg.asset.joint_names))
        replay, _ = restore_saved_config(dict(env_cfg=before, train_cfg=train))
        args = SimpleNamespace(feedback_test=[1., 10., 0.], quiet_stand_filter=True)
        Go2WEnv.configure_evaluation(replay, args)
        self.assertEqual(replay.control.leg_drive["evaluation_delay_steps"], 2)
        self.assertEqual(replay.velocity_estimator["leg_velocity_filter"], 0.)
        self.assertNotIn("leg_drive", before["control"])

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
        env.action_scale = torch.tensor([[.3, 18.]])
        env.default_dof_pos = torch.zeros(1, 2)
        drive.reset_response(ids, torch.zeros(2), zeros + 25., zeros + .8)
        drive.delay[:] = torch.tensor([1, 2])
        drive.set_targets(env, torch.ones_like(env.actions))
        for substep in range(4):
            active = (drive.delay <= substep).float()[:, None]
            drive.apply(env, substep)
            torch.testing.assert_close(env.robot.control_dofs_force.call_args.args[0], 7.5 * active)
            torch.testing.assert_close(env.robot.control_dofs_velocity.call_args.args[0], 18. * active)
