"""Focused configuration, action, sampling and push checks without a simulator."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from robot_gym.envs.base.legged_robot import LeggedRobot
from robot_gym.envs.go2w.go2w_config import (
    validate_training, joint_reference, action_limits,
    reference_geometry, SPAWN_CLEARANCE, restore_saved_config,
)
from robot_gym.envs.go2w.go2w_env import Go2WEnv, horizontal_push_force
from robot_gym.envs.go2w.straight_motion import StraightMotionReference
from robot_gym.utils import get_args, task_registry
from robot_gym.utils.helpers import class_to_dict, update_cfg_from_args

AXES = ('lin_vel_x', 'lin_vel_y', 'ang_vel_yaw')


def resolved():
    with patch.object(sys, 'argv', ['train', '--task', 'go2w']):
        args = get_args()
    cfg, train = task_registry.get_cfgs('go2w')
    with patch('torch.load', side_effect=AssertionError('No checkpoint loading')):
        cfg, train = update_cfg_from_args(cfg, train, args)
        validate_training(args, cfg, train)
    return cfg, train, args


def sampler_fixture(n):
    cfg, _, _ = resolved()
    env = Go2WEnv.__new__(Go2WEnv)
    env.cfg, env.device, env.dt, env.num_envs = cfg, 'cpu', .02, n
    env.fixed_command = None
    env.commands = torch.zeros(n, 3)
    env.command_steps_left = torch.zeros(n, dtype=torch.long)
    env.command_hold_kind = torch.zeros_like(env.command_steps_left)
    env.command_sampling_tier = torch.zeros_like(env.command_steps_left)
    env.diagnostic_command_families = torch.zeros_like(env.command_steps_left)
    env.command_ranges = class_to_dict(cfg.commands.ranges)
    env.hip_obs_columns = [12, 15, 18, 21]
    env.gait_state = torch.zeros(n, 3)
    env.next_gait_state = torch.zeros_like(env.gait_state)
    env.all_env_ids = torch.arange(n)
    env.base_pos = torch.zeros(n, 3)
    env.base_quat = torch.tensor([[1., 0, 0, 0]]).repeat(n, 1)
    env.command_resampling_enabled = True
    env.straight_reference = StraightMotionReference(n, 'cpu', cfg.straight_motion)
    env.command_mixture = torch.tensor([cfg.commands.stand_command_probability,
                                      *cfg.commands.moving_mixture_probabilities])
    return env


class CurrentConfig(unittest.TestCase):
    def test_current_reward_list_and_removed_training_selectors(self):
        cfg, _, args = resolved()
        active = class_to_dict(cfg.rewards.scales)
        expected = {'tracking_x', 'tracking_y', 'tracking_yaw', 'hip_alignment', 'reference_height',
            'orientation', 'phase_clearance', 'phase_support', 'insufficient_support',
            'sensor_vertical_velocity', 'ang_vel_xy', 'wheel_rate_zero', 'contact_safety',
            'motor_load', 'action_excess', 'leg_action_rate', 'wheel_action_rate', 'lateral_wheel_scrub', 'positive_power',
            'dof_pos_limits', 'torque_limits', 'termination', 'straight_cross_track', 'straight_heading'}
        self.assertEqual(set(active), expected)
        self.assertTrue(all(active.values()))
        self.assertFalse(any(key.startswith('go2w_') for key in vars(args)))
        self.assertNotIn('_control_dofs', Go2WEnv.__dict__)  # Shared P/V target contract.
        self.assertNotIn('step', Go2WEnv.__dict__)  # No task-specific action override.

    def test_config_copies_do_not_share_mutable_parameters(self):
        first, training, _ = resolved()
        second, other, _ = resolved()
        first.init_state.default_joint_angles['FL_calf_joint'] = 0.
        first.commands.sampling['tier_probabilities'][0] = 0.
        training.actor.distribution_cfg['init_std'] = 1.
        self.assertEqual(second.init_state.default_joint_angles, joint_reference())
        self.assertEqual(second.commands.sampling['tier_probabilities'], [.8, .1, .1])
        self.assertEqual(other.actor.distribution_cfg['init_std'], .6)

    def test_saved_config_is_authoritative_and_missing_fields_fail(self):
        import copy
        cfg, train, _ = resolved()
        saved = dict(env_cfg=class_to_dict(cfg), train_cfg=class_to_dict(train))
        saved['env_cfg']['rewards']['scales']['orientation'] = -3.125
        restored, training = restore_saved_config(saved)
        self.assertEqual(class_to_dict(restored), saved['env_cfg'])
        self.assertEqual(class_to_dict(training), saved['train_cfg'])
        original = copy.deepcopy(saved)
        del original['env_cfg']['rewards']['scales']['action_excess']
        self.assertEqual(class_to_dict(restore_saved_config(original)[0]), original['env_cfg'])
        invalid = copy.deepcopy(saved)
        invalid['env_cfg']['rewards']['scales']['action_excess'] = 1.
        with self.assertRaisesRegex(ValueError, 'Action excess'):
            restore_saved_config(invalid)
        old = copy.deepcopy(saved)
        old['env_cfg']['config_version'] = 1
        with self.assertRaisesRegex(ValueError, 'historical source checkout'):
            restore_saved_config(old)
        incomplete = copy.deepcopy(saved)
        del incomplete['env_cfg']['control']['armature']
        with self.assertRaisesRegex(ValueError, 'missing env_cfg.control.armature'):
            restore_saved_config(incomplete)
        unsupported = copy.deepcopy(saved)
        del unsupported['env_cfg']['config_version']
        with self.assertRaisesRegex(ValueError, 'historical source checkout'):
            restore_saved_config(unsupported)
        with self.assertRaisesRegex(ValueError, 'reward/phase contract'):
            unsupported = copy.deepcopy(saved)
            unsupported['env_cfg']['rewards']['scales']['obsolete_objective'] = 1.
            restore_saved_config(unsupported)

    def test_canonical_reference_height(self):
        expected = {f'{leg}_{joint}_joint': value for leg in ('FL', 'FR', 'RL', 'RR')
                    for joint, value in zip(('hip', 'thigh', 'calf', 'foot'), (0., .7, -1.4, 0.))}
        self.assertEqual(joint_reference(), expected)
        height, dx = reference_geometry()
        self.assertAlmostEqual(height, .4277416561558192, places=12)
        cfg, train, args = resolved()
        self.assertEqual(cfg.init_state.default_joint_angles, expected)
        self.assertAlmostEqual(cfg.init_state.pos[2], height + SPAWN_CLEARANCE, places=12)
        self.assertEqual(cfg.rewards.base_height_target, height)
        self.assertEqual(cfg.rewards.phase_objective['wheel_thigh_dx_reference_m'], dx)
        cfg.init_state.default_joint_angles['RR_calf_joint'] = -1.31
        with self.assertRaisesRegex(ValueError, 'canonical'):
            validate_training(args, cfg, train)

    def test_armature_draws_respect_named_families_and_legacy_interval(self):
        cfg, _, _ = resolved()
        env = Go2WEnv.__new__(Go2WEnv)
        env.cfg, env.device, env.num_envs = cfg, 'cpu', 24
        env.joint_names = list(reversed(cfg.asset.joint_names))
        env.num_dof = len(env.joint_names)
        env.joint_dof_idx = list(range(6, 6 + env.num_dof))
        env.robot = Mock()
        env.robot.get_dofs_armature.side_effect = lambda _: env.robot.set_dofs_armature.call_args.args[0]
        for randomize in (False, True):
            cfg.domain_rand.randomize_armature = randomize
            env._set_motor_dynamics()
            for group, nominal, bounds in zip(cfg.domain_rand.armature_groups, (.017, .019, .036, .01),
                                               cfg.domain_rand.armature_range):
                samples = env.armature_samples[:, [env.joint_names.index(n) for n in group]]
                torch.testing.assert_close(samples, samples[:, :1].expand_as(samples))
                if randomize:
                    self.assertTrue(((samples >= bounds[0]) & (samples <= bounds[1])).all())
                    self.assertGreater(float(samples.std()), 0.)
                else:
                    torch.testing.assert_close(samples, torch.full_like(samples, nominal))
        cfg.domain_rand.armature_range = [.005, .020]
        env._set_motor_dynamics()
        self.assertTrue(((env.armature_samples >= .005) & (env.armature_samples <= .020)).all())

    def test_schema4_resume_keeps_the_saved_reset_and_reward_contract(self):
        cfg, train, _ = resolved()
        saved = dict(env_cfg=class_to_dict(cfg), train_cfg=class_to_dict(train))
        old = saved['env_cfg']
        old['config_version'] = 4
        old['velocity_estimator'] = None
        del old['control']['leg_drive'], old['control']['leg_target_limit_rad']
        scales = old['rewards']['scales']
        for name in ('motor_load', 'positive_power', 'hip_alignment', 'action_excess'):
            del scales[name]
        scales.update(normalized_effort=-.03, wheel_corridor=-.5, reference_pose=-.5)
        del old['rewards']['reference_pose']['rolling_hip_fraction']
        old['phase_observation_mode'] = 'command_demand'
        del old['phase_guidance']['posture_gate_rad']
        del old['sim']['impratio']
        old['sim']['friction_cone'] = 'pyramidal'
        old['rewards'].pop('scrub_speed_scale_m_s')
        old['env']['num_privileged_obs'] = 65
        old.pop('physics_state_version')
        old['noise'].pop('velocity_input_error')
        old['noise']['noise_scales'].update(lin_vel=.05, ang_vel=.08, gravity=.02)
        for field in ('wavelength_range_m', 'relief_rms_m', 'spawn_jitter_fraction'):
            old['terrain'].pop(field, None)
        old['init_state'].update(joint_position_noise=0., joint_velocity_noise=0.)
        old['domain_rand']['friction_range'] = [.6, 1.2]
        old['terrain'].pop('patch_size_m', None)
        old['terrain']['terrain_kwargs']['sloped_terrain'] = {'slope': .06}
        del old['rewards']['recovery']['relief_period_s']
        restored, _ = restore_saved_config(saved)
        self.assertEqual(class_to_dict(restored), old)
        old['rewards']['recovery']['relief_period_s'] = .8
        with self.assertRaisesRegex(ValueError, 'schema 5'):
            restore_saved_config(saved)
        self.assertEqual(cfg.domain_rand.friction_range, [.2, 1.4])

    def test_clipped_delayed_fixed_reference_offsets_and_reset_observation(self):
        env = sampler_fixture(3)
        cfg = env.cfg
        names = cfg.asset.joint_names
        env.num_dof = 16
        env.default_dof_pos = torch.tensor([[cfg.init_state.default_joint_angles[n] for n in names]])
        env.action_scale = torch.tensor([cfg.control.action_scale[n] for n in names])
        torch.testing.assert_close(env.action_scale, torch.tensor([.2, .25, .25, 6.] * 4))
        env.action_limits = torch.tensor(action_limits(cfg, names))
        env.p_control_mask = torch.tensor([cfg.control.control_type[n] == 'P' for n in names])
        env.v_control_mask = ~env.p_control_mask
        env.position_control_mask = env.p_control_mask.float()
        env.p_control_dof_idx = env.leg_action_indices = env.p_control_mask.nonzero().flatten().tolist()
        env.v_control_dof_idx = env.v_control_mask.nonzero().flatten().tolist()
        env.t_control_dof_idx = []
        env.joint_dof_idx = list(range(16))
        env.dof_vel_limits = torch.full((16,), 30.1)
        env.dof_pos_limits = torch.tensor([[-10., 10.]] * 16)
        env.dof_pos = torch.zeros(3, 16)
        env.dof_vel = torch.zeros_like(env.dof_pos)
        env.robot = Mock()
        env._randomize_pd_gains = Mock()
        env.joint_names = names
        env._init_stand_resets()
        env.reset_kind_override = torch.tensor([0, 1, 2])
        env._reset_dofs(torch.arange(3))
        observed_error = (env.dof_pos - env.default_dof_pos)[:, env.leg_action_indices].clone()
        self.assertLess(float(observed_error[0].abs().max()), cfg.init_state.joint_position_noise + 1e-6)
        self.assertTrue((observed_error[1:, 0].abs() >= .02).all())
        nominal = env.default_dof_pos.clone()
        env.action_history = torch.zeros(3, 3, 16)
        env.action_delay_steps = torch.tensor([0, 1, 2])
        env.all_env_ids = torch.arange(3)
        env.sim = Mock()
        env._apply_pushes = Mock()
        cfg.domain_rand.push_robots = False
        env.post_physics_step = Mock()
        env.obs_buf = torch.zeros(3, 58)
        env.privileged_obs_buf = None
        env.rew_buf, env.reset_buf, env.extras = torch.zeros(3), torch.zeros(3), {}
        env.get_observations = lambda: env.obs_buf
        for raw, expected in ((12., [1., 0., 0.]), (-12., [-1., 1., 0.]), (0., [0., -1., 1.]),
                              (0., [0., 0., -1.])):
            env.step(torch.full((3, 16), raw))
            applied = torch.tensor(expected)[:, None]
            torch.testing.assert_close(env.robot.control_dofs_position.call_args.args[0],
                nominal[:, env.p_control_mask] + applied * torch.tensor([.5, .75, .5] * 4))
            torch.testing.assert_close(env.robot.control_dofs_velocity.call_args.args[0],
                applied.expand(-1, 4) * 20.)
            torch.testing.assert_close(env.default_dof_pos, nominal)
        # Observation offsets keep the same reference even with noisy resets.
        env.base_lin_vel = env.base_ang_vel = env.projected_gravity = torch.zeros(3, 3)
        env.commands_scale = torch.ones(3)
        env.obs_scales = cfg.normalization.obs_scales
        env.phase = torch.zeros(3)
        env.add_noise = False
        env.reference_pose_scales = torch.tensor([.08, .12, .12] * 4)
        env._recovery_critic_features = lambda: torch.zeros(3, 9)
        env.compute_observations()
        self.assertEqual(env.obs_buf.shape, (3, 58))
        torch.testing.assert_close(env.obs_buf[:, 12:24], observed_error)
        env.dof_pos[:] = nominal
        env.compute_observations()
        torch.testing.assert_close(env.obs_buf[:, 12:24], torch.zeros(3, 12))

    def test_signed_stand_templates_and_selective_reset_mix(self):
        torch.manual_seed(31)
        env = sampler_fixture(6000)
        # Deliberately permute the policy order to catch positional template mapping.
        env.joint_names = list(reversed(env.cfg.asset.joint_names))
        env.leg_action_indices = [i for i, name in enumerate(env.joint_names) if '_foot_' not in name]
        env.default_dof_pos = torch.tensor([[env.cfg.init_state.default_joint_angles[n] for n in env.joint_names]])
        env._init_stand_resets()
        rows = torch.arange(1, env.num_envs)
        env.reset_kind[0] = 9
        residual = env._sample_reset_positions(rows) - env.default_dof_pos
        kind = env.reset_kind[rows]
        torch.testing.assert_close(kind.bincount().float() / len(rows), torch.tensor([.5, .4, .1]), atol=.025, rtol=0.)
        self.assertEqual(env.reset_kind[0], 9)
        amplitude = env.cfg.init_state.joint_position_noise
        nominal = residual[kind == 0][:, env.leg_action_indices]
        self.assertTrue((nominal.abs() <= amplitude + 1e-6).all())
        self.assertTrue((nominal.std(dim=0) > .4 * amplitude).all())
        wheels = [i for i in range(len(env.joint_names)) if i not in env.leg_action_indices]
        self.assertTrue((residual[:, wheels] == 0.).all())
        hips = residual[:, env.hip_indices]
        self.assertTrue((hips[kind > 0].sign() == torch.tensor([1, -1, 1, -1])).all())
        self.assertTrue((hips[kind == 1, :2].abs() <= .08).all())
        self.assertTrue((hips[kind == 1, 2:].abs() >= .09).all())
        self.assertTrue((hips[kind == 1].abs() <= .18).all())
        self.assertTrue(((hips[kind == 2].abs() >= .20).sum(1) == 1).all())
        self.assertTrue((hips.abs() <= .30).all())
        # All eight flexion residuals must belong to one source, including the side-specific thigh signs.
        joints = [i for i in env.leg_action_indices if i not in env.hip_indices]
        same = torch.isclose(residual[kind != 0][:, None, joints], env.reset_templates[None, :, joints], atol=amplitude+1e-6)
        self.assertTrue(same.all(2).any(1).all())
        self.assertGreater(torch.unique(residual[kind == 1, joints[0]]).numel(), 100)
        env.reset_pairs = [(1, 2)]
        paired = env._sample_reset_positions(env.all_env_ids)
        torch.testing.assert_close(paired[1], paired[2], atol=0., rtol=0.)
        self.assertEqual(env.reset_kind[1], env.reset_kind[2])

    def test_selective_joint_velocity_jitter_is_physical_and_bounded(self):
        torch.manual_seed(9)
        env = sampler_fixture(16)
        env.joint_dof_idx = list(range(6, 22))
        env.num_dof = 16
        env.robot = Mock(n_dofs=22)
        env.height_samples = None
        ids = torch.tensor([2, 5, 7, 9])
        LeggedRobot._reset_root_states(env, ids)
        args, kwargs = env.robot.set_dofs_velocity.call_args
        torch.testing.assert_close(kwargs['envs_idx'], ids)
        rates = args[0]
        self.assertEqual(rates.shape, (4, 22))
        self.assertTrue((rates[:, :6] == 0.).all())
        self.assertTrue((rates[:, 6:].abs() <= env.cfg.init_state.joint_velocity_noise).all())
        self.assertTrue((rates[:, 6:].std(0) > 0.).all())

    def test_all_family_overrides_and_core_edge_reserve(self):
        families = torch.arange(7).repeat_interleave(64)
        env = sampler_fixture(len(families))
        core = torch.tensor([env.command_ranges[n] for n in AXES])
        reserve = torch.tensor([env.cfg.commands.sampling['reserve_ranges'][n] for n in AXES])
        self.assertEqual(core.tolist(), torch.tensor([[-.3, 1.], [-.3, .3], [-1., 1.]]).tolist())
        for kind in (0, 1, 2):
            torch.manual_seed(310 + kind)
            env.commands.zero_()  # Each draw begins at rest; releases are tested separately.
            with patch('torch.multinomial', side_effect=[families, torch.full_like(families, kind)]):
                env._resample_commands(torch.arange(len(families)))
            c, f = env.commands, families
            self.assertTrue(((c >= reserve[:, 0]) & (c <= reserve[:, 1])).all())
            outside = (c < core[:, 0]) | (c > core[:, 1])
            isolated = (f == 1) | (f == 3) | (f == 5)
            self.assertTrue((outside.sum(1) <= 1).all())
            self.assertTrue((outside.sum(1)[isolated] == (1 if kind == 2 else 0)).all())
            self.assertFalse(outside[~isolated].any())
            mixed = c[(f == 2) | (f == 6)].abs()
            sampling = env.cfg.commands.sampling
            speed = mixed[:, :2].sum(1) + mixed[:, 2] * sampling['wheel_half_track_m']
            self.assertTrue((speed <= sampling['mixed_wheel_budget_m_s'] + 1e-6).all())
            self.assertTrue((c[f == 0] == 0).all())
            self.assertTrue((c[f == 1, 1:] == 0).all())
            self.assertTrue((c[f == 2, 1] == 0).all())
            self.assertTrue((c[f == 3, :2] == 0).all())
            self.assertTrue((c[f == 5][:, [0, 2]] == 0).all())
            self.assertTrue((c[f == 4, 0].abs() <= .108).all())
            self.assertTrue((c[f == 4, 2].abs() <= .16).all())
            self.assertTrue((c[f == 4, 1] == 0).all())
            for family, axis in ((1, 0), (3, 2), (5, 1)):
                values = c[f == family, axis]
                self.assertTrue((values > 0).any() and (values < 0).any())
                if kind == 1:
                    self.assertTrue((values == core[axis, 0]).any() and (values == core[axis, 1]).any())
            if kind == 0:
                self.assertTrue((c[f == 1, 0] > .6).any())
                self.assertTrue((c[f == 3, 2].abs() < .15).any())
                self.assertTrue((c[f == 3, 2].abs() > .8).any())
                self.assertTrue((c[f == 5, 1].abs() > .25).any())
                self.assertTrue((c[f == 6, 0] > .6).any())
                self.assertTrue((c[f == 6, 1].abs() > .2).any())
                self.assertTrue((c[f == 6, 2].abs() > .5).any())

    def test_small_commands_survive_actual_deadzone(self):
        env = sampler_fixture(6)
        c = torch.tensor([[.02, 0, 0], [-.02, 0, 0], [0, .02, 0], [0, -.02, 0],
                          [0, 0, .05], [0, 0, -.05]])
        with patch('torch.multinomial', return_value=torch.tensor([1, 1, 5, 5, 3, 3])), \
             patch('robot_gym.envs.go2w.go2w_env.navigation_commands', return_value=(c.clone(), torch.zeros(6, dtype=torch.long))):
            env._resample_commands(torch.arange(6))
        torch.testing.assert_close(env.commands, c, rtol=0, atol=0)

    def test_release_from_each_direction_includes_settling_time(self):
        env = sampler_fixture(6)
        env.commands[:] = torch.cat((torch.eye(3), -torch.eye(3)))
        env.cfg.commands.sampling['release_probability'] = 1.
        env._resample_commands(torch.arange(6))
        self.assertFalse(env.commands.any())
        self.assertTrue((env.command_steps_left >= 5 / env.dt).all())

    def test_stepping_to_straight_holds_two_periods_without_resampling(self):
        ids = torch.arange(1, 7)
        families = torch.tensor([1, 1, 1, 1, 1, 5])
        previous = torch.tensor([[0., .2, 0.], [0., 0., -.6], [0., 0., 0.],
                                 [.4, 0., 0.], [0., -.2, 0.], [0., 0., .6]])
        next_cmd = torch.tensor([[.4, 0., 0.], [-.3, 0., 0.], [.4, 0., 0.],
                                 [.4, 0., 0.], [.005, 0., 0.], [0., .2, 0.]])
        states = []
        for version in (8, 9):
            env = sampler_fixture(8)
            env.cfg.config_version = version
            cfg = env.cfg.commands
            cfg.short_command_duration_range = [.5, .5]
            cfg.sustained_command_probability = cfg.discovery_segment_probability = 0.
            cfg.sampling['release_probability'] = 0.
            cfg.holds['long_hold_probability'] = cfg.holds['extended_hold_probability'] = 0.
            env.commands[ids] = previous
            torch.manual_seed(321)
            with patch('torch.multinomial', return_value=families), patch(
                    'robot_gym.envs.go2w.go2w_env.navigation_commands',
                    return_value=(next_cmd.clone(), torch.zeros_like(families))):
                env._resample_commands(ids)
            states.append(torch.get_rng_state())
            handoff = 80 if version == 9 else 25
            self.assertEqual(env.command_steps_left.tolist(), [0, handoff, handoff, 25, 25, 25, 25, 0])
            self.assertEqual(env.commands[ids, 0].tolist(), next_cmd[:, 0].masked_fill(
                next_cmd[:, 0].abs() < cfg.linear_deadzone, 0.).tolist())
        self.assertTrue(torch.equal(*states))

    def test_push_tiers_explicit_strong_branch_and_norm(self):
        cfg, _, _ = resolved()
        mixture = cfg.domain_rand.push_force_mixture
        # A deterministic stratified quantile grid exercises the exact tier masses.
        draws = torch.stack(((torch.arange(200, dtype=torch.float64) + .5) / 200,
                             torch.linspace(0., 1., 200, dtype=torch.float64),
                             torch.linspace(0., 1., 200, dtype=torch.float64)), dim=1)
        force, tier = horizontal_push_force(draws, mixture)
        self.assertEqual(torch.bincount(tier).tolist(), [120, 50, 30])
        norm = force.norm(dim=1)
        for index, (lo, hi) in enumerate(mixture['magnitude_ranges_n']):
            self.assertTrue(((norm[tier == index] >= lo - 1e-10) & (norm[tier == index] <= hi + 1e-10)).all())
        self.assertLessEqual(float(norm.max()), 150. + 1e-10)
        self.assertEqual(float(force[:, 2].abs().sum()), 0.)
        _, edges = horizontal_push_force(torch.tensor([[.599, .5, .5], [.60, .5, .5], [.849, .5, .5], [.85, .5, .5]]), mixture)
        self.assertEqual(edges.tolist(), [0, 1, 1, 2])
        endpoint = torch.ones(1000, 3)
        endpoint[:, 0] = .99
        endpoint[:, 2] = torch.linspace(0., 1., 1000)
        force, _ = horizontal_push_force(endpoint, mixture)
        self.assertTrue((force.norm(dim=1) <= 150.).all())

    def test_push_event_duration_direction_impulse_and_reapplication(self):
        env = sampler_fixture(3)
        env.push_force = torch.zeros(3, 1, 3)
        env.push_torque = torch.ones_like(env.push_force)
        env.active_push_force = torch.zeros_like(env.push_force)
        env.active_push_torque = torch.zeros_like(env.push_force)
        env.push_steps_left = torch.zeros(3, dtype=torch.long)
        env.next_push_steps = torch.ones(3, dtype=torch.long)
        env.push_event_tier = torch.full((3,), -1, dtype=torch.long)
        env.push_event_duration_steps = torch.zeros(3, dtype=torch.long)
        env.push_event_impulse_ns = torch.zeros(3)
        env.training_diagnostics = Mock()
        env.robot, env.base_link_idx = Mock(), 2
        torch.manual_seed(90)
        with patch('torch.rand', side_effect=[torch.tensor([[.1, .5, .0], [.82, .5, .25], [.99, .5, .5]]),
                                             torch.ones(3), torch.tensor([.1, .1, .9])]):
            env._sample_pushes()
        original = env.push_force.clone()
        torch.testing.assert_close(original[:, 0].norm(dim=1), torch.tensor([35., 75., 125.]))
        self.assertTrue(((env.next_push_steps >= 250) & (env.next_push_steps <= 500)).all())
        self.assertTrue(((env.push_steps_left >= 20) & (env.push_steps_left <= 40)).all())
        duration = env.push_steps_left.clone()
        impulse = torch.zeros(3)
        for tick in range(41):
            if tick % 4 == 0:
                env._sample_pushes()
            env._apply_pushes()
            call = env.robot.apply_links_external_wrench.call_args.kwargs
            self.assertEqual(call['links_idx_local'], [2])
            self.assertEqual(str(call['ref']), str(__import__('genesis').link_ref_frame.link_COM))
            arm = torch.zeros_like(original)
            arm[:2, :, 2] = .14
            expected_torque = torch.cross(arm, original, dim=-1) * (tick < duration)[:, None, None]
            torch.testing.assert_close(call['torque'], expected_torque)
            torch.testing.assert_close(call['force'], original * (tick < duration)[:, None, None])
            impulse += call['force'][:, 0].norm(dim=1) * env.cfg.sim.dt
        torch.testing.assert_close(impulse, env.push_event_impulse_ns)
        self.assertEqual(env.training_diagnostics.add.call_count, 3)
        torch.testing.assert_close(env.push_force, original)
        self.assertEqual(env.cfg.domain_rand.push_interval_range_s, [5., 10.])


    def test_joint_optimization_starts_without_a_parent(self):
        cfg, train, args = resolved()
        self.assertIsNone(getattr(args, 'resolved_checkpoint', None))
        self.assertFalse(train.runner.resume)
        for key in ('load_run', 'checkpoint', 'resume_path', 'checkpoint_load_cfg'):
            self.assertIsNone(getattr(train.runner, key))
        self.assertEqual((cfg.env.num_envs, train.runner.num_steps_per_env, train.runner.max_iterations), (4096, 32, 1600))
        self.assertEqual((train.algorithm.schedule, train.algorithm.learning_rate, train.algorithm.gamma,
                          train.algorithm.lam, train.algorithm.entropy_coef), ('adaptive', 1e-3, .99, .95, .005))
        self.assertEqual(train.actor.distribution_cfg['init_std'], .6)
        self.assertEqual(train.actor.distribution_cfg['std_range'], [.05, 1.])
        self.assertEqual(cfg.velocity_estimator['stage'], 'joint')
        self.assertEqual(cfg.velocity_estimator['leg_velocity_filter'], 0.)
        self.assertEqual(cfg.env.episode_length_s, 40.)
        self.assertEqual(cfg.domain_rand.action_delay_steps_range, [0, 0])
        self.assertEqual(cfg.control.leg_drive['delay_steps_range'], [0, 4])
        self.assertEqual(cfg.terrain.spawn_fractions, [.85, .05, .1])


class CommandEnvelope(unittest.TestCase):
    """Deployment and manual replay limit commands to what navigation_commands() samples."""

    def envelope(self):
        cfg, _, _ = resolved()
        env = Go2WEnv.__new__(Go2WEnv)
        env.cfg = cfg
        return cfg, env.command_envelope()

    def test_sampled_training_commands_pass_unchanged(self):
        from robot_gym.envs.go2w.go2w_env import navigation_commands
        from robot_gym.utils.deployment_history import limit_command
        cfg, envelope = self.envelope()
        torch.manual_seed(3)
        families = torch.arange(7).repeat(3000)
        commands, _ = navigation_commands(families, class_to_dict(cfg.commands.ranges), cfg.commands)
        limited = torch.tensor([limit_command(c, envelope) for c in commands.tolist()], dtype=torch.float64)
        torch.testing.assert_close(limited, commands.double(), atol=1e-6, rtol=1e-6)
        # The sample covers single-axis reserve draws and budget-limited mixed draws.
        speed = commands[:, 0].abs() + commands[:, 1].abs() + envelope['yaw_lever_arm_m'] * commands[:, 2].abs()
        mixed = (commands != 0).sum(1) > 1
        self.assertGreater(commands[:, 0].max(), 1.0)
        self.assertGreater(speed[mixed].max(), 1.29)

    def test_box_corners_scale_into_mixed_core_and_wheel_budget(self):
        from robot_gym.utils.deployment_history import limit_command
        _, envelope = self.envelope()
        self.assertEqual(envelope['single_axis_ranges'], [[-1.0, 1.5], [-0.6, 0.6], [-1.5, 1.5]])
        self.assertEqual(envelope['mixed_ranges'], [[-0.3, 1.0], [-0.3, 0.3], [-1.0, 1.0]])
        lever = envelope['yaw_lever_arm_m']
        for single, expected in (((1.5, 0., 0.), (1.5, 0., 0.)), ((2., 0., 0.), (1.5, 0., 0.)),
                                 ((-1.2, 0., 0.), (-1., 0., 0.)), ((0., 0., -2.), (0., 0., -1.5)),
                                 ((0., 0., 0.), (0., 0., 0.))):
            self.assertEqual(limit_command(single, envelope), expected)
        for raw in ((1.0, 0.3, 1.0), (1.5, 0.5, 1.5), (1.5, 0.5, -1.5), (1.5, 0., 1.5), (0., .5, 1.5), (-1., -.6, .2)):
            limited = limit_command(raw, envelope)
            ratio = np.divide(limited, raw, out=np.zeros(3), where=np.asarray(raw) != 0)
            # One factor keeps the direction and turn radius.
            np.testing.assert_allclose(ratio[np.asarray(raw) != 0], ratio[np.asarray(raw) != 0][0])
            self.assertLess(ratio.max(), 1.)
            box = np.asarray(envelope['mixed_ranges'])
            self.assertTrue(((box[:, 0] - 1e-12 <= limited) & (limited <= box[:, 1] + 1e-12)).all(), raw)
            self.assertLessEqual(abs(limited[0]) + abs(limited[1]) + lever * abs(limited[2]),
                                 envelope['mixed_wheel_budget_m_s'] + 1e-12)
        np.testing.assert_allclose(limit_command((1.5, 0.5, -1.5), envelope), (.85334, .28445, -.85334), atol=1e-5)
        no_budget = dict(envelope, mixed_wheel_budget_m_s=None)
        self.assertEqual(limit_command((1.0, 0.3, 1.0), no_budget), (1.0, 0.3, 1.0))
        with self.assertRaisesRegex(ValueError, 'contain zero'):
            limit_command((.5, 0., 0.), dict(envelope, single_axis_ranges=[[.1, 1.], [0, 0], [0, 0]]))

    def test_runs_without_wheel_budget_keep_their_unlimited_interface(self):
        cfg, _ = self.envelope()
        cfg.commands.sampling.pop('mixed_wheel_budget_m_s')
        env = Go2WEnv.__new__(Go2WEnv)
        env.cfg = cfg
        self.assertIsNone(env.command_envelope())

    def test_invalid_commands_and_envelopes_cannot_produce_a_target(self):
        from robot_gym.utils.deployment_history import limit_command
        _, envelope = self.envelope()
        for invalid in ((np.nan, 0, 0), (0, np.inf, 0), (0, 0), [[0, 0, 0]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                limit_command(invalid, envelope)
        for fields in (dict(mixed_ranges=[[0, 1]]), dict(mixed_ranges=[[0, np.nan]] * 3),
                       dict(mixed_wheel_budget_m_s=-1), dict(yaw_lever_arm_m=np.inf)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                limit_command((1, .2, 1), dict(envelope, **fields))


if __name__ == '__main__':
    unittest.main()
