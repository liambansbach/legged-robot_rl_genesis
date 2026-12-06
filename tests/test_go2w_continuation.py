"""Saved objective and actor-only warm-start guards; no simulator or optimizer updates."""
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from robot_gym.envs import *  # noqa: F401,F403 - register before shared helpers
from robot_gym.envs.go2w.go2w_config import validate_training
from robot_gym.envs.go2w.go2w_env import Go2WEnv
from robot_gym.utils import get_args, task_registry
from robot_gym.utils.helpers import class_to_dict, update_cfg_from_args


class TrainingInitialization(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        cfg, train = task_registry.get_cfgs('go2w')
        self.saved = dict(task='go2w', env_cfg=class_to_dict(cfg), train_cfg=class_to_dict(train))
        self.saved['env_cfg']['rewards']['scales']['tracking_yaw'] = 1.2
        self.config = self.run / 'config.yaml'
        self.config.write_text(yaml.safe_dump(self.saved))
        # Config resolution only needs an existing checkpoint; native state is checked by the smoke.
        (self.run / 'model_7.pt').write_bytes(b'config-only fixture')
        self.digest = hashlib.sha256(self.config.read_bytes()).hexdigest()

    def args(self, *flags):
        with patch.object(sys, 'argv', ['train', '--task', 'go2w', '--load_run', str(self.run),
                                       '--checkpoint', '7', '--max_iterations', '500', *flags]):
            return get_args()

    def resolve(self):
        args = self.args('--resume')
        cfg, train = task_registry.get_cfgs('go2w')
        cfg, train = update_cfg_from_args(cfg, train, args)
        validate_training(args, cfg, train)
        return cfg, train, args

    @staticmethod
    def registered(cfg):
        env = Go2WEnv.__new__(Go2WEnv)
        env.cfg, env.device, env.num_envs = cfg, 'cpu', 1
        env.dt = cfg.sim.dt * cfg.control.decimation
        env.reward_scales = class_to_dict(cfg.rewards.scales)
        env._prepare_reward_function()
        return env

    def test_ordinary_resume_and_replay_retain_saved_scales(self):
        cfg, train, _ = self.resolve()
        self.assertEqual(cfg.rewards.scales.tracking_yaw, 1.2)
        self.assertEqual(self.registered(cfg).reward_scales['tracking_yaw'], .024)
        self.assertEqual(class_to_dict(cfg.rewards), self.saved['env_cfg']['rewards'])
        self.assertEqual(train.runner.checkpoint_load_cfg,
                         dict(actor=True, critic=True, optimizer=True, iteration=True))
        replay, _, _ = task_registry.resolve_replay(self.args())
        self.assertEqual(class_to_dict(replay.rewards), self.saved['env_cfg']['rewards'])
        self.assertEqual(hashlib.sha256(self.config.read_bytes()).hexdigest(), self.digest)

    def test_published_pair_replays_and_stage_uses_current_config(self):
        parent_dir = Path(__file__).resolve().parents[1] / 'ressources/pretrained/go2w/go2w_locomotion/checkpoint'
        parent = parent_dir / 'model_2197.pt'
        replay, _, _ = task_registry.resolve_replay(self.args('--load_run', str(parent_dir), '--checkpoint', '2197'))
        self.assertEqual((replay.config_version, replay.terrain.mode, replay.velocity_estimator['stage']),
                         (3, 'plane', 'warmup'))
        self.assertFalse(hasattr(replay.init_state, 'stand_reset'))
        self.assertFalse(hasattr(replay.noise, 'quiet_trace'))
        self.assertEqual(replay.phase_guidance['apex_m'], .04)
        from robot_gym.envs.go2w.evaluation.recovery import configure_screen
        configure_screen(replay, self.args())
        self.assertEqual(replay.rewards.recovery['hip_enter_rad'], .10)
        self.assertEqual(replay.rewards.recovery['hip_exit_rad'], .06)
        self.assertEqual((replay.rewards.recovery['rate_enter_rad_s'], replay.rewards.recovery['rate_exit_rad_s']),
                         (.85, .35))
        with patch.object(sys, 'argv', ['train', '--task', 'go2w', '--init_stage_from', str(parent)]):
            args = get_args()
        cfg, train = task_registry.get_cfgs('go2w')
        cfg, train = update_cfg_from_args(cfg, train, args)
        validate_training(args, cfg, train)
        self.assertEqual(cfg.config_version, 11)
        self.assertEqual(cfg.training_resume['phase_observation_mode'], 'command_demand')
        self.assertEqual(cfg.phase_observation_mode, 'command_or_rolling_posture')
        self.assertIsNone(cfg.velocity_estimator)
        self.assertEqual(train.runner.checkpoint_load_cfg, dict(actor=True, critic=False, optimizer=False, iteration=False))
        self.assertEqual((train.runner.resume, train.algorithm.schedule, train.algorithm.learning_rate),
                         (False, 'fixed', 1e-4))
        self.assertEqual(cfg.init_state.default_joint_angles, replay.init_state.default_joint_angles)
        self.assertEqual(cfg.control.action_scale, replay.control.action_scale)
        for name in cfg.asset.joint_names:
            wheel = name.endswith('_foot_joint')
            self.assertEqual((cfg.control.stiffness[name], cfg.control.damping[name]),
                             (0., 1.) if wheel else (25., .8))
            self.assertEqual((replay.control.stiffness[name], replay.control.damping[name]),
                             (0., 1.) if wheel else (40., 1.))
        self.assertEqual(cfg.training_resume['source_kp'], replay.control.stiffness)
        self.assertEqual(cfg.training_resume['source_kd'], replay.control.damping)
        self.assertEqual(cfg.training_resume['checkpoint'], str(parent))
        with self.assertRaisesRegex(ValueError, 'training-only'):
            task_registry.resolve_replay(args)

    def test_published_resume_saves_only_its_original_schema_fields(self):
        package = Path(__file__).resolve().parents[1] / 'ressources/pretrained/go2w/go2w_locomotion/checkpoint'
        args = self.args('--resume', '--load_run', str(package), '--checkpoint', '2197')
        cfg, train = update_cfg_from_args(*task_registry.get_cfgs('go2w'), args)
        validate_training(args, cfg, train)
        self.assertFalse(hasattr(cfg, 'physics_state_version'))
        self.assertEqual(cfg.env.num_privileged_obs, 65)
        # A newly written ordinary-resume config must replay through the same strict loader.
        saved = dict(task='go2w', env_cfg=class_to_dict(cfg), train_cfg=class_to_dict(train))
        self.config.write_text(yaml.safe_dump(saved))
        replay, _, _ = task_registry.resolve_replay(self.args())
        self.assertFalse(hasattr(replay, 'physics_state_version'))
        self.assertEqual(class_to_dict(replay.rewards), saved['env_cfg']['rewards'])

    def test_schema6_resume_preserves_the_indoor_truth_objective(self):
        old = self.saved['env_cfg']
        old['config_version'] = 6
        del old['rewards']['quiet_stand_rate_multiplier'], old['rewards']['scales']['stand_hip_effort']
        old['physics_state_version'] = 2
        old['phase_observation_mode'] = 'command_demand'
        del old['phase_guidance']['posture_gate_rad']
        del old['sim']['impratio']
        old['sim']['friction_cone'] = 'pyramidal'
        old['phase_guidance']['apex_m'] = .05
        rewards = old['rewards']
        del rewards['reference_pose']['rolling_hip_fraction']
        del rewards['scrub_speed_scale_m_s']
        rewards['phase_objective']['clearance_scale_m'] = .04
        rewards['recovery'].update(hip_enter_rad=.10, hip_exit_rad=.06, posture_scrub_fraction=.35,
                                   moving_catch_cost=2.)
        self.config.write_text(yaml.safe_dump(self.saved))
        cfg, _, _ = self.resolve()
        self.assertEqual(class_to_dict(cfg.rewards), rewards)
        self.assertEqual(cfg.phase_guidance, old['phase_guidance'])
        self.assertEqual(cfg.env.num_privileged_obs, 74)

    def test_schema8_saved_clock_and_warm_start_provenance(self):
        from robot_gym.envs.go2w.go2w_config import stage_parent
        old = self.saved['env_cfg']
        old['config_version'] = 8
        del old['rewards']['quiet_stand_rate_multiplier'], old['rewards']['scales']['stand_hip_effort']
        old['phase_observation_mode'] = 'command_or_posture'
        del old['rewards']['reference_pose']['rolling_hip_fraction']
        self.config.write_text(yaml.safe_dump(self.saved))
        cfg, _, _ = self.resolve()
        self.assertEqual(class_to_dict(cfg.rewards), old['rewards'])
        self.assertEqual(cfg.phase_observation_mode, 'command_or_posture')
        parent = stage_parent(self.run/'model_7.pt')
        self.assertEqual(parent['phase_observation_mode'], cfg.phase_observation_mode)
        self.assertEqual(parent['posture_gate_rad'], cfg.phase_guidance['posture_gate_rad'])
        old['phase_observation_mode'] = 'command_or_rolling_posture'
        self.config.write_text(yaml.safe_dump(self.saved))
        with self.assertRaisesRegex(ValueError, 'schema 8 requires the command_or_posture clock'):
            self.resolve()

    def test_stage_rejects_reordered_parent_joints(self):
        self.saved['env_cfg']['asset']['joint_names'].reverse()
        self.config.write_text(yaml.safe_dump(self.saved))
        with patch.object(sys, 'argv', ['train', '--task', 'go2w', '--init_stage_from', str(self.run/'model_7.pt')]):
            args = get_args()
        cfg, train = task_registry.get_cfgs('go2w')
        with self.assertRaisesRegex(ValueError, 'asset.joint_names'):
            cfg, train = update_cfg_from_args(cfg, train, args)

    def test_stage_rejects_unexpected_drive_change(self):
        from robot_gym.envs.go2w.go2w_config import stage_parent
        gains = self.saved['env_cfg']['control']['damping']
        for joint, group in (('FL_foot_joint', 'wheel'), ('FL_hip_joint', 'leg')):
            with self.subTest(joint=joint):
                original = gains[joint]
                gains[joint] = 4.
                self.config.write_text(yaml.safe_dump(self.saved))
                with self.assertRaisesRegex(ValueError, f'parent {group} gains'):
                    stage_parent(self.run / 'model_7.pt')
                gains[joint] = original
