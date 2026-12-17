"""Go2-W scratch, resume and historical replay contracts without simulator updates."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from robot_gym.envs import *  # noqa: F401,F403 - register before shared helpers
from robot_gym.envs.go2w.go2w_config import action_limits, validate_training
from robot_gym.envs.go2w.go2w_env import Go2WEnv
from robot_gym.utils import get_args, task_registry
from robot_gym.utils.helpers import class_to_dict, update_cfg_from_args


PUBLISHED = Path(__file__).resolve().parents[1] / 'ressources/pretrained/go2w/go2w_locomotion/checkpoint'


class TrainingInitialization(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        cfg, train = task_registry.get_cfgs('go2w')
        self.saved = dict(task='go2w', env_cfg=class_to_dict(cfg), train_cfg=class_to_dict(train))
        self.saved['env_cfg']['rewards']['scales']['tracking_yaw'] = 1.234
        self.saved['env_cfg']['control']['leg_drive']['ramp_updates'] = 181
        self.config = self.run / 'config.yaml'
        self.config.write_text(yaml.safe_dump(self.saved))
        # Config resolution only needs an existing checkpoint; native state is checked by the smoke.
        (self.run / 'model_7.pt').write_bytes(b'config-only fixture')

    def args(self, *flags):
        with patch.object(sys, 'argv', ['train', '--task', 'go2w', '--load_run', str(self.run),
                                       '--checkpoint', '7', '--max_iterations', '500', *flags]):
            return get_args()

    def resolve(self, *flags):
        args = self.args('--resume', *flags)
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
        original = self.config.read_bytes()
        cfg, train, _ = self.resolve()
        self.assertEqual(cfg.rewards.scales.tracking_yaw, 1.234)
        self.assertAlmostEqual(self.registered(cfg).reward_scales['tracking_yaw'], 1.234 * .02)
        self.assertEqual(cfg.control.leg_drive['ramp_updates'], 181)
        self.assertEqual(cfg.velocity_estimator['stage'], 'joint')
        self.assertEqual(cfg.velocity_estimator, self.saved['env_cfg']['velocity_estimator'])
        self.assertEqual(class_to_dict(cfg.rewards), self.saved['env_cfg']['rewards'])
        self.assertEqual(train.runner.checkpoint_load_cfg,
                         dict(actor=True, critic=True, optimizer=True, iteration=True))
        replay, _, _ = task_registry.resolve_replay(self.args())
        self.assertEqual(class_to_dict(replay.rewards), self.saved['env_cfg']['rewards'])
        self.assertEqual(class_to_dict(replay.control), self.saved['env_cfg']['control'])
        self.assertEqual(self.config.read_bytes(), original)

    def test_fresh_run_rejects_checkpoint_and_resume_rejects_partial_state(self):
        args = self.args()
        with self.assertRaises(ValueError):
            cfg, train = update_cfg_from_args(*task_registry.get_cfgs('go2w'), args)
            validate_training(args, cfg, train)
        cfg, train, args = self.resolve()
        for field in ('actor', 'critic', 'optimizer', 'iteration'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                train.runner.checkpoint_load_cfg[field] = False
                validate_training(args, cfg, train)
            train.runner.checkpoint_load_cfg[field] = True

    def test_resume_rejects_impossible_drive_delay_and_inconsistent_clock(self):
        config = self.saved['env_cfg']
        drive = config['control']['leg_drive']
        for steps in ([0, 5], [-1, 4], [3, 1], [1, 2.5]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                drive['delay_steps_range'] = steps
                self.config.write_text(yaml.safe_dump(self.saved))
                self.resolve()
        drive['delay_steps_range'] = [0, 4]
        config['phase_observation_mode'] = 'command_demand'
        self.config.write_text(yaml.safe_dump(self.saved))
        with self.assertRaisesRegex(ValueError, 'clock'):
            self.resolve()

    def test_joint_training_cannot_silently_switch_to_filtered_or_frozen_estimation(self):
        for flags in (('--estimator_init',), ('--estimator_stage', 'warmup'), ('--feedback_test', '1', '5', '.1')):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.resolve(*flags)
        self.saved['env_cfg']['velocity_estimator']['leg_velocity_filter'] = .5
        self.config.write_text(yaml.safe_dump(self.saved))
        with self.assertRaisesRegex(ValueError, 'raw leg velocity'):
            self.resolve()

    def test_published_resume_saves_only_its_original_schema_fields(self):
        cfg, train, _ = self.resolve('--load_run', str(PUBLISHED), '--checkpoint', '2197')
        self.assertFalse(hasattr(cfg, 'physics_state_version'))
        saved = dict(task='go2w', env_cfg=class_to_dict(cfg), train_cfg=class_to_dict(train))
        self.config.write_text(yaml.safe_dump(saved))
        replay, _, _ = task_registry.resolve_replay(self.args())
        self.assertFalse(hasattr(replay, 'physics_state_version'))
        self.assertEqual(class_to_dict(replay.rewards), saved['env_cfg']['rewards'])

    def test_published_pair_replays_with_original_gains_and_action_contract(self):
        replay, _, _ = task_registry.resolve_replay(self.args('--load_run', str(PUBLISHED), '--checkpoint', '2197'))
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
        self.assertEqual(replay.env.num_privileged_obs, 65)
        self.assertFalse(hasattr(replay.control, 'leg_drive'))
        self.assertFalse(hasattr(replay.control, 'leg_target_limit_rad'))
        self.assertEqual(action_limits(replay, replay.asset.joint_names), [1.] * 16)
        for name in replay.asset.joint_names:
            family = name.split('_')[1]
            self.assertEqual(replay.control.action_scale[name],
                             {'hip': .30, 'thigh': .35, 'calf': .40, 'foot': 18.}[family])
            self.assertEqual((replay.control.stiffness[name], replay.control.damping[name]),
                             (0., 1.) if family == 'foot' else (40., 1.))
