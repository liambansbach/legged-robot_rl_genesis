"""Saved configurations and replay selectors, without constructing native physics."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import yaml
import torch

from robot_gym.envs import *  # noqa: F401,F403
from robot_gym.utils import task_registry, get_args
from robot_gym.utils.helpers import class_to_dict, update_cfg_from_args
from robot_gym.utils.replay import configure_nominal


def arguments(task, run, *extra):
    with patch.object(sys, "argv", ["play", "--task", task, "--load_run", str(run), *extra]):
        return get_args()


class ReplayTests(unittest.TestCase):
    def test_contact_cone_is_opt_in_for_new_go2w_runs(self):
        from robot_gym.envs.base.legged_robot import LeggedRobot
        directory = Path(__file__).resolve().parents[1] / "ressources/pretrained/go2w/go2w_locomotion/checkpoint"
        released, _, _ = task_registry.resolve_replay(arguments("go2w", directory, "--checkpoint", "2197"))
        for cfg in [released, *(task_registry.get_cfgs(task)[0] for task in ("dodo", "go2", "go2w"))]:
            env = object.__new__(LeggedRobot)
            env.cfg, env.headless = cfg, True
            with patch("robot_gym.envs.base.legged_robot.Scene") as scene:
                env._create_genesis_scene()
            options = scene.call_args.kwargs["rigid_options"]
            current = cfg.asset.name == "go2w" and cfg.config_version >= 8
            self.assertEqual(options.friction_cone.name, "elliptic" if current else "pyramidal")
            self.assertEqual(options.impratio, 100. if current else None)
            self.assertEqual((options.contact_resolution.name, options.constraint_timeconst, options.noslip_iterations),
                             ("convex", .01, 0))

    def test_play_terrain_is_independent_of_benchmark_terrain(self):
        from robot_gym.scripts.play import configure_play
        args = arguments("go2w", "unused")
        for saved_mode, override, patch, expected in (
            ("plane", None, None, "plane"), ("mild", None, None, "mild"),
            ("mild", "plane", None, "plane"), ("plane", "current", None, "mild"),
            ("plane", None, "uphill", "mild"), ("mild", None, "downhill", "mild"),
        ):
            with self.subTest(saved_mode=saved_mode, override=override, patch=patch):
                cfg, _ = task_registry.get_cfgs("go2w")
                cfg.terrain.mode, cfg.terrain.ramp_degrees = saved_mode, 2.
                args.terrain, args.terrain_patch = override, patch
                configure_play(cfg, args)
                self.assertEqual(cfg.terrain.mode, expected)
                self.assertEqual(getattr(cfg.terrain, "reset_patch", None), patch)
                use_current = override == "current" or (patch and saved_mode == "plane")
                self.assertEqual(cfg.terrain.ramp_degrees, 4. if use_current else 2.)
        cfg, _ = task_registry.get_cfgs("go2w")
        configure_nominal(cfg, args)
        self.assertEqual(cfg.terrain.mode, "plane")
        args.terrain, args.terrain_patch = "plane", "uphill"
        with self.assertRaisesRegex(ValueError, "--terrain plane"):
            configure_play(cfg, args)

    def test_walking_velocity_limits_match_the_published_models(self):
        from robot_gym.utils.urdf_reader import URDFReader
        root = Path(__file__).resolve().parents[1] / "ressources/pretrained"
        for task in ("go2", "dodo"):
            cfg, _ = task_registry.get_cfgs(task)
            with self.subTest(task=task):
                saved = yaml.safe_load((root / task / f"{task}_walking/config.yaml").read_text())
                self.assertIsNone(cfg.control.dof_vel_limits)
                self.assertEqual(URDFReader(cfg.asset.robot_file).velocity_limits(),
                                 saved["env_cfg"]["control"]["dof_vel_limits"])

    def test_runs_own_their_mutable_settings(self):
        for task in ("dodo", "go2", "go2w"):
            with self.subTest(task=task):
                cfg, train = task_registry.get_cfgs(task)
                other, other_train = task_registry.get_cfgs(task)
                cfg.init_state.default_joint_angles.clear()
                train.actor.hidden_dims.clear()
                self.assertTrue(other.init_state.default_joint_angles)
                self.assertTrue(other_train.actor.hidden_dims)

    def test_resume_starts_from_each_packaged_configuration(self):
        packages = Path(__file__).resolve().parents[1] / "ressources" / "pretrained"
        for task in ("dodo", "go2"):
            with self.subTest(task=task):
                folder = packages / task / f"{task}_walking"
                saved = yaml.safe_load((folder / "config.yaml").read_text())
                args = arguments(task, folder, "--resume", "--checkpoint", "1499",
                                 "--num_envs", "2", "--max_iterations", "1", "--run_name", "continued")
                cfg, train = task_registry.get_cfgs(task)
                cfg, train = update_cfg_from_args(cfg, train, args)
                self.assertEqual(cfg.asset.robot_file, saved["env_cfg"]["asset"]["robot_file"])
                self.assertEqual(cfg.control.stiffness, saved["env_cfg"]["control"]["stiffness"])
                self.assertEqual(class_to_dict(cfg.rewards.scales), saved["env_cfg"]["rewards"]["scales"])
                self.assertEqual(train.algorithm.learning_rate, saved["train_cfg"]["algorithm"]["learning_rate"])
                self.assertEqual(train.actor.distribution_cfg["class_name"], "GaussianDistribution")
                self.assertEqual(args.resolved_checkpoint, str(folder / "model_1499.pt"))
                self.assertEqual((cfg.env.num_envs, train.runner.max_iterations, train.runner.run_name),
                                 (2, 1, "continued"))

    def test_original_walking_objective_and_reset(self):
        packages = Path(__file__).resolve().parents[1] / "ressources/pretrained"
        for task in ("dodo", "go2"):
            with self.subTest(task=task):
                folder = packages / task / f"{task}_walking"
                args = arguments(task, folder, "--checkpoint", "1499")
                cfg, train, _ = task_registry.resolve_replay(args)
                self.assertEqual(cfg.commands.stand_command_probability, 0.0)
                self.assertEqual(cfg.commands.resampling_time, 10.0)
                self.assertIsNone(cfg.commands.resampling_time_range)
                self.assertFalse(cfg.domain_rand.randomize_action_delay)
                self.assertEqual(cfg.domain_rand.action_delay_steps_range, [0, 0])
                self.assertFalse(cfg.domain_rand.push_robots)
                # A subsequent save contains the translated settings explicitly.
                with TemporaryDirectory() as directory:
                    run = Path(directory)
                    saved = dict(env_cfg=class_to_dict(cfg), train_cfg=class_to_dict(train))
                    (run / "config.yaml").write_text(yaml.safe_dump(task_registry._make_yaml_safe(saved)))
                    (run / "model_1.pt").touch()
                    cfg, _, _ = task_registry.resolve_replay(arguments(task, run, "--checkpoint", "1"))
                self.assertTrue(cfg.rewards.legacy_walking)
                self.assertEqual(cfg.init_state.relative_joint_position_noise, 0.1)

                cls = task_registry.get_task_class(task)
                env = object.__new__(cls)
                env.cfg, env.device, env.robot = cfg, "cpu", Mock()
                env.num_dof = cfg.env.num_actions
                ref = torch.tensor([[cfg.init_state.default_joint_angles[n] for n in cfg.asset.joint_names]])
                env.default_dof_pos = ref
                env.position_control_mask = torch.ones_like(ref)
                env.dof_pos = ref.repeat(3, 1)
                env.dof_vel = torch.full_like(env.dof_pos, -0.25)
                env.dof_pos_limits = torch.tensor([[-3., 3.]]).repeat(env.num_dof, 1)
                env.joint_dof_idx = list(range(env.num_dof))
                env.commands = torch.tensor([[0., 0., 0.], [0., 0., 0.05], [0.2, 0., 0.]])
                env.dof_pos[:, 0] = torch.tensor([2.8, 3.1, -3.2])
                hard_limit_cost = torch.tensor([0., 0.1, 0.2])
                torch.testing.assert_close(env._reward_dof_pos_limits(), hard_limit_cost)
                cost = (env.dof_pos - ref).abs().sum(1) + 0.1 * env.dof_vel.abs().sum(1)
                torch.testing.assert_close(env._reward_stand_still(), cost * torch.tensor([1., 1., 0.]))
                if task == "dodo":
                    env.foot_euler = torch.arange(18).reshape(3, 2, 3) * 0.01
                    error = env.foot_euler[:, :, :2].square().sum((1, 2))
                    torch.testing.assert_close(env._reward_flat_feet(),
                                               torch.exp(-error / (2 * cfg.rewards.flat_foot_sigma**2 + 1e-8)))

                cfg.domain_rand.randomize_kp = cfg.domain_rand.randomize_kd = False
                ids = torch.tensor([0, 2])
                untouched = env.dof_pos[1].clone()
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(17)
                    expected = ref * torch.empty(2, env.num_dof).uniform_(0.9, 1.1)
                    torch.manual_seed(17)
                    env._reset_dofs(ids)
                torch.testing.assert_close(env.dof_pos[ids], expected, rtol=0, atol=0)
                torch.testing.assert_close(env.dof_pos[1], untouched)
                configure_nominal(cfg, args)
                env._reset_dofs(ids)
                torch.testing.assert_close(env.dof_pos[ids], ref.expand(2, -1), rtol=0, atol=0)

    def test_each_registered_task_restores_saved_values_and_latest_once(self):
        for task in ("dodo", "go2"):
            with self.subTest(task=task), TemporaryDirectory() as directory:
                path = Path(directory)
                cfg, train = task_registry.get_cfgs(task)
                saved = {"env_cfg": class_to_dict(cfg), "train_cfg": class_to_dict(train)}
                saved["env_cfg"]["rewards"]["scales"]["orientation"] = -7.123
                for section, fields in (("control", ("armature", "armature_override", "passive_damping")),
                                        ("asset", ("default_armature",)),
                                        ("domain_rand", ("randomize_armature",))):
                    for field in fields:
                        saved["env_cfg"][section].pop(field, None)
                (path / "config.yaml").write_text(yaml.safe_dump(task_registry._make_yaml_safe(saved)))
                for number in (9, 100, 1999):
                    (path / f"model_{number}.pt").touch()
                args = arguments(task, path, "--checkpoint", "-1", "--num_envs", "1", "--steps", "900", "--episode_length_s", "30")
                restored, training, checkpoint = task_registry.resolve_replay(args)
                self.assertEqual(checkpoint.name, "model_1999.pt")
                self.assertEqual(args.resolved_checkpoint, str(checkpoint))
                self.assertEqual(restored.rewards.scales.orientation, -7.123)
                self.assertEqual(restored.env.episode_length_s, 30)
                self.assertEqual(args.steps * restored.sim.dt * restored.control.decimation, 18)
                self.assertIsNone(restored.control.armature)
                self.assertIsNone(restored.asset.default_armature)
                self.assertFalse(restored.domain_rand.randomize_armature)
                self.assertTrue(hasattr(restored.rewards, "scales"))
                self.assertEqual(training.runner.obs_groups, train.runner.obs_groups)
                configure_nominal(restored, args)
                self.assertFalse(restored.noise.add_noise)
                args.load_run, args.run_name = None, str(path)
                self.assertEqual(task_registry.resolve_replay(args)[2], checkpoint)
                # The shipped early checkpoints identify their omitted distribution
                # name through native Gaussian state; saved numeric settings win.
                saved['train_cfg']['actor']['distribution_cfg'] = dict(init_std=.23, std_type='scalar')
                (path / 'config.yaml').write_text(yaml.safe_dump(task_registry._make_yaml_safe(saved)))
                torch.save({'actor_state_dict': {'distribution.std_param': torch.full((cfg.env.num_actions,), .23)}}, checkpoint)
                legacy, legacy_training, _ = task_registry.resolve_replay(args)
                self.assertIsNone(legacy.velocity_estimator)
                self.assertEqual(legacy_training.actor.distribution_cfg,
                                 dict(class_name='GaussianDistribution', init_std=.23, std_type='scalar'))


    def test_inference_runner_requires_trained_estimator(self):
        from robot_gym.utils.velocity_estimator import default_config
        cfg, train = task_registry.get_cfgs("dodo")
        cfg.velocity_estimator = default_config()
        train.runner.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        env = Mock(cfg=cfg)
        args = arguments("dodo", "unused")
        with patch("robot_gym.utils.task_registry.OnPolicyRunner") as build_runner:
            with self.assertRaisesRegex(ValueError, "saved estimator checkpoint"):
                task_registry.make_alg_runner(env, train_cfg=train, args=args, save_config=False)
            build_runner.assert_not_called()

    def test_export_copies_resolved_checkpoint_config(self):
        import json
        from robot_gym.utils.diagnostics import sha256
        from robot_gym.utils.export import export_policy
        source = (Path(__file__).resolve().parents[1] / "ressources/pretrained/go2w"
                  / "go2w_locomotion/reference/config.yaml")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "model_1.pt").touch()
            (folder / "config.yaml").write_bytes(source.read_bytes())
            args = arguments("go2w", folder, "--checkpoint", "1")
            cfg, train, _ = task_registry.resolve_replay(args)
            n = cfg.env.num_actions
            env = Mock(cfg=cfg, num_obs=cfg.env.num_observations, num_actions=n,
                       joint_names=cfg.asset.joint_names, obs_scales=cfg.normalization.obs_scales,
                       dt=.02, action_scale=torch.ones(1, n), default_dof_pos=torch.zeros(1, n))
            env.base_p_gains = env.base_d_gains = env.torque_limits = env.dof_vel_limits = torch.ones(n)
            env.export_metadata.return_value = {}
            with patch("robot_gym.utils.task_registry.OnPolicyRunner"):
                runner, _ = task_registry.make_alg_runner(env, train_cfg=train, args=args, save_config=False)
            self.assertEqual(Path(runner.source_config_path), folder / "config.yaml")
            runner.alg.get_policy.return_value.as_jit.return_value = torch.nn.Linear(env.num_obs, n)
            with patch("robot_gym.utils.diagnostics.joint_dynamics", return_value={}):
                export_policy(runner, env, folder / "export")
            self.assertEqual((folder / "export/training_config.yaml").read_bytes(), source.read_bytes())
            contract = json.loads((folder / "export/contract.json").read_text())
            self.assertEqual(contract["source_config_sha256"], sha256(source))

    def test_export_default_and_explicit_selection(self):
        from robot_gym.scripts.play import should_export_policy
        self.assertFalse(should_export_policy(arguments("dodo", "unused")))
        self.assertTrue(should_export_policy(arguments("dodo", "unused", "--export")))

    def test_play_refreshes_first_observation_after_task_state_load(self):
        from robot_gym.scripts.play import play
        cfg, train = task_registry.get_cfgs("dodo")
        args = arguments("dodo", "unused", "--steps", "1", "--headless")
        env = Mock(dt=.02, max_episode_length=1000, device="cpu")
        current = {"policy": torch.zeros(1, cfg.env.num_observations)}
        env.reset.return_value = (current.copy(), {})
        env.get_observations.side_effect = lambda: current.copy()
        env.step.return_value = (current, None, None, {})
        policy = Mock(return_value=torch.zeros(1, cfg.env.num_actions))
        runner = Mock()
        runner.get_inference_policy.return_value = policy
        def load(*unused, **kwargs):
            current["policy"] = torch.ones_like(current["policy"])
            return runner, train
        with patch.object(task_registry, "resolve_replay", return_value=(cfg, train, Path("model_1.pt"))), \
             patch.object(task_registry, "make_env", return_value=(env, cfg)), \
             patch.object(task_registry, "make_alg_runner", side_effect=load), \
             patch("robot_gym.scripts.play.gs.destroy"):
            play(args)
        self.assertTrue((policy.call_args.args[0]["policy"] == 1).all())


if __name__ == "__main__":
    unittest.main()
