"""Fixed-size diagnostics must preserve samples and leave the task/RNG untouched."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import robot_gym.envs  # Register tasks before shared diagnostic imports.
from genesis.utils.geom import quat_to_xyz
from robot_gym.envs.go2w.phase import step_demand
from robot_gym.envs.go2w.evaluation.training_diagnostics import TrainingDiagnostics


class DiagnosticsReductionsTest(unittest.TestCase):
    def make_diagnostics(self, count=37):
        d = TrainingDiagnostics.__new__(TrainingDiagnostics)
        d.family_ids = torch.arange(len(d.families))
        d.command_families = torch.arange(count) % 8 - 1
        d.env = SimpleNamespace(
            command_hold_kind=torch.arange(count) % 3,
            base_quat=torch.nn.functional.normalize(torch.randn(count, 4), dim=1),
            reset_buf=torch.arange(count) % 11 == 0,
            nonfoot_contact_count=(torch.arange(count) % 9 == 0).long(),
            wheel_center_lateral_speed=torch.randn(count, 4),
            loaded_wheels=torch.randn(count, 4) > 0,
        )
        d.reset_aggregates()
        return d

    @patch('genesis.EPS', 1e-12)  # Geometry arithmetic only; no simulator initialization.
    def test_family_reward_and_posture_reductions(self):
        torch.manual_seed(12)
        d = self.make_diagnostics()
        raw, commands = torch.randn(37), torch.randn(37, 3)
        commands[:8] = 0.
        d.env.base_lin_vel = torch.randn(37, 3)
        d.env.base_ang_vel = torch.randn(37, 3)
        d.env.wheel_contact_lateral_speed = torch.randn(37, 4)
        before = {k: v.clone() for k, v in vars(d.env).items() if torch.is_tensor(v)}
        rng = torch.get_rng_state().clone()
        d.reward(raw, commands)
        d.reward(raw, commands)
        masks = [torch.ones(37, dtype=torch.bool), d.command_families == -1]
        masks.extend(d.command_families == i for i in range(7))
        expected = []
        for mask in masks:
            values = torch.where(mask, raw, 0)
            expected.append(torch.stack((mask.sum(), values.sum(), (values < 0).sum(),
                                         (-values.clamp_max(0)).sum())).float() * 2)
        torch.testing.assert_close(d.rewards, torch.stack(expected))
        actual = torch.cat((d.env.base_lin_vel[:, :2], d.env.base_ang_vel[:, 2:]), dim=-1)
        errors = (actual - commands).abs()
        torch.testing.assert_close(d.tracking, torch.stack([errors[mask].sum(0) * 2 for mask in masks]))
        angles = quat_to_xyz(d.env.base_quat, rpy=True)[:, :2]
        valid = ~d.env.reset_buf.bool() & (d.env.nonfoot_contact_count == 0)
        expected = []
        for family in range(7):
            mask = valid & (d.command_families == family)
            samples = torch.where(mask[:, None], angles, 0)
            expected.append(torch.cat((mask.sum().reshape(1), samples.sum(0),
                                       samples.square().sum(0))) * 2)
        torch.testing.assert_close(d.posture, torch.stack(expected))
        moving = valid & (step_demand(commands) > 0)
        speed2 = d.env.wheel_contact_lateral_speed[moving].square() * d.env.loaded_wheels[moving]
        expected_scrub = torch.stack((moving.sum(), (moving & (raw < 0)).sum(),
                                     speed2.sum() / 4)) * 2
        torch.testing.assert_close(d.scrubbing, expected_scrub)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        for key, value in before.items():
            self.assertTrue(torch.equal(value, getattr(d.env, key)), key)

    def test_stop_velocity_pairs_the_actor_input_with_truth_across_updates(self):
        d = self.make_diagnostics(3)
        d.env.dt = .02
        d.previous_valid = torch.zeros(3, dtype=torch.bool)
        d.stop_ticks = torch.full((3,), -1, dtype=torch.long)
        policy = torch.zeros(3, 58)
        policy[:, 0] = torch.tensor([.02, -.04, .1])
        target = torch.tensor([[-.01, 0., 0.], [.01, 0., 0.], [.2, 0., 0.]])
        obs = {"policy": policy, "velocity_target": target}
        policy[0, 9], policy[1, 11] = -.3, 1.
        d.record_stop_velocity(obs, 2.)
        d.previous_valid.fill_(True)
        policy[:, 9:12].zero_()
        for _ in range(63):
            d.record_stop_velocity(obs, 2.)
        d.reset_aggregates()
        for _ in range(13):
            d.record_stop_velocity(obs, 2.)
        self.assertEqual(int(d.rollout["stop_vx"][1]), 0)
        d.record_stop_velocity(obs, 2.)
        total, count = d.rollout["stop_vx"]
        self.assertEqual(int(count), 2)  # The third environment never moved.
        torch.testing.assert_close(total, torch.tensor([0., .02, -.01, .05]))
        d.previous_valid[0] = False
        policy[1, 10] = .001
        d.record_stop_velocity(obs, 2.)
        self.assertEqual(int(d.rollout["stop_vx"][1]), 2)
        self.assertEqual(d.stop_ticks.tolist(), [-1, 0, -1])

    def test_masked_slew_counts_and_all_excluded(self):
        d = self.make_diagnostics()
        value = torch.randn(37, 16)
        mask = torch.arange(37) % 3 == 0
        d.add('slew', value, mask)
        d.add('slew', value * 2, mask)
        total, count = d.rollout['slew']
        self.assertEqual(int(count), 2 * int(mask.sum()))
        torch.testing.assert_close(total / count, 1.5 * value[mask].mean(0))
        d.add('excluded', value, torch.zeros_like(mask))
        self.assertEqual(int(d.rollout['excluded'][1]), 0)
        self.assertFalse(bool(d.rollout['excluded'][0].any()))
        d.add('unmasked', value)
        self.assertEqual(d.rollout['unmasked'][1], 37)
        torch.testing.assert_close(d.rollout['unmasked'][0], value.sum(0))

    def test_reward_totals_and_dt_are_unchanged(self):
        d = self.make_diagnostics()
        raw = torch.linspace(-2, 2, 37)
        weighted = raw * -.1 * .02
        for _ in range(64):
            d.reward_term('geometric', raw, weighted)
        count, total, contribution = d.term_totals['geometric']
        self.assertEqual(count, 37 * 64)
        expected_raw = torch.zeros(())
        expected_weighted = torch.zeros(())
        for _ in range(64):
            expected_raw += raw.sum()
            expected_weighted += weighted.sum()
        torch.testing.assert_close(total, expected_raw, rtol=0, atol=0)
        torch.testing.assert_close(contribution, expected_weighted, rtol=0, atol=0)
        self.assertTrue(torch.equal(raw, torch.linspace(-2, 2, 37)))

    def test_record_actions_excludes_reset_boundaries(self):
        d = self.make_diagnostics(4)
        d.env.cfg = SimpleNamespace(normalization=SimpleNamespace(clip_actions=1.),
                                    control=SimpleNamespace(wheel_velocity_target_limit=18.))
        d.env.action_scale = torch.tensor([.3, .35, .4, 18.] * 4)
        d.env.wheel_action_indices = [3, 7, 11, 15]
        d.env.dt = .02
        d.previous_mean = d.previous_sample = None
        d.previous_valid = torch.tensor([True, False, True, False])
        first, second = torch.randn(4, 16), torch.randn(4, 16)
        d.record_actions(first, first / 2)
        d.record_actions(second, second / 2)
        expected = ((d.targets(second) - d.targets(first))[d.previous_valid] / .02).square()
        total, count = d.rollout['sampled_target_slew_squared_per_s2']
        self.assertEqual(int(count), 2)
        torch.testing.assert_close(total / count, expected.mean(0))

    def test_per_joint_physical_limits_determine_clipping_and_slew(self):
        d = self.make_diagnostics(4)
        d.env.cfg = SimpleNamespace(normalization=SimpleNamespace(clip_actions=100.),
                                    control=SimpleNamespace(wheel_velocity_target_limit=18.))
        d.env.action_scale = torch.tensor([.2, .25, .25, 6.] * 4)
        d.env.action_limits = torch.tensor([2., 2.5, 1.5, 3.] * 4)
        d.env.wheel_action_indices = [3, 7, 11, 15]
        d.previous_mean = d.previous_sample = None
        actions = torch.tensor([[2., -2., 1.7, -4.] * 4] * 4)
        d.record_actions(actions, actions)
        torch.testing.assert_close(d.targets(actions), torch.tensor([[.4, -.5, .375, -18.] * 4] * 4))
        torch.testing.assert_close(d.rollout["sampled_action_clipping_fraction"][0],
                                   torch.tensor([0., 0., 4., 4.] * 4))
        torch.testing.assert_close(d.rollout["deterministic_mean_saturation_fraction"][0],
                                   torch.tensor([4., 0., 4., 4.] * 4))


if __name__ == '__main__':
    unittest.main()
