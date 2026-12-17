"""Focused CPU checks for the current Go2-W reward kernels; no simulator."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from robot_gym.envs.go2w.go2w_env import Go2WEnv, undesired_self_contacts, unique_contact_count
from robot_gym.envs.go2w.phase import broad_precision_tracking, huber, reference_pose_activation
from robot_gym.envs.go2w.go2w_config import validate_training
from robot_gym.utils import task_registry, get_args
from robot_gym.utils.helpers import class_to_dict, update_cfg_from_args



class ReferenceTracking(unittest.TestCase):
    def resolve(self, *extra):
        with patch.object(sys, 'argv', ['train','--task','go2w',*extra]):
            args = get_args()
        cfg, train = task_registry.get_cfgs('go2w')
        with patch('torch.load', side_effect=AssertionError('Fresh initialization must not read a model')):
            cfg, train = update_cfg_from_args(cfg, train, args)
            before = copy.deepcopy((class_to_dict(cfg),class_to_dict(train)))
            cfg, train = update_cfg_from_args(cfg, train, args)
            self.assertEqual(before,(class_to_dict(cfg),class_to_dict(train)))
            validate_training(args,cfg,train)
        return cfg,train,args

    def fixture(self):
        cfg,_,_=self.resolve()
        env=Go2WEnv.__new__(Go2WEnv)
        env.cfg,env.device,env.dt,env.num_envs=cfg,'cpu',.02,6
        env.commands=torch.tensor([[.5,0,0],[0,.03,0],[0,-.03,0],[0,0,.4],[0,0,-.4],[.2,.1,-.3]])
        env.swing_envelope = torch.zeros(6, 4)
        env.base_lin_vel=env.commands.clone();env.base_ang_vel=torch.zeros_like(env.commands)
        env.base_ang_vel[:,2]=env.commands[:,2]
        # Historical pose kernels still have explicit regression tests.
        env.cfg.rewards.reference_pose.update(lateral_full_m_s=.03, yaw_full_rad_s=.25, stepping_fraction=.05)
        return env

    def test_all_axes_track_requested_including_zero_cross_axes(self):
        env=self.fixture()
        for axis in range(3):
            torch.testing.assert_close(env._tracking_axis(axis),torch.ones(6))
            target=env.base_lin_vel if axis<2 else env.base_ang_vel
            for sign in (-1,1):
                target[:,axis]+=.03*sign
                self.assertTrue((env._tracking_axis(axis)<1).all())
                target[:,axis]-=.03*sign
        # A tiny lateral command does not switch the yaw precision kernel.
        env.base_ang_vel[:,2]+=.04
        before=env._tracking_axis(2)
        env.commands[:,1]=1e-7
        torch.testing.assert_close(env._tracking_axis(2),before)

    def test_bounded_precision_broad_sensitivity_and_start_stop(self):
        for scale in (.25,.15,.35):
            errors=torch.tensor([0.,.01,.03,.1,.5,1.,2.],dtype=torch.float64,requires_grad=True)
            actual=broad_precision_tracking(errors,scale,.03,.25)
            cost=(1-huber(errors/scale))-actual
            self.assertTrue(((cost>=0)&(cost<=.25+1e-14)).all())
            self.assertTrue((actual[:-1]>actual[1:]).all())
            actual.sum().backward()
            self.assertAlmostEqual(float(errors.grad[-1]),-1/scale)
            torch.testing.assert_close(actual,broad_precision_tracking(-errors,scale,.03,.25))
            # +.5 startup lag and -.5 stopping excess have identical costs.
            torch.testing.assert_close(broad_precision_tracking(torch.tensor(.5),scale,.03,.25),
                                       broad_precision_tracking(torch.tensor(-.5),scale,.03,.25))

    def test_actual_pose_signs_and_no_wheel_or_action_objective(self):
        env=self.fixture();env.commands.zero_()
        env.leg_action_indices=[i for i in range(16) if i%4!=3]
        env.default_dof_pos=torch.tensor([[0.,.7,-1.4,0.]*4])
        env.dof_pos=env.default_dof_pos.repeat(6,1)
        env.reference_pose_scales=torch.tensor([.08,.12,.12]*4)
        env.dof_pos[:,[3,7,11,15]]=123456.
        env.actions=torch.ones(6,16)  # Supporting target offsets are explicitly allowed.
        env.applied_actions=-env.actions
        torch.testing.assert_close(env._reward_reference_pose(),torch.zeros(6))
        env.dof_pos[1,env.leg_action_indices]+=torch.tensor([0.,.25,-.5]*4)  # crouch
        env.dof_pos[2,[0,4,8,12]]=torch.tensor([.2,-.2,.2,-.2])  # outward splay
        env.dof_pos[3,[0,4,8,12]]=torch.tensor([-.4,.4,.4,-.4])  # front clench
        env.dof_pos[4,env.leg_action_indices]=-env.default_dof_pos[:,env.leg_action_indices]
        cost=env._reward_reference_pose()
        self.assertTrue((cost[1:5]>cost[0]).all())
        self.assertEqual(float(cost[5]),0.)

    def test_smooth_relaxation_protects_small_signed_lateral(self):
        x=torch.linspace(-.051,.051,1003,dtype=torch.float64)
        commands=torch.zeros(len(x),3,dtype=x.dtype);commands[:,1]=x
        activation=reference_pose_activation(commands,.03,.25,.05)
        torch.testing.assert_close(activation,activation.flip(0))
        self.assertLess(float(abs(torch.diff(activation)).max()),.005)
        at=torch.tensor([[.5,0,0],[0,.02,0],[0,.03,0],[0,.05,0],[0,0,.25]])
        a=reference_pose_activation(at,.03,.25,.05)
        self.assertEqual(float(a[0]),1.)
        self.assertLess(float(a[1]),.30)
        torch.testing.assert_close(a[2:],torch.full((3,),.05))

    def test_reward_dt_once(self):
        env=self.fixture();env.base_ang_vel[:,2]+=.06
        env.reward_scales=dict(tracking_x=1.,tracking_y=1.,tracking_yaw=.8)
        raw=sum(w*env._tracking_axis(i) for i,w in enumerate([1.,1.,.8]))
        env.rew_buf=torch.zeros(6);env._prepare_reward_function();env.compute_reward()
        torch.testing.assert_close(env.rew_buf,raw*.02)

    def test_still_motors_cost_load_without_positive_work(self):
        from types import SimpleNamespace
        env = self.fixture()
        env.commands.zero_()
        env.wheel_action_indices = [3, 7, 11, 15]
        env.torques = torch.zeros(6, 16)
        env.dof_vel = torch.zeros_like(env.torques)
        drive = env.leg_drive = SimpleNamespace(
            load_weights=torch.tensor([1., 1., .25] * 4), hips=[0, 3, 6, 9],
            squares=torch.zeros(6, 12), positive_power=torch.zeros(6))
        drive.squares[1, 1] = 4 * 3.**2
        drive.squares[2, 2] = 4 * 6.**2
        drive.squares[3, 0] = 4 * 3.**2
        drive.positive_power[4] = 12.
        env.torques[5, [3, 7]] = 2.
        env.dof_vel[5, [3, 7]] = torch.tensor([-1., 2.])
        torch.testing.assert_close(env._reward_motor_load(), torch.tensor([0., 9., 9., 18., 0., 8.]))
        torch.testing.assert_close(env._reward_positive_power(), torch.tensor([0., 0., 0., 0., 3., 4.]))

    def test_excess_is_zero_through_the_limit_and_only_charges_unexecuted_requests(self):
        env = self.fixture()
        env.action_limits = torch.tensor([2., 3., 20./6.])
        ratio = torch.tensor([[0., 0., 0.], [1., -1., 1.], [1.5, 0., 0.],
                              [-1.5, 0., 0.], [0., 1.5, 0.], [0., -1.5, 1.5]])
        env.requested_actions = ratio * env.action_limits
        env.actions = env.requested_actions.clamp(-env.action_limits, env.action_limits)
        torch.testing.assert_close(env._reward_action_excess(), torch.tensor([0., 0., .25, .25, .25, .5]))
        torch.testing.assert_close(env.actions[1, 0], env.actions[2, 0])

    def test_equal_issued_targets_cost_the_same_after_rescaling(self):
        env = self.fixture()
        env.leg_action_indices, env.wheel_action_indices = [0, 1], [2]
        env.actions = torch.ones(6, 3)
        env.last_actions = torch.zeros_like(env.actions)
        env.action_scale = torch.tensor([[.2, .25, 6.]])
        for _ in range(2):
            torch.testing.assert_close(env._reward_leg_action_rate(), torch.full((6,), .2**2 + .25**2))
            torch.testing.assert_close(env._reward_wheel_action_rate(), torch.full((6,), 36.))
            env.actions.mul_(2)
            env.action_scale.mul_(.5)

    def test_legacy_quiet_stand_costs_separate_holding_effort_and_requested_motion(self):
        env = self.fixture()
        env.cfg.config_version = 11
        env.cfg.rewards.quiet_stand_rate_multiplier = 6.
        env.commands[:4] = 0.
        env.hip_indices = [0, 4, 8, 12]
        env.leg_action_indices = [i for i in range(16) if i % 4 != 3]
        env.actions = torch.zeros(6, 16)
        env.actions[:, [0, 3]] = 1.
        env.last_actions = torch.zeros_like(env.actions)
        env.torques = torch.zeros_like(env.actions)
        env.torques[:, 0] = -4.
        env.torques[:, 3] = 20.
        env.next_gait_state = torch.zeros(6, 3)
        env.next_gait_state[1, 0] = 1.
        env.recovery_relief = torch.tensor([0., 0., 1., 0., 0., 0.])
        torch.testing.assert_close(env._reward_leg_action_rate(), torch.tensor([6., .1, .1, 6., 1., 1.]))
        torch.testing.assert_close(env._reward_stand_hip_effort(), torch.tensor([10., 0., 0., 10., 0., 0.]))
        env.torque_limits = torch.ones(16) * 20.
        env.wheel_action_indices = [3, 7, 11, 15]
        normalized = env._reward_normalized_effort()
        torch.testing.assert_close(normalized[1:3] - .25, (normalized[:1] - .25).expand(2) * .1)
        env.cfg.config_version = 10
        env.cfg.rewards.quiet_stand_rate_multiplier = 3.
        torch.testing.assert_close(env._reward_leg_action_rate(), torch.tensor([3., 1., 1., 3., 1., 1.]))
        torch.testing.assert_close(env._reward_stand_hip_effort(), torch.tensor([10., 10., 10., 10., 0., 0.]))

    def test_targeted_contacts_deduplicate_and_exclude_adjacent_ground(self):
        allowed=~torch.eye(4,dtype=torch.bool)
        allowed[0,1]=allowed[1,0]=False
        contacts=dict(link_a=torch.tensor([[10,12,10,10,10,10,9]]),
            link_b=torch.tensor([[12,10,12,11,13,13,12]]),
            valid_mask=torch.tensor([[True,True,True,True,True,False,True]]),
            force_a=torch.tensor([[[9.,0,0],[9.,0,0],[20.,0,0],[20.,0,0],[.1,0,0],[20.,0,0],[20.,0,0]]]))
        torch.testing.assert_close(undesired_self_contacts(contacts,10,allowed,8.),torch.tensor([1]))
        torch.testing.assert_close(unique_contact_count(torch.tensor([[2,2,3,3]]),torch.tensor([[True,True,False,False]])),torch.tensor([1]))
        env=self.fixture();env.nonfoot_ground_link_count=torch.tensor([0,1,0,1,3,0])
        env.undesired_self_pair_count=torch.tensor([0,0,1,1,3,0])
        torch.testing.assert_close(env._reward_contact_safety(),torch.tensor([0,1,1,2,4,0]))

    def test_corridor_only_steps_and_zero_wheel_term_is_separate(self):
        env=self.fixture()
        from robot_gym.envs.go2w.phase import demand
        env.next_gait_state = torch.zeros(6, 3)
        env.next_gait_state[:, 0] = demand(env.commands)
        env.wheel_thigh_dx=torch.ones(6,4)*.2
        env.dx_reference=torch.tensor(env.cfg.rewards.phase_objective['wheel_thigh_dx_reference_m'])
        env.desired_swing=torch.zeros(6,4)
        self.assertEqual(float(env._reward_wheel_corridor()[0]),0.)
        self.assertTrue((env._reward_wheel_corridor()[1:]>0).all())
        env.wheel_action_indices=[3,7,11,15]
        env.dof_vel=torch.ones(6,16);env.commands.zero_()
        before=env._reward_wheel_rate_zero()
        env.base_lin_vel.fill_(50.);env.base_ang_vel.fill_(50.)
        torch.testing.assert_close(env._reward_wheel_rate_zero(),before)
        env.commands[:,1]=.02
        torch.testing.assert_close(env._reward_wheel_rate_zero(),torch.zeros(6))

    def test_persistent_posture_fast_catch_and_slope_settling(self):
        env = self.fixture()
        env.commands.zero_()
        env.command_resampling_enabled = True
        env.command_steps_left = torch.ones(6, dtype=torch.long)
        env.default_dof_pos = torch.zeros(1, 16)
        env.hip_indices = [0, 4, 8, 12]
        env.dof_pos = torch.zeros(6, 16)
        env.dof_pos[0, 8] = .11
        env.dof_pos[3, 8] = .09  # Same stance is within tolerance on the cross-slope.
        env.dof_pos[4, 8] = .07  # Subthreshold on level ground.
        env.ground_normal = torch.tensor([[0., 0., 1.]]).repeat(6, 1)
        env.ground_normal[3] = torch.tensor([0., .06976, .99756])  # Four degrees.
        env.base_ang_vel.zero_()
        env.base_ang_vel[1, 0] = 1.21
        env.base_ang_vel[5, 0] = .90  # Common motion below the new catch threshold.
        env.projected_gravity = torch.tensor([[.07, 0., -.9975]]).repeat(6, 1)
        env.projected_gravity[2, 0] = .20
        for name in ('hip_error_ticks', 'hip_settle_ticks', 'catch_settle_ticks', 'recovery_ticks', 'relief_ticks'):
            setattr(env, name, torch.zeros(6, dtype=torch.long))
        for name in ('posture_correction', 'balance_catch', 'recovering'):
            setattr(env, name, torch.zeros(6, dtype=torch.bool))
        env.catch_armed = torch.ones(6, dtype=torch.bool)
        for _ in range(9):
            env._update_recovery()
            self.assertEqual(env.recovering.tolist(), [False, True, True, False, False, False])
        env._update_recovery()
        self.assertEqual(env.posture_correction.tolist(), [True, False, False, False, False, False])
        env.base_ang_vel.zero_()
        env.projected_gravity[:, 0] = .07  # Remain on a mild slope.
        env.dof_pos[0, 8] = .08
        for _ in range(10):
            env._update_recovery()
        self.assertEqual(env.recovering.tolist(), [True, False, False, False, False, False])
        # A persistent squatted/splayed stance loses every temporary discount.
        for _ in range(80):
            env._update_recovery()
        self.assertTrue(env.posture_correction[0])
        self.assertEqual(float(env.recovery_relief[0]), 0.)
        env.recovery_ticks[0] = round(3. / env.dt)
        env.command_steps_left[0] = 1
        env.base_ang_vel[0, 0] = 1.25
        env._update_recovery()
        self.assertTrue(env.balance_catch[0])
        self.assertEqual(float(env.recovery_relief[0]), 1.)
        self.assertEqual(env.command_steps_left[0], 1)
        env.base_ang_vel.zero_()
        env.dof_pos[0, 8] = .04
        for _ in range(10):
            env._update_recovery()
        self.assertFalse(env.recovering.any())
        self.assertGreaterEqual(env.command_steps_left[0].item(), round(1. / env.dt))
        env.commands[0, 1] = .25
        for _ in range(8):
            env.base_ang_vel[0, 0] = 1.25
            env._update_recovery()
            self.assertTrue(env.balance_catch[0])  # Spontaneous moving catches always trigger.
            env.base_ang_vel[0, 0] = 0.
            for _ in range(10):
                env._update_recovery()
            self.assertFalse(env.balance_catch[0])
        self.assertGreater(env.relief_ticks[0], round(1.6 / env.dt))
        for _ in range(40):
            env._update_recovery()
        self.assertTrue(env.catch_armed[0])
        self.assertEqual(env.relief_ticks[0], 0)
        self.assertTrue(((env._recovery_critic_features() >= 0) & (env._recovery_critic_features() <= 1)).all())

    def test_schema7_unphased_rewards_and_holding_torque(self):
        env = self.fixture()
        env.cfg.config_version = 7
        env.cfg.rewards.phase_objective.update(correction_clearance_m=.04, unload_share=.15)
        env.commands.zero_()
        env.recovering = torch.tensor([False, True, True, True, True, True])
        env.balance_catch = torch.zeros_like(env.recovering)
        env.posture_correction = torch.zeros_like(env.recovering)
        env.recovery_relief = env.recovering.float()
        env.hip_indices = [0, 4, 8, 12]
        env.leg_action_indices = [i for i in range(16) if i % 4 != 3]
        env.wheel_action_indices = [3, 7, 11, 15]
        env.default_dof_pos = torch.zeros(1, 16)
        env.dof_pos = torch.zeros(6, 16)
        env.dof_pos[2, 0] = .12
        env.dof_pos[3, 1] = .12
        env.stand_hip_error = env.dof_pos[:, env.hip_indices].abs()
        env.reference_pose_scales = torch.tensor([.08, .12, .12] * 4)
        pose = env._reward_reference_pose()
        self.assertGreater(pose[2] - pose[1], 10 * (pose[3] - pose[1]))
        env.desired_clearance = env.desired_swing = torch.zeros(6, 4)
        env.wheel_clearance = torch.full((6, 4), .05)
        env.nominal_support_load = 48.
        env.wheel_normal_force = torch.zeros(6, 4)
        env.wheel_normal_force[:, 0] = 45.
        env.loaded_wheels = env.wheel_normal_force > env.cfg.rewards.contact_force_threshold
        for fn in (env._reward_phase_clearance, env._reward_phase_support, env._reward_insufficient_support):
            cost = fn()
            self.assertGreater(cost[0], 0.)
            self.assertTrue((cost[1:] == 0.).all())
        env.dof_vel = torch.ones(6, 16)
        speed_cost = env._reward_wheel_rate_zero()
        self.assertGreater(speed_cost[0], speed_cost[1])
        env.actions = torch.ones(6, 16)
        env.dof_vel.zero_()
        self.assertFalse(env._reward_wheel_rate_zero().any())
        env.torques = torch.zeros(6, 16)
        env.torque_limits = torch.ones(16)
        env.torques[0, 0] = env.torques[1, 1] = .5
        effort = env._reward_normalized_effort()
        torch.testing.assert_close(effort[0], 13 * effort[1])

        # Same mechanics, but a long-lived recovery flag: full phase, wheel and support
        # costs return; the existing pose term still charges occupancy and hip error.
        env.recovery_relief.zero_()
        env.dof_vel.fill_(1.)
        for fn in (env._reward_phase_clearance, env._reward_phase_support,
                   env._reward_insufficient_support, env._reward_wheel_rate_zero):
            cost = fn()
            torch.testing.assert_close(cost, cost[0].expand_as(cost))
        pose = env._reward_reference_pose()
        self.assertGreater(pose[1], pose[0])
        self.assertGreater(pose[2], pose[1])

    def test_loaded_scrub_cost_per_metre_including_zero_command_and_catch(self):
        env = self.fixture()
        env.commands.zero_()
        env.commands[4:, 1] = .25
        env.wheel_center_lateral_speed = torch.zeros(6, 4)
        env.wheel_contact_lateral_speed = torch.full((6, 4), .08)
        env.loaded_wheels = torch.ones(6, 4, dtype=torch.bool)
        env.loaded_wheels[:, 2:] = False
        env.wheel_normal_force = env.loaded_wheels.float() * 45.
        env.posture_correction = torch.tensor([False, True, True, False, False, False])
        env.balance_catch = torch.tensor([False, False, True, True, False, True])
        env.recovery_relief = (env.balance_catch | env.posture_correction).float()
        cost = env._reward_lateral_wheel_scrub()
        torch.testing.assert_close(cost, torch.full((6,), .5))
        env.wheel_contact_lateral_speed *= .5
        torch.testing.assert_close(2 * env._reward_lateral_wheel_scrub(), cost)
        env.wheel_normal_force *= 4 / 45  # Just below the stance threshold still costs lateral travel.
        torch.testing.assert_close(env._reward_lateral_wheel_scrub(), cost / 4)
        env.wheel_normal_force.zero_()
        self.assertFalse(env._reward_lateral_wheel_scrub().any())

        # A schema-6 resume still uses the saved, command-gated squared speed.
        env.cfg.config_version = 6
        env.cfg.phase_observation_mode = 'command_demand'
        env.cfg.rewards.recovery['posture_scrub_fraction'] = .35
        env.loaded_wheels[:, :2] = True
        torch.testing.assert_close(env._reward_lateral_wheel_scrub(),
            .04**2 * torch.tensor([0., .5*.35, 0., 0., .5, 0.]))

    def test_schema7_phase_free_correction_survives_resume(self):
        env = self.fixture()
        env.cfg.config_version = 7
        env.cfg.rewards.phase_objective.update(correction_clearance_m=.04, unload_share=.15)
        env.commands.zero_()
        env.posture_correction = env.recovering = torch.ones(6, dtype=torch.bool)
        env.balance_catch = torch.zeros_like(env.recovering)
        env.recovery_relief = torch.zeros(6)  # Test even after relief has expired.
        env.stand_hip_error = torch.zeros(6, 4)
        env.stand_hip_error[:, 1] = .10
        env.desired_clearance = torch.zeros(6, 4)
        env.wheel_clearance = torch.zeros(6, 4)
        env.wheel_normal_force = torch.full((6, 4), 45.)
        env.nominal_support_load = 45.
        for i, feet in enumerate(([], [0], [1], [1], [1], [0, 1])):
            env.wheel_clearance[i, feet] = .04
            env.wheel_normal_force[i, feet] = 0.
        env.wheel_normal_force[3, 1] = 12.  # Geometric lift alone is insufficient.
        env.wheel_clearance[4, 1] = .08
        cost = env._reward_phase_clearance()
        self.assertEqual(float(cost[2]), 0.)
        self.assertTrue((cost[[0, 1, 3, 4, 5]] > cost[2]).all())
        self.assertGreater(cost[1], cost[0])  # Lifting the wrong wheel gains nothing.
        for load in (24., 0.):
            previous = env._reward_phase_clearance()[0]
            env.wheel_normal_force[0, 1] = load
            partial = env._reward_phase_clearance()[0]
            self.assertGreater(previous, partial)
            self.assertGreater(partial, cost[2])  # Unloading without lift only earns partial credit.
        env.wheel_normal_force[0, 1] = 45.
        env.balance_catch[:] = True
        env.recovery_relief.fill_(1.)
        emergency = env._reward_phase_clearance()
        self.assertEqual(float(emergency[2]), float(emergency[5]))  # A second foot can catch.
        torch.testing.assert_close(emergency[0], cost[0])
        env.stand_hip_error.zero_()
        env.balance_catch.zero_()
        settled = env._reward_phase_clearance()
        self.assertEqual(float(settled[0]), 0.)
        self.assertGreater(settled[2], settled[0])  # Return to support as the hip settles.

    def test_self_induced_catch_cannot_profit_from_skipping_an_ordinary_swing(self):
        from robot_gym.envs.go2w.phase import targets
        env = self.fixture()
        env.commands[:] = torch.tensor([0., .25, 0.])
        env.leg_action_indices = [i for i in range(16) if i % 4 != 3]
        env.hip_indices = [0, 4, 8, 12]
        env.default_dof_pos = env.dof_pos = torch.zeros(6, 16)
        env.reference_pose_scales = torch.tensor([.08, .12, .12] * 4)
        env.wheel_clearance = torch.zeros(6, 4)
        env.nominal_support_load = 48.
        env.wheel_normal_force = torch.full((6, 4), 48.)
        env.balance_catch = env.recovering = torch.tensor([False, True] * 3)
        env.posture_correction = torch.zeros_like(env.recovering)
        env.stand_hip_error = torch.zeros(6, 4)
        env.recovery_relief = env.recovering.float()
        env._step_demand = lambda: torch.ones(6)
        scales = env.cfg.rewards.scales
        for phase in torch.arange(80) / 80.:
            env.desired_swing, env.desired_clearance = targets(phase.expand(6), env.commands,
                torch.tensor([0., .5, .5, 0.]), .65, env.cfg.phase_guidance['apex_m'])
            env.swing_envelope.copy_(env.desired_swing)
            rate = (env._reward_phase_clearance() * scales.phase_clearance
                    + env._reward_phase_support() * scales.phase_support
                    + env._reward_hip_alignment() * scales.hip_alignment)
            # A catch may use any foot but cannot skip the planted-foot cost.
            self.assertGreaterEqual(float(rate[0]) + 1e-6, float(rate[1]))
        # At tracking velocity the absolute return still favors continuing to a steady state.
        tracking = sum(getattr(scales, 'tracking_' + axis) for axis in ('x', 'y', 'yaw'))
        self.assertGreater(float((tracking + rate[1]) * env.dt), scales.termination * (1.-.99))

    def test_correcting_one_of_two_offset_hips_reduces_the_stand_cost(self):
        env = self.fixture()
        env.commands.zero_()
        env.leg_action_indices = [i for i in range(16) if i % 4 != 3]
        env.hip_indices = [0, 4, 8, 12]
        env.default_dof_pos = torch.zeros(1, 16)
        env.dof_pos = torch.zeros(6, 16)
        env.dof_pos[0, [8, 12]] = .10
        env.dof_pos[1, 12] = .10
        env.stand_hip_error = env.dof_pos[:, env.hip_indices].abs()
        env.reference_pose_scales = torch.tensor([.08, .12, .12] * 4)
        env.recovering = env.balance_catch = torch.zeros(6, dtype=torch.bool)
        env.recovery_relief = torch.zeros(6)
        env._step_demand = lambda: torch.ones(6)
        cost = env._reward_hip_alignment()
        self.assertGreater((cost[0] - cost[1]).item(), .35)
        self.assertGreater(cost[1], cost[2])

    def test_alignment_targets_the_offset_hip_and_allows_its_helper_to_lift(self):
        env = self.fixture()
        env.commands[:] = torch.tensor([.6, 0., 0.])
        env.stand_hip_error = torch.zeros(6, 4)
        env.stand_hip_error[:, 3] = .10  # RR is splayed at swing onset.
        env.swing_priority = torch.zeros_like(env.swing_envelope)
        envelope = torch.tensor([1., 0., 0., 1.]).repeat(6, 1)
        env.desired_swing = env._alignment_swing(envelope)
        torch.testing.assert_close(env.desired_swing[:, 3], torch.ones(6))
        self.assertFalse(env.desired_swing[:, :3].any())
        env.stand_hip_error.zero_()
        torch.testing.assert_close(env._alignment_swing(envelope), env.desired_swing)
        env.desired_clearance = .06 * env.desired_swing
        env.wheel_clearance = torch.zeros(6, 4)
        env.wheel_clearance[1, 0] = .06  # Raising the other wheel alone earns nothing.
        env.wheel_clearance[2, 3] = .06
        env.wheel_clearance[3, [0, 3]] = .06
        env.recovery_relief = torch.zeros(6)
        cost = env._reward_phase_clearance()
        self.assertEqual(cost[0], cost[1])
        self.assertGreater(cost[0], cost[2])
        self.assertEqual(cost[2], cost[3])
        env.recovery_relief.fill_(1.)
        self.assertTrue((env._reward_phase_clearance() == cost[0]).all())
        env._alignment_swing(envelope * 0)
        self.assertFalse(env._alignment_swing(envelope).any())
        env.commands[:, 1] = .25
        torch.testing.assert_close(env._alignment_swing(envelope), envelope)

    def test_rolling_hip_preference_leaves_wheel_speed_free(self):
        env = self.fixture()
        env.commands = torch.tensor([[0., 0., 0.], [.6, 0., 0.], [-.3, 0., 0.],
                                     [0., .25, 0.], [0., 0., .8], [.6, 0., 0.]])
        env.leg_action_indices = [i for i in range(16) if i % 4 != 3]
        env.hip_indices, env.wheel_action_indices = [0, 4, 8, 12], [3, 7, 11, 15]
        env.default_dof_pos = torch.zeros(1, 16)
        env.dof_pos = torch.zeros(6, 16)
        env.dof_pos[:5, 8] = .10
        env.dof_vel = torch.ones(6, 16)
        env.reference_pose_scales = torch.tensor([.08, .12, .12] * 4)
        env.stand_hip_error = env.dof_pos[:, env.hip_indices].abs()
        env.recovering = env.balance_catch = torch.zeros(6, dtype=torch.bool)
        env.recovery_relief = torch.zeros(6)
        env.next_gait_state = torch.ones(6, 3)
        cost = env._reward_hip_alignment()
        self.assertGreater(cost[0], cost[1])
        self.assertEqual(cost[1], cost[2])
        self.assertGreater(cost[1], cost[3:5].max())
        self.assertEqual(float(cost[5]), 0.)
        self.assertFalse(env._reward_wheel_rate_zero()[1:].any())

    def test_fresh_complete_and_rejects_loading(self):
        cfg,train,args=self.resolve()
        self.assertIsNone(getattr(args, 'resolved_checkpoint', None))
        self.assertFalse(train.runner.resume)
        for key in ('resume_path','load_run','checkpoint','checkpoint_load_cfg'):
            self.assertIsNone(getattr(train.runner,key))
        self.assertIsNone(cfg.training_resume)
        self.assertTrue(cfg.sim.enable_self_collision)
        self.assertEqual(cfg.phase_guidance['apex_m'],.06)
        self.assertEqual(cfg.commands.linear_deadzone,.01)
        for flags in [('--resume',),('--load_run','old'),('--checkpoint','1499')]:
            with self.subTest(flags=flags),self.assertRaises(ValueError):self.resolve(*flags)

    def test_resume_restores_complete_saved_config(self):
        cfg,train,_=self.resolve()
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            (folder/'config.yaml').write_text(yaml.safe_dump(dict(task='go2w',env_cfg=class_to_dict(cfg),train_cfg=class_to_dict(train))))
            torch.save({'iter':1},folder/'model_1.pt')
            with patch.object(sys,'argv',['train','--task','go2w','--resume','--load_run',temp,'--checkpoint','1','--max_iterations','2']):
                args=get_args()
            resumed,training=task_registry.get_cfgs('go2w')
            resumed, training = update_cfg_from_args(resumed, training, args)
            validate_training(args, resumed, training)
            self.assertEqual(resumed.config_version, cfg.config_version)
            self.assertEqual(training.runner.checkpoint_load_cfg,dict(actor=True,critic=True,optimizer=True,iteration=True))
            self.assertEqual(class_to_dict(resumed.rewards),class_to_dict(cfg.rewards))


if __name__=='__main__':unittest.main()
