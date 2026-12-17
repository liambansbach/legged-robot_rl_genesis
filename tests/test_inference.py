import unittest
import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from robot_gym.envs import *  # noqa: F401,F403 -> register tasks before utils imports
from robot_gym.utils.export import BoundedPolicy
from robot_gym.envs.go2w.evaluation.evaluate import (
    response_metrics, diagnostic_metrics, lateral_metrics, mirror_pair_summary,
    pose_recovery_metrics, cases, MIRROR_PAIRS, POSE_RECOVERY_CASES,
    swing_events, velocity_window_metrics,
)
from robot_gym.utils.diagnostics import rotate_wxyz, wheel_axles_body
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
import numpy as np


class InferenceTests(unittest.TestCase):
    def test_post_landing_load_uses_the_last_complete_step_and_full_followup(self):
        from robot_gym.envs.go2w.evaluation.recovery import post_landing_hip_load
        torques = np.zeros((250, 4))
        torques[100:200, 1] = -3.
        event = dict(wheel='FL', first=20, last=30, step=True, censored=False, zero_command=True)
        events = [event, dict(event, wheel='RL', first=40, last=50)]
        measured = post_landing_hip_load(events, torques, .02, 0, 250)
        self.assertEqual(measured['wheels'], ['RL'])
        self.assertEqual(measured['hip_rms_nm'], [0., 3., 0., 0.])
        self.assertEqual(measured['hip_mean_nm'][1], -3.)
        self.assertEqual(post_landing_hip_load(events, torques, .02, 0, 190)['status'], 'incomplete')
        self.assertEqual(post_landing_hip_load(events, torques, .02, 60, 250)['status'], 'no_observed_step')
        other_wheel_in_air = dict(event, wheel='FR', first=45, last=249, step=False, censored=True)
        self.assertEqual(post_landing_hip_load(events + [other_wheel_in_air], torques, .02, 0, 250)['status'], 'incomplete')

    def test_quiet_stand_filter_bounds_physical_lag_and_passes_through_catches_and_wheels(self):
        from robot_gym.envs.go2w.deployment import QuietStandPolicy
        from robot_gym.envs.go2w.go2w_config import GO2WCfg

        class RecordedTarget(torch.nn.Module):
            def forward(self, history):
                return history[:, 0, 37:53], history[:, 0, :3]

        cfg = GO2WCfg()
        names = cfg.asset.joint_names
        model = QuietStandPolicy(RecordedTarget(), names, cfg.control.action_scale)
        history = torch.zeros(8, 5, 55)
        history[:, :, 5] = -1.
        history[:, 0, 37:53] = .8
        history[0, -1, 37:53] = .79
        history[2, -1, 0] = .42  # catch
        history[3, -1, 3] = .2  # tilted
        history[4, -1, 7] = .001  # an issued lateral command
        history[5, -1, -1] = .5  # active posture correction
        history[6, -1, 37:53] = .8  # equilibrium
        history[7, -1, 5] = 1.  # inverted
        actual, velocity = model(history)
        scales = torch.tensor([cfg.control.action_scale[n] for n in names])
        legs = [j for j, n in enumerate(names) if not n.endswith('_foot_joint')]
        wheels = [j for j, n in enumerate(names) if n.endswith('_foot_joint')]
        ref = history[:, 0, 37:53]
        torch.testing.assert_close(actual[0, legs], ref[0, legs] - .65*.01)
        torch.testing.assert_close((ref[1, legs] - actual[1, legs])*scales[legs],
                                   torch.full((len(legs),), .65*.015))
        torch.testing.assert_close(actual[2:], ref[2:])
        torch.testing.assert_close(actual[:, wheels], ref[:, wheels])
        torch.testing.assert_close(velocity, history[:, 0, :3])

    def test_body_world_and_spin_invariant_axles(self):
        base = Rotation.from_euler("xyz", [.12, -.18, -.3])
        q = torch.tensor(base.as_quat()[[3, 0, 1, 2]])
        velocity = torch.tensor([.7, .1, 0.], dtype=torch.float64)
        world = rotate_wxyz(q, velocity)
        np.testing.assert_allclose(world.numpy(), base.apply(velocity.numpy()))
        self.assertLess(float(world[1]), 0)  # positive body vy can coexist with negative world vy
        axis = torch.tensor([[0., 1., 0.]], dtype=torch.float64)
        expected = Rotation.from_euler("xyz", [.2, 0, -.1])
        results = []
        for spin in (0., 1.7, -2.8):
            wheel = base * expected * Rotation.from_rotvec([0, spin, 0])
            wq = torch.tensor(wheel.as_quat()[[3, 0, 1, 2]])[None]
            results.append(wheel_axles_body(q, wq, axis).numpy())
        for result in results:
            np.testing.assert_allclose(result, expected.apply(axis.numpy()), atol=1e-12)

    def test_swing_events_separate_unloading_and_boundaries(self):
        loads = np.array([0, 0, 12, 5, 8, 9, 12, 5, 12, 5, 0.])
        height = np.array([.03, .02, 0, .01, .04, .03, 0, .001, 0, .03, .04])
        position = np.zeros((len(loads), 3))
        position[:, 0] = np.arange(len(loads)) * .01
        events = swing_events(loads, height, position, .02)
        self.assertEqual([e["completed"] for e in events], [False, True, True, False])
        self.assertEqual([e["geometric_lift"] for e in events], [True, True, False, True])
        self.assertAlmostEqual(events[1]["duration_s"], .06)
        self.assertAlmostEqual(events[1]["horizontal_displacement_body_m"], .04)
        self.assertEqual(events[1]["peak_clearance_m"], .04)
        data = np.tile([.5, .2, .03, .01, -.02, .4], (50, 1))
        stats = velocity_window_metrics(data, [.5, .1, .4])
        np.testing.assert_allclose(stats["rmse_vx_vy_yaw"], [0, .1, 0], atol=1e-12)
        self.assertEqual(len(stats["std_six_axes"]), 6)

    def test_unphased_steps_require_continuous_geometric_unload_and_recontact(self):
        from robot_gym.envs.go2w.evaluation.recovery import physical_steps
        n = 14
        load = np.full((n, 4), 12.)
        load[2:4, 0] = 4.       # Posture step; reload above 8 N.
        load[4, 0] = 9.
        load[6:9, 1] = 4.       # Catch while a prescribed swing is absent.
        load[2:5, 2] = [4, 7, 4]   # Two isolated low samples.
        load[7:10, 2] = [4, 4, 7]  # 8 mm reached only after unloading.
        load[:2, 3] = 2.
        load[-2:, 3] = 2.       # Left/right censored.
        clearance = np.full_like(load, .012)
        clearance[7:9, 2] = .003
        data = dict(wheel_normal_force=load, wheel_clearance=clearance,
                    wheel_center_body=np.zeros((n, 4, 3)), commands=np.zeros((n, 3)),
                    posture_correction=np.arange(n) == 3, balance_catch=np.arange(n) == 7)
        events = physical_steps(data, .02)
        steps = [e for e in events if e['step']]
        self.assertEqual([(e['wheel'], e['posture'], e['catch'], e['zero_command']) for e in steps],
                         [('FL', True, False, True), ('FR', False, True, True)])
        self.assertEqual(steps[0]['recontact_n'], 9.)
        self.assertEqual([e['wheel'] for e in events if e['censored']], ['RR', 'RR'])

    def test_corrective_landing_requires_existing_offset_and_sustained_same_hip_gain(self):
        from robot_gym.envs.go2w.evaluation.recovery import corrective_landings, physical_steps
        n = 20
        dt = .02
        data = dict(commands=np.zeros((n, 3)), wheel_normal_force=np.full((n, 4), 12.),
                    wheel_clearance=np.zeros((n, 4)), wheel_center_body=np.zeros((n, 4, 3)),
                    posture_correction=np.zeros(n), balance_catch=np.zeros(n), base_pos=np.zeros((n, 3)))
        data['wheel_normal_force'][4:7, 1] = 2.
        data['wheel_clearance'][4:7, 1] = .024
        data['base_pos'][4:, 0] = .03
        data['base_pos'][6:, 1] = .04
        initial = np.array([0., -.12, 0., 0.])
        error = np.zeros((n, 4))
        error[3:7, 1] = -.16
        error[7:, 1] = -.07
        error[17, 1] = -.10  # Last sample of the 200 ms follow-up.

        def result(stop=n):
            trajectory = {key: value[:stop] for key, value in data.items()}
            steps = [e for e in physical_steps(trajectory, dt) if e['step']]
            return corrective_landings(steps, trajectory, error[:stop], initial, dt)

        stats = result()
        self.assertEqual((stats['count'], stats['assessed'], stats['incomplete_followups']), (1, 1, 0))
        landing, = stats['events']
        self.assertEqual(landing['wheel'], 'FR')
        self.assertAlmostEqual(landing['apex_m'], .024)
        self.assertAlmostEqual(landing['base_path_m'], .07)
        self.assertAlmostEqual(landing['sustained_hip_error_reduction_rad'], .02)
        self.assertEqual(result(17)['incomplete_followups'], 1)  # Fall or end before follow-up.

        initial[1] = .01  # The policy created this offset after reset.
        self.assertEqual(result()['assessed'], 0)
        data['commands'][:2, 1] = .25
        error[1, 1] = -.14  # The last moving state is now the physical stand-entry pose.
        self.assertAlmostEqual(result()['events'][0]['sustained_hip_error_reduction_rad'], .04)
        error[3, 1] = -.11  # The landing improved only 0.01 rad versus pre-lift.
        self.assertEqual(result()['count'], 0)
        error[3, 1] = -.16
        error[17, 1] = -.135  # Immediate improvement did not persist.
        self.assertEqual(result()['count'], 0)
        data['commands'][17, 1] = -.25
        self.assertEqual(result()['incomplete_followups'], 1)
        data['commands'][4, 1] = .25  # The swing started while moving.
        self.assertEqual(result()['incomplete_followups'], 0)
        self.assertEqual(result()['assessed'], 0)

        data['commands'][:] = 0.
        data['commands'][:4, 1] = .25  # Already unloading on the first zero tick.
        error[17, 1] = -.10
        self.assertEqual(result()['assessed'], 0)
        data['commands'][3, 1] = 0.
        error[2, 1] = -.15
        data['wheel_normal_force'][3, 1] = 7.  # Previous stance came only from motion.
        self.assertEqual(result()['assessed'], 0)
        data['wheel_normal_force'][3, 1] = 12.
        self.assertEqual(result()['count'], 1)

    def test_sustained_stand_requires_motion_posture_and_balance_to_settle(self):
        from robot_gym.envs.go2w.evaluation.recovery import outside_stand_limits, stand_outcome
        n = 30
        speed = np.zeros((n, 3))
        rates = np.zeros((n, 3))
        rpy = np.zeros((n, 3))
        rpy[:, 1] = np.deg2rad(4)
        hip = np.zeros((n, 4))
        normal_z = np.ones(n)
        def result(censored=False):
            return stand_outcome(speed, rates[:, 2], outside_stand_limits(rates, rpy, hip, normal_z), .02, censored)
        self.assertTrue(result()['settled_at_end'])
        hip[-13, 0] = .08
        self.assertFalse(result()['settled_at_end'])
        hip[-13, 0] = 0.
        rates[-14, 0] = .4
        self.assertAlmostEqual(result()['sustained_settle_after_s'], .36)
        self.assertFalse(result(censored=True)['settled_at_end'])
        speed[-1, 0] = .03
        self.assertFalse(result()['settled_at_end'])

    def test_direct_roll_scores_new_loaded_steps_and_tracks_the_entry_heading(self):
        from robot_gym.envs.go2w.evaluation.recovery import corrective_landings, physical_steps, rolling_outcome
        n = 30
        use = np.arange(n) >= 5
        commands = np.tile([0., .25, 0.], (n, 1))
        commands[use] = [.6, 0., 0.]
        d = dict(commands=commands, base_lin_vel=commands.copy(), base_ang_vel=np.zeros((n, 3)),
                 base_pos=np.zeros((n, 3)), rpy=np.tile([0., 0., np.pi/2], (n, 1)),
                 wheel_normal_force=np.full((n, 4), 20.), wheel_clearance=np.zeros((n, 4)),
                 wheel_center_body=np.zeros((n, 4, 3)), wheel_contact_lateral_speed=np.zeros((n, 4)),
                 posture_correction=np.zeros(n), balance_catch=np.zeros(n), clock_amplitude=np.zeros(n))
        d['base_pos'][use, 1] = .012*np.arange(1, use.sum() + 1)
        d['clock_amplitude'][5:10] = .7
        hip = np.full((n, 4), -.12)
        for wheel, first in [(0, 3), (1, 8)]:
            d['wheel_normal_force'][first:first + 4, wheel] = 2.
            d['wheel_clearance'][first:first + 4, wheel] = .026
            hip[first + 4:, wheel] = -.05
        steps = [e for e in physical_steps(d, .02) if e['step']]
        stats = corrective_landings(steps, d, hip, hip[0], .02, eligible=use)
        self.assertEqual([e['wheel'] for e in stats['events']], ['FR'])  # FL already lifted before switch.
        self.assertAlmostEqual(stats['events'][0]['sustained_hip_error_reduction_rad'], .07)
        stats = rolling_outcome(d, use, hip, steps[1:], .02, False)
        self.assertAlmostEqual(stats['clock_stays_off_after_s'], .1)
        self.assertAlmostEqual(stats['longitudinal_travel_m'], .3)
        self.assertAlmostEqual(stats['max_cross_track_m'], 0.)
        np.testing.assert_array_equal(stats['final_tracking_rmse_vx_vy_yaw'], [0., 0., 0.])
        d['clock_amplitude'][-1] = .4
        self.assertIsNone(rolling_outcome(d, use, hip, steps[1:], .02, False)['clock_stays_off_after_s'])

    def test_explicit_recovery_contact_fixture_retains_saved_contract(self):
        from robot_gym.envs.go2w.evaluation.recovery import configure_screen
        cfg = SimpleNamespace(config_version=6, phase_observation_mode='command_demand',
                              sim=SimpleNamespace(friction_cone='pyramidal'), terrain=SimpleNamespace(),
                              env=SimpleNamespace())
        configure_screen(cfg, SimpleNamespace(num_envs=None, screen_physics='saved', screen_actuation='saved'))
        self.assertEqual(cfg.sim.friction_cone, 'pyramidal')
        self.assertFalse(hasattr(cfg.sim, 'impratio'))
        configure_screen(cfg, SimpleNamespace(num_envs=None, screen_physics='current', screen_actuation='saved'))
        self.assertEqual((cfg.sim.friction_cone, cfg.sim.impratio), ('elliptic', 100.))
        self.assertEqual((cfg.config_version, cfg.phase_observation_mode), (6, 'command_demand'))

    def test_actuation_window_separates_holding_torque_and_alternating_targets(self):
        from robot_gym.envs.go2w.evaluation.recovery import actuator_window
        target = np.array([-.01, .01, -.01, .01])[:, None]
        torque = np.array([[5., -2.], [5., 2.], [5., -2.], [5., 2.]])
        a = actuator_window(target, np.zeros_like(target), torque, .02)
        np.testing.assert_allclose(a['leg_target_slew_rms_rad_s'], [1.])
        np.testing.assert_allclose(a['leg_target_second_difference_rms_rad'], [.04])
        np.testing.assert_allclose(a['hip_rms_nm'], [5., 2.])
        np.testing.assert_allclose(a['hip_ripple_rms_nm'], [0., 2.])
        a = actuator_window(target[:1], target[:1], torque[:1], .02)
        self.assertIsNone(a['leg_target_slew_rms_rad_s'])
        self.assertIsNone(a['leg_target_second_difference_rms_rad'])

    def test_effort_meter_integrates_positive_work_and_substep_torque_squares(self):
        from robot_gym.envs.go2w.evaluation.recovery import EffortMeter
        force = torch.tensor([[2., -2., 4., 1.]])
        velocity = torch.tensor([[1., 1., 0., 0.]])
        env = SimpleNamespace(
            joint_names=["FL_" + j + "_joint" for j in ("hip", "thigh", "calf", "foot")],
            dof_vel=torch.zeros_like(force), joint_dof_idx=list(range(4)),
            cfg=SimpleNamespace(control=SimpleNamespace(decimation=4), sim=SimpleNamespace(dt=.005)),
            robot=SimpleNamespace(get_dofs_control_force=lambda _: force, get_dofs_velocity=lambda _: velocity))
        meter = EffortMeter(env)
        meter.begin_step(None)
        for _ in range(4):
            meter.before_substep()
            meter.after_substep()
        # First substep has half the positive hip speed. Braking cannot cancel positive work.
        self.assertAlmostEqual(meter.capture()["positive_work_j"].item(), .035)
        self.assertAlmostEqual(meter.capture()["leg_load_nm2"].item(), 6.)

    def test_recovery_screen_counts_cross_segment_steps_and_censors_a_fall(self):
        from robot_gym.envs.go2w.evaluation.recovery import case_metrics
        n = 40
        data = {key: np.zeros((n, 1, width)) for key, width in (
            ('wheel_normal_force', 4), ('wheel_clearance', 4), ('wheel_contact_lateral_speed', 4),
            ('commands', 3), ('desired_swing', 4), ('base_lin_vel', 3), ('base_ang_vel', 3),
            ('base_pos', 3), ('rpy', 3), ('dof_pos', 16), ('dof_vel', 16),
            ('applied_actions', 16), ('raw_actions', 16), ('torques', 16))}
        data.update({key: np.zeros((n, 1)) for key in ('valid', 'phase', 'posture_correction',
                    'balance_catch', 'recovering', 'failure', 'fallen', 'nonfinite', 'base_clearance')})
        data['valid'][:] = 1
        data['ground_normal_z'] = np.ones((n, 1))
        data['clock_amplitude'] = np.zeros((n, 1))
        data['phase'][10:20] = 1
        data['phase'][20:] = 2
        data['wheel_center_body'] = np.zeros((n, 1, 4, 3))
        data['wheel_normal_force'][:] = 30.
        data['wheel_normal_force'][8:11, 0, 0] = 0.
        data['wheel_clearance'][8:11, 0, 0] = .009
        data['dof_pos'][7:11, 0, 0] = .14
        data['desired_swing'][1:4, 0, 2] = .5     # A genuine zero-command correction request.
        data['dof_pos'][11, 0, 0] = .04
        data['rpy'][:, 0, 0] = np.deg2rad(4)
        data['rpy'][:, 0, 2] = np.pi/2
        data['wheel_contact_lateral_speed'][7, 0, 0] = .06
        data['wheel_contact_lateral_speed'][8:11, 0, 0] = 1.   # Unloaded wheel.
        data['dof_pos'][:10, 0, 4] = -.10
        data['wheel_contact_lateral_speed'][:10, 0, 1] = .02
        data['commands'][12:20, 0, 1] = .25
        data['desired_swing'][13:16, 0, :2] = 1.
        data['wheel_normal_force'][14, 0, 1] = 0.             # Brief lift, no completed step.
        data['wheel_clearance'][14, 0, 1] = .04
        data['posture_correction'][8:11] = data['recovering'][8:11] = 1
        data['wheel_normal_force'][-4:-1, 0, 1] = 0.
        data['wheel_clearance'][-4:-1, 0, 1] = .009
        data['failure'][-1] = data['fallen'][-1] = 1
        limits = dict(hip_exit_rad=.06, tilt_exit_rad=.13, rate_exit_rad_s=.35)
        env = SimpleNamespace(hip_indices=[0, 4, 8, 12], wheel_action_indices=[3, 7, 11, 15],
                              leg_action_indices=[i for i in range(16) if i % 4 != 3],
                              default_dof_pos=torch.zeros(1, 16), action_scale=torch.ones(1, 16), dt=.02,
                              cfg=SimpleNamespace(rewards=SimpleNamespace(recovery=limits), normalization=SimpleNamespace(clip_actions=1.)))
        env.action_limits = torch.tensor([2.5, 3., 2., 20./6.] * 4)
        data["raw_actions"][:, 0, 3] = 2.
        data["raw_actions"][1, 0, 3] = 20./6.
        result = case_metrics(data, env, 0, dict(q=np.zeros((1, 16)), pos=np.zeros((1, 3))))
        self.assertAlmostEqual(result["takeover"]["any_wheel_clipped_fraction"], .1)
        self.assertEqual(result['takeover']['completed_zero_command_steps'], 1)
        self.assertEqual(result['takeover']['posture_correction_steps'], 1)
        self.assertEqual(result['takeover']['missed_swing_windows'], 1)
        self.assertEqual(result['takeover']['zero_steps_with_hip_offset'], 1)
        self.assertAlmostEqual(result['takeover']['median_step_hip_error_reduction_rad'], .10)
        self.assertEqual(result['takeover']['corrective_landings']['assessed'], 0)
        self.assertAlmostEqual(result['takeover']['offset_hip_loaded_scrub_rms_m_s'],
                               np.sqrt((.06**2 + 10 * .02**2) / 11))
        self.assertAlmostEqual(result['takeover']['final_base_tilt_rms_deg'], 4.)
        self.assertAlmostEqual(result['takeover']['final_hip_mirror_rms_rad'],
                               np.sqrt((7 * .10**2 + 3 * .04**2) / 20))
        np.testing.assert_allclose(result['takeover']['hip_error_reduction_by_load_rad']['loaded'],
                                   [-.14, -.1, 0., 0.])
        self.assertEqual(result['command']['completed_steps'], 0)
        self.assertEqual(result['command']['missed_swing_windows'], 2)
        self.assertEqual(result['command']['swing_windows'], 2)
        self.assertAlmostEqual(result['command']['median_swing_window_apex_m'], .02)
        self.assertEqual(result['release']['censored_unloads'], 1)
        self.assertEqual(result['release']['completed_steps'], 0)
        self.assertTrue(result['stand_outcome']['censored'])
        self.assertFalse(result['stand_outcome']['settled_at_end'])

        data['commands'][11, 0, 1] = .25  # Command changed exactly at recontact.
        env.action_limits = torch.tensor([2.5, 3., 2., 20./6.] * 4)
        data["raw_actions"][:, 0, 3] = 2.
        data["raw_actions"][1, 0, 3] = 20./6.
        result = case_metrics(data, env, 0, dict(q=np.zeros((1, 16)), pos=np.zeros((1, 3))))
        self.assertAlmostEqual(result["takeover"]["any_wheel_clipped_fraction"], .1)
        self.assertEqual(result['takeover']['completed_steps'], 1)
        self.assertEqual(result['takeover']['completed_zero_command_steps'], 0)
        self.assertIsNone(result['takeover']['median_step_hip_error_reduction_rad'])

        data['failure'][-1] = data['fallen'][-1] = 0
        data['dof_pos'][20:, 0, 0] = .08
        data['recovering'][20:] = True  # Task-specific training latch must not affect the fixed screen.
        env.action_limits = torch.tensor([2.5, 3., 2., 20./6.] * 4)
        data["raw_actions"][:, 0, 3] = 2.
        data["raw_actions"][1, 0, 3] = 20./6.
        result = case_metrics(data, env, 0, dict(q=np.zeros((1, 16)), pos=np.zeros((1, 3))))
        self.assertAlmostEqual(result["takeover"]["any_wheel_clipped_fraction"], .1)
        self.assertFalse(result['stand_outcome']['settled_at_end'])
        data['ground_normal_z'][20:] = np.cos(np.deg2rad(4))
        env.action_limits = torch.tensor([2.5, 3., 2., 20./6.] * 4)
        data["raw_actions"][:, 0, 3] = 2.
        data["raw_actions"][1, 0, 3] = 20./6.
        result = case_metrics(data, env, 0, dict(q=np.zeros((1, 16)), pos=np.zeros((1, 3))))
        self.assertAlmostEqual(result["takeover"]["any_wheel_clipped_fraction"], .1)
        self.assertTrue(result['stand_outcome']['settled_at_end'])
        self.assertAlmostEqual(result['release']['final_hip_error_rad'][0], .08)

        data['commands'][20:, 0, 0] = -.3
        result = case_metrics(data, env, 0, dict(q=np.zeros((1, 16)), pos=np.zeros((1, 3))), rolling=True)
        self.assertNotIn('stand_outcome', result)
        self.assertNotIn('settled_at_end', result['transition'])
        self.assertNotIn('completed_zero_command_steps', result['transition'])
        self.assertAlmostEqual(result['transition']['final_tracking_rmse_vx_vy_yaw'][0], .3)

    def test_lateral_windows_displacement_clearance_and_contact_transitions(self):
        data = np.zeros((150, 2, 19))
        data[:50, 0, 4], data[50:100, 0, 4], data[100:, 0, 4] = 0.2, 0.04, 0.001
        data[:, 0, 17] = np.linspace(10.001, 10.25, 150)
        data[:, 1, 4] = 100  # fallen replicas must not pollute metrics
        data[75, 1, 9] = 1
        detail = {
            "foot_contacts": np.ones((150, 2, 4), dtype=bool),
            "wheel_clearance": np.zeros((150, 2, 4)),
        }
        detail["foot_contacts"][20:30, 0, 0] = False
        detail["foot_contacts"][60:70, 0, 0] = False
        detail["wheel_clearance"][20:30, 0, 0] = 0.02
        detail["wheel_clearance"][60:70, 0, 0] = 0.04
        result = lateral_metrics(data, detail, 0.02, np.array([10.0, 20.0]))
        np.testing.assert_allclose(
            list(result["mean_vy_m_s"].values()), [0.2, 0.04, 0.001]
        )
        self.assertEqual(
            result["window_duration_s"],
            dict.fromkeys(["first_second", "second_second", "final_second"], 1.0),
        )
        self.assertEqual(result["total_lateral_displacement_world_y_m"], 0.25)
        self.assertEqual(result["displacement_start_s"], 0)
        self.assertEqual(result["unloaded_wheel_samples"], 20)
        np.testing.assert_allclose(
            list(result["unloaded_wheel_clearance_m"].values()),
            [0.03, 0.04, 0.04],
        )
        self.assertEqual(
            result["wheel_contact_transition_count_mean_per_environment"], [4, 0, 0, 0]
        )
        self.assertNotIn("airborne_wheel_clearance_above_nominal_m", result)
        detail["wheel_link_height"] = detail["wheel_clearance"] + .10
        older = lateral_metrics(data, detail, .02, legacy_contact_height=.09)
        self.assertAlmostEqual(older["airborne_wheel_clearance_above_nominal_m"]["mean"], .04)
        self.assertAlmostEqual(older["unloaded_wheel_clearance_m"]["mean"], .03)
        detail["foot_contacts"][:] = True
        result = lateral_metrics(data, detail, 0.02)
        self.assertIsNone(result["unloaded_wheel_clearance_m"])
        self.assertEqual(result["displacement_start_s"], 0.02)
        self.assertAlmostEqual(result["total_lateral_displacement_world_y_m"], 0.249)
        data[10, 0, 9] = 1
        result = lateral_metrics(data, detail, 0.02)
        self.assertIsNone(result["total_lateral_displacement_world_y_m"])
        self.assertTrue(all(v is None for v in result["mean_vy_m_s"].values()))

    def test_mirror_pairs_and_pose_recovery_cases(self):
        commands = {name: (before, after) for name, before, after, _ in cases()}
        self.assertEqual(len(commands), 31)
        tests = {}
        for minus, plus in MIRROR_PAIRS:
            np.testing.assert_allclose(
                commands[minus][1], np.asarray(commands[plus][1]) * [1, -1, -1]
            )
            tests[minus] = {
                "diagnostics": {"final_window": {"mean_velocity": [0.5, -0.2, -0.8]}}
            }
            tests[plus] = {
                "diagnostics": {"final_window": {"mean_velocity": [0.6, 0.3, 1.0]}}
            }
        summary = mirror_pair_summary(tests)
        self.assertEqual(len(summary), 7)
        for pair in summary.values():
            np.testing.assert_allclose(
                list(pair["absolute_mirror_mismatch"].values()), [0.1, 0.1, 0.2]
            )
        tests["yaw_0.4"]["diagnostics"]["final_window"] = None
        self.assertIsNone(
            mirror_pair_summary(tests)["yaw_-0.4 / yaw_0.4"]["absolute_mirror_mismatch"]
        )
        for name in POSE_RECOVERY_CASES:
            self.assertEqual(commands[name][1], (0, 0, 0))
        self.assertEqual(commands["yaw_to_stop"][0], (0, 0, 1.0))
        self.assertEqual(commands["lateral_positive_to_stop"][0], (0, 0.25, 0))
        self.assertEqual(commands["lateral_negative_to_stop"][0], (0, -0.25, 0))

    def test_pose_recovery_requires_leg_and_hip_settling_and_valid_reference(self):
        data = np.zeros((100, 4, 19))
        detail = {"leg_position_error": np.full((100, 4, 12), 0.1)}
        detail["leg_position_error"][50:60, 0] = 0.3
        detail["leg_position_error"][60:70, 0, [0, 3, 6, 9]] = 0.2
        detail["leg_position_error"][95:, 1] = 0.3  # returns outside: not recovered
        data[60, 2, 9] = 1  # reset must not produce spurious recovery
        reference = {
            "survivors": np.array([True, True, True, False]),
            "leg_rms": np.full(4, 0.1),
            "hip_rms": np.full(4, 0.1),
        }
        result = pose_recovery_metrics(data, detail, reference, [0, 3, 6, 9], 0.02, 50)
        self.assertEqual(result["eligible_environments"], 2)
        self.assertEqual(result["time_s_per_environment"], [0.42, None, None, None])
        self.assertEqual(result["recovered_fraction"], 0.5)
        detail["leg_position_error"][50:95, 0] = 0.3
        result = pose_recovery_metrics(data, detail, reference, [0, 3, 6, 9], 0.02, 50)
        self.assertIsNone(result["time_s_per_environment"][0])  # <0.25 s at end

    def test_diagnostics_windows_contacts_and_failed_episodes(self):
        data = np.zeros((100, 2, 19))
        data[:, :, 8] = 0.415
        data[50:75, 0, 3] = 0.5
        data[75:, 0, 3] = 1.0
        data[50:, 0, 15] = 4.0
        data[:, 1, 3] = 100.0
        data[60, 1, 9] = 1.0
        detail = {
            "leg_position_error": np.full((100, 2, 12), 0.1),
            "foot_contacts": np.ones((100, 2, 4), dtype=bool),
            "wheel_velocities": np.tile([1.0, 3.0, 1.0, 3.0], (100, 2, 1)),
            "wheel_actions": np.tile([0.1, 0.3, 0.1, 0.3], (100, 2, 1)),
            "foot_positions_body": np.zeros((100, 2, 4, 3)),
        }
        detail["foot_contacts"][50:75, 0, 0] = False
        detail["leg_position_error"][:, :, [0, 3, 6, 9]] = 0.2
        detail["foot_positions_body"][:, :, :, 1] = [0.2, -0.2, 0.2, -0.2]
        result = diagnostic_metrics(
            data, detail, np.array([1.0, 0.0, 0.0]), 0.02, 50, 0.415, [0, 3, 6, 9]
        )
        self.assertEqual(result["surviving_environments"], 1)
        self.assertAlmostEqual(result["final_window"]["mean_velocity"][0], 0.75)
        self.assertAlmostEqual(
            result["final_window"]["velocity_rmse"][0], np.sqrt(0.125)
        )
        self.assertAlmostEqual(result["final_window"]["mean_base_height_error"], 0.0)
        post = result["post_transition"]
        self.assertAlmostEqual(post["leg_position_error_rms"], np.sqrt(0.02))
        self.assertAlmostEqual(post["hip_abduction_error_rms"], 0.2)
        self.assertAlmostEqual(post["hip_abduction_error_max_abs"], 0.2)
        self.assertEqual(post["simultaneous_contacts_count"]["3"], 25)
        self.assertEqual(post["simultaneous_contacts_fraction"]["4"], 0.5)
        self.assertEqual(post["wheel_contact_fraction"], [0.5, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(post["stance_width_mean"], 0.4)
        self.assertEqual(post["right_minus_left_wheel_speed"], 2.0)
        self.assertEqual(post["leg_velocity_rms"], 2.0)
        data[60, 0, 9] = 1.0
        failed = diagnostic_metrics(
            data, detail, np.zeros(3), 0.02, 50, 0.415, [0, 3, 6, 9]
        )
        self.assertIsNone(failed["final_window"])
        self.assertIsNone(failed["post_transition"])

    def test_normalization_and_bounds_survive_script_export(self):
        torch.manual_seed(2)
        observations = TensorDict({"policy": torch.randn(64, 56) + 3}, batch_size=[64])
        actor = MLPModel(
            observations,
            {"actor": ["policy"]},
            "actor",
            16,
            hidden_dims=[32, 16],
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.55,
                "std_type": "log",
                "std_range": [0.05, 0.8],
            },
        )
        actor.obs_normalizer.update(observations["policy"])
        actor.eval()
        exported = torch.jit.script(BoundedPolicy(actor.as_jit(), 100.0, 1.0))
        with torch.no_grad():
            expected = actor(observations).clamp(-1, 1)
            actual = exported(observations["policy"])
        torch.testing.assert_close(actual, expected)
        self.assertTrue((actual.abs() <= 1).all())
        self.assertGreater(actor.obs_normalizer.count, 0)

    def test_first_order_response_measurement(self):
        dt = 0.02
        t = np.arange(1, 201) * dt
        velocity = np.zeros((200, 3))
        velocity[:, 0] = 1 - np.exp(-t / 0.3)
        result = response_metrics(velocity, np.array([1.0, 0.0, 0.0]), dt, np.zeros(3))[
            "vx"
        ]
        self.assertAlmostEqual(result["response_63_percent_s"], 0.3, delta=dt)
        self.assertAlmostEqual(result["rise_time_10_90_s"], 0.3 * np.log(9), delta=dt)
        self.assertEqual(result["overshoot"], 0)


if __name__ == "__main__":
    unittest.main()
