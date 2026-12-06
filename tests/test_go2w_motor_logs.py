"""Offline motor telemetry and ROS bag reader checks."""

import unittest
from types import SimpleNamespace

import numpy as np


class MotorLogTests(unittest.TestCase):
    def test_motor_log_uses_unitree_order_causal_commands_and_time_weighted_effort(self):
        from robot_gym.scripts.analyze_go2w_motors import summarize
        times = np.array([0., .02, .03, .04, .08])
        shape = (len(times), 16)
        trace = dict(s=times, q=np.zeros(shape), dq=np.zeros(shape), temperature=np.full(shape, 40.),
                     tau_est=np.zeros(shape), command_s=np.array([.01, .039, .05]),
                     c_q=np.zeros((3, 16)), c_kp=np.full((3, 16), 25.), c_kd=np.full((3, 16), .8))
        trace['tau_est'][:, 9] = [4., 4., 4., -4., 0.]
        trace['c_q'][0, 9] = .02
        trace['c_kp'][:, 6] = 0.
        trace['c_q'][:, 6] = 2.146e9
        a = summarize(trace, 0., .08)
        self.assertEqual(a['command_grid_samples'], 4)
        rl = a['legs']['RL_hip']
        self.assertAlmostEqual(rl['tau_est_mean_nm'], 0.)
        self.assertAlmostEqual(rl['tau_est_rms_nm'], 4.)
        self.assertAlmostEqual(rl['tau_est_ripple_rms_nm'], 4.)
        self.assertAlmostEqual(rl['first_paired_sample_s'], .02)
        self.assertAlmostEqual(rl['first_target_minus_q_rad'], .02)
        self.assertIsNone(a['legs']['RR_hip']['first_target_minus_q_rad'])
        self.assertAlmostEqual(rl['q_error_rms_rad'], .01)
        self.assertAlmostEqual(rl['target_slew_rms_rad_s'], 1. / np.sqrt(3.))
        self.assertIsNone(a['legs']['RR_hip']['target_slew_rms_rad_s'])
        del trace['command_s']
        self.assertNotIn('q_error_rms_rad', summarize(trace, 0., .08)['legs']['RL_hip'])

    def test_encoder_rate_uses_measured_positions_and_skips_missing_intervals(self):
        from robot_gym.scripts.analyze_go2w_motors import summarize
        times = np.array([0., .013, .023, .04, .12, .14])
        pos = np.repeat((times * .3)[:, None], 12, axis=1)
        pos[4:] += 1.  # Unobserved change in a recording gap.
        trace = dict(s=times, q=pos, dq=np.ones_like(pos), temperature=pos*0, tau_est=pos*0)
        result = summarize(trace, 0., 1.)
        self.assertEqual(result["encoder_rate_pairs_50hz"], 3)
        self.assertAlmostEqual(result["legs"]["RL_hip"]["encoder_rate_50hz_rms_rad_s"], .3)
        self.assertAlmostEqual(result["legs"]["RL_hip"]["dq_rms_rad_s"], 1.)

    def test_bag_reader_preserves_previous_command_and_recorder_origin(self):
        import sys
        from pathlib import Path
        from unittest.mock import Mock, patch
        from robot_gym.scripts.analyze_go2w_motors import read_bag

        motors = [SimpleNamespace(q=i/100, dq=i, tau_est=-i, temperature=40+i, kp=25., kd=.8)
                  for i in range(20)]
        state = SimpleNamespace(motor_state=motors)
        cmd = SimpleNamespace(motor_cmd=motors)
        messages = [('camera', None, 1000000000), ('lc', cmd, 1005000000),
                    ('ls', state, 1010000000), ('ls', state, 1030000000), ('ls', state, 1200000000)]
        reader = Mock()
        reader.has_next.return_value = True  # A message after the end terminates the read.
        reader.read_next.side_effect = messages
        reader.get_all_topics_and_types.return_value = [
            SimpleNamespace(name='lc', type='unitree_go/msg/LowCmd'),
            SimpleNamespace(name='ls', type='unitree_go/msg/LowState')]
        rosbag = Mock()
        rosbag.SequentialReader.return_value = reader
        modules = {'rosbag2_py': rosbag,
                   'rclpy.serialization': SimpleNamespace(deserialize_message=lambda raw, cls: raw),
                   'rosidl_runtime_py.utilities': SimpleNamespace(get_message=lambda kind: kind)}
        with patch.dict(sys.modules, modules):
            data = read_bag(Path('trial.mcap'), None, None, .009, .04)
        reader.seek.assert_called_once_with(1000000000)
        np.testing.assert_allclose(data['s'], [.01, .03])
        np.testing.assert_allclose(data['command_s'], [.005])
        np.testing.assert_array_equal(data['tau_est'][:, 9], [-9., -9.])
        self.assertEqual(data['c_q'].shape, (1, 12))
