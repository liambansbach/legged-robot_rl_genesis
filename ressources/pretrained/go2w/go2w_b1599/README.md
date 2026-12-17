# Go2-W B1599

B1599 is a simulation candidate for indoor driving, stopping and recovery. The actor and velocity estimator learned together from scratch. The [checkpoint](checkpoint/model_1599.pt) and [resolved configuration](checkpoint/config.yaml) support Genesis replay and full training resume. The [combined ONNX model](policy.onnx) supports cross-simulator tests.

**Simulation only.** B1599 passed the nominal estimator comparison. Under sensor stress it exceeded the stopping-distance tolerance in five of eight cases. It also fell in two extreme command combinations outside the trained envelope. Hardware behavior and motor temperatures remain unverified.

## Replay and check

From the repository root, follow the [installation instructions](../../../../README.md#install). Set the absolute path once. In PowerShell use `$run = (Resolve-Path 'ressources/pretrained/go2w/go2w_b1599').Path`. In Bash use the first line below.

```sh
run="$PWD/ressources/pretrained/go2w/go2w_b1599"
python -m robot_gym.scripts.play --task go2w --load_run "$run/checkpoint" --checkpoint 1599 --device cpu --terrain plane --num_envs 1 --manual_control --velocity_source estimated
```

The camera is free by default. Focus the keyboard window to drive. See the [replay guide](../../../../README.md#replay-a-published-policy) for the controls.

For an offline check, copy this directory intact. The [checker](check_sim2sim.py) needs NumPy and ONNX Runtime. It verifies the hashes of the checkpoint, training configuration, ONNX model and simulated test inputs, then compares both outputs on 5,600 histories. This check runs without Genesis, ROS or a robot connection.

```sh
python "$run/check_sim2sim.py"
```

To test an adapter, process each row of `histories` in [parity_samples.npz](parity_samples.npz) independently. Each row is a complete input window. Save two arrays of shape (5600, 16) in contract order, `issued_actions` for dimensionless feedback and `targets` for the final joint targets after mapping back by name. Run `python "$run/check_sim2sim.py" --adapter outputs.npz`. Verify sensor timing, joint mapping, startup, gait clock and closed-loop behavior separately.

## Interface v4

- The [contract](contract.json) specifies input, output, joint order and per-joint bounds. Feed `history` as float32 [batch, 5, 55], oldest first, at 50 Hz. Repeat the first frame at reset. Use raw joint speeds. The graph returns `clipped_actions` and `velocity_m_s`.
- Feed the issued dimensionless action back into the next frame. **Do not reclip to ±1.** That would alter at least one output in 5,160 of the 5,600 test windows. Apply `action_scale` once. Add reference angles only for leg position targets. Wheel targets are in rad/s.
- Use the repository's [history and command helpers](../../../../robot_gym/utils/deployment_history.py) for the rolling posture clock and the combined command envelope. Check the [loaded dynamics](runtime_dynamics.json), gains and [measured URDF](../../../robots/go2w/urdf/go2w_measured_ed8dc93.urdf) against the simulator.

## Training and results

[Training recipe](../../../../docs/go2w_training.md) · [Velocity estimation](../../../../docs/velocity_estimator.md)

Runs A and B started with seed 17, 4,096 environments, 32 policy steps per rollout, 1,600 PPO updates and 25,600 supervised estimator updates. The final index is 1599. B added a cost only for requests beyond actuator limits. On 18 matched simulations with evaluation seed 1729, the fraction of leg actions at their limits dropped from 13.67% for A1599 to 0.75% for B1599. The stand load index dropped from 58.02 to 23.27 Nm². This comparison uses one training seed.

The following means cover **36 simulated drives per controller** with no falls. Two recorded command sequences were replayed with three sensor profiles, drive delays of 0, 5 and 15 ms, and two evaluation seeds. Feedback and dynamics came from Genesis. The recordings are excluded, so these aggregates cannot be reproduced from the public fixtures alone. Controller 004 used a leg velocity filter weight of 0.25 and 1550 used 0.50. Both B checkpoints used zero.

| Metric | 004 | 1550 | B1200 | B1599 |
|---|---:|---:|---:|---:|
| Forward velocity MAE (mm/s) | 15.98 | 17.35 | 16.12 | 13.55 |
| Lateral velocity MAE (mm/s) | 14.48 | 14.72 | 15.84 | 14.29 |
| Yaw rate MAE (rad/s) | 0.03149 | 0.03358 | 0.03446 | 0.03134 |
| Positive mechanical work (J/m) | 101.07 | 89.70 | 59.87 | 67.23 |
| Stand load index (Nm²) | 36.83 | 24.73 | 24.42 | 23.45 |
| Residual motion at rest (mm/s) | 2.22 | 2.48 | 3.11 | 3.94 |
| Leg actions at limit | 6.59% | 5.62% | 0.72% | 0.75% |

Tracking and work cover nonzero commands, including transients. Stand windows start after 1.5 s of continuous zero command. B1599 improved forward tracking but rolled farther at rest than 1550 on all 36 drives. On the second set of 18 drives, the highest individual hip RMS torque during stops averaged 1.97 Nm for B1599 versus 0.67 Nm for 1550. The lower aggregate load does not establish lower temperatures or battery consumption.

Reproduce the two public simulation checks with fresh output directories.

```sh
python -m robot_gym.scripts.evaluate --task go2w --load_run "$run/checkpoint" --checkpoint 1599 --headless --device cpu --seed 1729 --eval_mode recovery_screen --screen_physics current --velocity_source estimated --output evaluation/b1599_recovery
python -m robot_gym.scripts.evaluate --task go2w --load_run "$run/checkpoint" --checkpoint 1599 --headless --device cpu --seed 1729 --estimator_screen --output evaluation/b1599_estimator
```

B1599 ended all 25 regular recovery cases in a stable stand, including slopes and pushes. The estimator comparison used the same actor with either estimated or simulated velocity. The stress condition combined observation noise, 20 ms delay, 40 ms sample holding and a 30 N push. The contract records the outcomes and the original export provenance. Its checkpoint and configuration paths are relative to this directory.
