# Adding a task and an optional velocity estimator

Register the robot and check its joint order before enabling an estimator. [Add a robot](../README.md#add-a-robot)

## Estimator inputs

Ordinary policies take body velocity from the simulator. An explicitly enabled estimator predicts body-frame base linear velocity in m/s from measured features and controller history. The critic, rewards and supervised target still use clean simulator state. Only Go2-W ships a trained estimator.

For the canonical layout, actor slots 0–2 are base linear velocity. The rest are body angular velocity, projected gravity, three command values, joint offsets, joint speeds and the previous issued clipped action. Feature sizes follow the task's joint and action dimensions. Dodo has 33 features per frame, Go2 has 45. Go2-W uses a specialized 55-feature frame with twelve leg positions, all wheel speeds and demand-conditioned phase. [Go2-W frame and actuator contract](../ressources/pretrained/go2w/go2w_locomotion/contract.json)

For a different layout, override `velocity_estimator_spec()`. Identify the three actor velocity slots, the ordered remaining actor slots, the live controller slots within that feature vector, physical scales, units and reference point. The two sets of actor indices must partition the actor vector. Keep clean critic inputs at the parent critic's width. If a task uses symmetry augmentation, supply the matching transformations for its measured history and supervised target. [Shared history and model](../robot_gym/utils/velocity_estimator.py)

Each policy boundary contributes one coherent measurement. Reset pads only affected rows with the first measured frame. Within a tick, a changed command refreshes the latest controller features. Delay and holding apply to sensors. History always contains the last *issued, clipped* action, including when actuation is delayed. The default MLP reads five frames, oldest first. Feature normalization lives in the estimator. The actor's existing normalizer runs once after velocity insertion.

## Initialize, resume and replay

Start from a full native checkpoint and its adjacent `config.yaml`. Warmup collects trajectories with the frozen parent actor and trains the estimator against simulator truth. For example, with `pretrained` set as in the [replay quickstart](../README.md#replay-a-published-policy):

```sh
python -m robot_gym.scripts.train --task dodo --resume --load_run "$pretrained/dodo/dodo_walking" --checkpoint 1499 --estimator_init --estimator_stage warmup --max_iterations 1 --num_envs 32 --logger tensorboard --headless
```

One collection exercises the software path. Policy quality requires learning and evaluation. Use the resulting run's full checkpoint for ordinary `--resume` or replay. Omit `--estimator_init` when resuming a pair. Explicit `--estimator_stage finetune` switches the actor to estimated inputs for PPO. Replay defaults to the saved estimator from the first tick. Select `--velocity_source truth` only for a diagnostic comparison. [Estimator PPO and saved state](../robot_gym/utils/estimator_ppo.py)

## Compare and export

Use `python -m robot_gym.scripts.evaluate --task TASK --estimator_screen --load_run RUN --checkpoint N --comparison_checkpoint PARENT --headless --output OUTPUT` with a saved estimator run, its full parent checkpoint file and a new results directory. Canonical tasks use their command ranges, action clipping and policy timestep. Go2-W retains its velocity, phase, wheel, stop and disturbance panel. [Go2-W evaluation](go2w_training.md)

Replay `--export` writes an actor and a composed `estimated_policy.pt`. For ONNX add `--onnx --parity_histories FILE` and select a fresh `--export_dir`. Use recorded histories from the same task and input contract. For the published pair:

```sh
python -m robot_gym.scripts.play --task go2w --load_run "$pretrained/go2w/go2w_locomotion/checkpoint" --checkpoint 2197 --velocity_source estimated --headless --num_envs 1 --steps 1 --export --onnx --export_dir evaluation/go2w_export --parity_histories "$pretrained/go2w/go2w_locomotion/parity_samples.npz"
```

The composed graph returns clipped actions and estimated velocity. Supply scaled history in contract order and let the graph apply the saved normalization. History acquisition, reset padding, controller refresh and any task-specific phase clock run outside the graph. The standalone NumPy helper and recorded comparisons accompany the export. [Published portable checker](../ressources/pretrained/go2w/go2w_locomotion/README.md)

Go2-W schema 8 (`command_or_posture`) enables hip correction at exactly zero command. Schema 9 (`command_or_rolling_posture`) also enables it when rolling at any forward or reverse speed with |vy| ≤ 0.01 m/s and |yaw rate| ≤ 0.10 rad/s. Stopping or reversing within this range keeps the active swing and its two-period correction budget. Half a period at or below the lower hip threshold or a command requesting lateral/yaw stepping rearms the budget.

For either mode, call `posture_phase_features(phase, commands, hip_error, previous, contract["phase"], contract["policy_dt"])` from the exported helper. Use the actual command and the four received hip encoder angles minus their references in radians. Insert the returned clock values into the newest estimator or actor frame. At handover, zero the float32 phase and all three clock-state values, then pad history with the completed first frame. Commit the returned state and advance phase when an action is issued. A same-boundary command refresh reuses the encoder sample and previous clock state. Published command-only policies use `phase_features`.

The history-to-velocity approach draws on `basic-locomotion-isaaclab` (BSD-3-Clause, copyright 2025 DLS Lab at Istituto Italiano di Tecnologia). [Reference method](https://github.com/iit-DLSLab/basic-locomotion-isaaclab/tree/dd92b3116f89caf8b083490d5d815fdbff8ac665)
