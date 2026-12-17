# Body velocity estimation

## Go2-W training from scratch

Go2-W schema 15 trains the actor, critic and estimator together from the first rollout. Start with `python -m robot_gym.scripts.train --task go2w --headless`. Resume a joint checkpoint with `--resume --load_run RUN --checkpoint N`. Omit `--estimator_init` and `--estimator_stage`. [Training settings](go2w_training.md)

Every 20 ms, a 128/128/128 ReLU MLP estimates body-frame linear velocity at the base-link origin in m/s. Its prediction fills actor slots 0–2 from the first action. The critic, rewards and estimator labels retain simulator truth. The estimator stays fixed through collection and PPO. Its Adam optimizer then takes 16 steps on squared velocity error using pre-action histories and same-tick labels. Logs report RMSE and signed bias before fitting. [Update order](../robot_gym/utils/estimator_ppo.py)

The estimator reads five frames, oldest first, spanning 80 ms. Each frame contains gyro (3), projected gravity (3), command (3), leg position offsets (12), joint velocities (16), previously issued clipped actions (16) and phase (2). The estimator divides position offsets by 0.25 rad, leg speeds by 2 rad/s and wheel speeds by 6 rad/s. Other features retain their input scales. The actor separately normalizes the latest frame plus the estimate. Both normalizers are embedded in the combined export.

## Unfiltered encoder speeds

Schema 15 feeds unfiltered joint speeds to the actor and estimator. Each training episode uses each motor's mean speed offset from the [quiet recording](../ressources/robots/go2w/README.md#quiet-sensor-recording) selected for gyro bias. Earlier versions of the [sensor model](../robot_gym/envs/go2w/sensors.py) used a fixed median from the folded recording.

Two hardware checks informed the model. All speeds and errors below are in rad/s.

- In **two standing trials**, we subtracted the encoder derivative from raw speed at 50 Hz using source ticks and averaged seconds 2–5 per leg motor. Across twelve motors, offset RMSE fell from 0.0052 and 0.0093 to 0.0025 and 0.0042 using the three-session average.
- In **two 24 s motion tests** at 500 Hz, we compared bias-corrected leg speeds with centered encoder differences over 16 ms. At absolute speeds of 0.5–1, residual RMS was 0.058 and 0.056. Raising the extra noise bound from 0.20 to 0.25 changed modeled RMS from 0.051 and 0.049 to 0.061 and 0.059. The bound grows linearly up to 1 rad/s. A 12–20 ms window sweep gave measured RMS of 0.051–0.066. Timing error and physical motion contribute to this proxy.

## Optional staged training for Dodo and Go2

These tasks default to simulator velocity. To add an estimator, start from a full actor checkpoint. Warmup trains only the estimator with a frozen parent. This one-collection example uses the [quickstart path](../README.md#replay-a-published-policy).

```sh
python -m robot_gym.scripts.train --task dodo --resume --load_run "$pretrained/dodo/dodo_walking" --checkpoint 1499 --estimator_init --estimator_stage warmup --max_iterations 1 --num_envs 32 --logger tensorboard --headless
```

Resume the resulting pair without `--estimator_init`. Add `--estimator_stage finetune` to run PPO with estimated inputs. Replay of a saved pair defaults to estimated velocity. Use `--velocity_source truth` for diagnostics.

For a [new task](../README.md#add-a-robot), define the actor's velocity slots and remaining features in [`velocity_estimator_spec()`](../robot_gym/utils/velocity_estimator.py). Preserve critic width. Mirror histories and labels together during augmentation.

## Compare and export

The joint Go2-W screen compares the same actor with estimated and true velocity from matched starts. Stress trials add sensor noise, 20 ms delay, 40 ms sample holding and a 30 N push during the stop. Use fresh output directories and replace `RUN` and `N` with the run directory and checkpoint number.

```sh
python -m robot_gym.scripts.evaluate --task go2w --estimator_screen --load_run RUN --checkpoint N --headless --output evaluation/go2w_screen
python -m robot_gym.scripts.play --task go2w --load_run RUN --checkpoint N --headless --num_envs 1 --steps 1 --export --onnx --export_dir evaluation/go2w_export --parity_histories evaluation/go2w_screen/nominal_estimated.npz
```

For a staged, fine-tuned pair, add `--comparison_checkpoint PARENT` to the screen and supply the original truth-driven checkpoint file. Joint runs have no parent.

Both `estimated_policy.pt` and `policy.onnx` return clipped actions and estimated velocity. The schema 15 export uses interface version 4. Generate the ONNX parity histories with the same checkpoint and the current screen. The exporter checks the checkpoint hash, joint bounds and action history. In `contract.json`, `action_bound` lists 16 positive, dimensionless limits in `joint_order`. Older v3 exports use a scalar. Apply `action_scale` once per action and add `default_joint_angles` only for position targets. Feed the issued dimensionless action back into history.

Append one frame per tick. For posture clocks, call the exported `posture_phase_features(phase, commands, hip_error, previous, contract["phase"], contract["policy_dt"])` with measured hip offsets in radians. Command-only clocks use `phase_features`. At handover, zero phase and clock state, then pad history with the first completed frame. Refresh live controller fields within a tick using the same measurement and previous clock state. Commit state and advance phase once per issued action. [Published portable checker](../ressources/pretrained/go2w/go2w_locomotion/README.md)

The history-to-velocity approach draws on `basic-locomotion-isaaclab` (BSD-3-Clause, copyright 2025 DLS Lab at Istituto Italiano di Tecnologia). [Reference method](https://github.com/iit-DLSLab/basic-locomotion-isaaclab/tree/dd92b3116f89caf8b083490d5d815fdbff8ac665)
