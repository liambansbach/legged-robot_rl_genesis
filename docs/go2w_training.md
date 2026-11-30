# Go2-W locomotion

The wheeled quadruped learns body-frame forward, lateral and yaw velocity commands. The current stage trains standing takeover, stopping and corrective steps on flat ground, mild uneven ground and ramps. Each run saves its resolved configuration for replay and continuation. [Task configuration](../robot_gym/envs/go2w/go2w_config.py)

## Robot and timing

The measured URDF includes the camera assembly and four cylindrical wheels. Each policy tick spans four physics steps of 5 ms. Joint order is FL, FR, RL, RR with hip, thigh, calf and wheel in each leg. The twelve leg actions offset the reference pose. The four interleaved wheel actions command angular speed. The current actor uses 58 inputs including twelve leg offsets, all sixteen joint speeds and two demand-conditioned phase features. Its 65-input critic also observes geometric reference state. [Robot asset notes](../ressources/robots/go2w/README.md)

## Train the post-stand stage

`--init_stage_from` loads the actor, its observation normalizer and action standard deviations. The changed objective starts with a fresh critic, critic normalizer and Adam optimizer. The first stage uses simulator velocity and actual PPO updates at a fixed learning rate of 3e-5. The published 2197 actor equals parent 1999. Its estimator received 199 warmup collections and 3,184 supervised updates, with zero subsequent actor PPO updates. Ordinary `--resume` restores the configuration and learning state of the selected run.

The following PowerShell sequence assumes an activated `genesis-gpu` environment in the checkout root. The iteration counts are initial experiment budgets. Use the behavior screen to select a candidate. The example uses its final checkpoint.

```powershell
$parent = (Resolve-Path 'ressources/pretrained/go2w/go2w_locomotion/checkpoint/model_2197.pt').Path
python -m robot_gym.scripts.evaluate --task go2w --eval_mode recovery_screen --load_run (Split-Path $parent) --checkpoint 2197 --seed 1729 --headless --output evaluation/recovery_parent_2197
python -m robot_gym.scripts.train --task go2w --init_stage_from "$parent" --experiment_name go2w_recovery_truth --num_envs 4096 --max_iterations 500 --seed 1 --logger tensorboard --training_diagnostics --headless
$truth = (Get-ChildItem logs/go2w_recovery_truth -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
python -m robot_gym.scripts.evaluate --task go2w --eval_mode recovery_screen --load_run "$truth" --checkpoint 499 --velocity_source truth --seed 1729 --headless --output evaluation/recovery_truth_499
python -m robot_gym.scripts.train --task go2w --resume --load_run "$truth" --checkpoint 499 --estimator_init --estimator_stage warmup --experiment_name go2w_recovery_estimator --max_iterations 200 --seed 2 --logger tensorboard --headless
$pair = (Get-ChildItem logs/go2w_recovery_estimator -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
python -m robot_gym.scripts.evaluate --task go2w --eval_mode recovery_screen --load_run "$pair" --checkpoint -1 --seed 1729 --headless --output evaluation/recovery_pair
python -m robot_gym.scripts.evaluate --task go2w --estimator_screen --load_run "$pair" --checkpoint -1 --comparison_checkpoint "$truth/model_499.pt" --headless --output evaluation/recovery_estimator
```

Warmup freezes the new actor and fits the estimator against the simulator's body-frame base-link velocity on stage rollouts. The recovery screen runs truth and estimated inputs with the same actor and initial states when an estimator is present. It covers both signs of directional stops, 4° slopes, paired 45 N standing pushes for 0.16 s at heights of 0 and 0.14 m above the COM, wheel friction 1.3 and saturation at combined command corners. Each case takes 10 simulated seconds. Output includes censored failures, braking path to the first quiet 250 ms, subsequent drift and distance traveled during recovery. Use a fresh output directory and repeat with more seeds before selecting a policy. The separate estimator screen also measures velocity bias and error under delayed and held samples.

### Measurements and training assumptions

- The recorded hardware collapse used Policy 001. Its rear hip measured about 0.11 rad from its own reference before handover. The subsequent roughly 0.30 rad was a servo target error. The 002 loaded-stance evidence comes from simulation.
- Reset samples use the complete signed leg residuals measured against each source's reference. The provisional probabilities are 50% nominal, 40% post-stand and 10% unilateral stress. Wheel-cylinder FK places the lowest support at the configured clearance. The physics solver builds contact load during normal steps. A reset does not reproduce the preceding stand-up contact forces.
- At zero command, persistent measured hip error opens a correction window. Tilt and roll/pitch rate can trigger a catch in one policy tick. Inside the window the existing phase and fore–aft wheel-corridor objectives release the foot choice. Hip posture and effort remain costly. The commanded swing apex is 5 cm. The actor clock, reference, action decoder and gains retain their 002 meanings. Symmetry uses mirrored PPO data augmentation.
- The parent 1999 training log averaged −0.000627 for pose, −0.000574 for phase clearance and −0.000029 for normalized effort per 20 ms tick, against +0.0172 for forward tracking. The new effort formula adds the maximum squared hip torque-to-limit ratio to the existing leg and wheel means. Logged hip RMS, peaks and time above 10 Nm describe simulated control torque at 50 Hz.
- The quiet observation model replays synchronized detrended samples from the folded hardware recording at 50 Hz. It applies a session gyro bias from one of three recordings, mapped motor speed offsets and small attitude rotations. The extra moving encoder uncertainty rises with joint speed up to the configured envelope at 1 rad/s. That envelope is an engineering sensitivity assumption. The deployed state adapter continues to consume raw gyro and quaternion-derived gravity. The 0–2 policy-tick action delay remains a sensitivity range. Closed-loop waveform alignment includes plant response. [Quiet sensor data](../ressources/robots/go2w/config/quiet_50hz.npz)
- The 80/10/10 terrain fractions apply at reset. Local elevation, normals and wheel contact velocities supervise placement and scoring. Isolated reserve draws reach vx −1.0 to +1.5 m/s, vy ±0.6 m/s and yaw ±1.5 rad/s. Mixed training commands obey a conservative 1.30 m/s speed budget including lateral demand and outer-wheel turning speed. The fixed combined corners in the screen deliberately exceed this training budget. Deployment command limits remain a separate decision.
- A taller reference is a later isolated experiment. Recompute measured-URDF support height, wheel track and fore–aft corridor references. Check the entire action interval against every leg joint limit before comparing holding load and stopping.

## Replay the published policy

To inspect the training terrain in the Genesis viewer, run this from the checkout root in PowerShell:

```powershell
$run = (Resolve-Path 'ressources/pretrained/go2w/go2w_locomotion/checkpoint').Path
python -m robot_gym.scripts.play --task go2w --load_run "$run" --checkpoint 2197 --preview_terrain uphill --command_vx 0.45 --steps 500
```

Choose `flat`, `uneven`, `uphill`, `downhill`, `left_high` or `right_high`. Each reset returns to the selected patch. Left and right refer to the robot facing forward at spawn. The camera follows the robot and the console shows the measured slope along world X and Y. Checkpoint 2197 uses its saved velocity estimator. To drive it yourself, replace `--command_vx 0.45 --steps 500` with `--manual_control`.

The published package contains both the estimated policy and its truth-driven parent. From the repository root, set `pretrained` as in the [replay quickstart](../README.md#replay-a-published-policy). To compare the pair in simulation:

```sh
python -m robot_gym.scripts.evaluate --task go2w --estimator_screen --load_run "$pretrained/go2w/go2w_locomotion/checkpoint" --checkpoint 2197 --comparison_checkpoint "$pretrained/go2w/go2w_locomotion/reference/model_1999.pt" --headless --output evaluation/go2w_estimator
```

The published comparison used an extended 12-case panel with longer zero-command windows. Its command schedules, disturbances, checkpoint identities and per-case results travel with the package. The ordinary two-way screen above uses the shorter panel. Use `python -m robot_gym.scripts.evaluate --task go2w --help` for task-specific evaluation modes. [Published replay protocol](../ressources/pretrained/go2w/go2w_locomotion/validation/replay.json)

## Why this checkpoint

- The earlier 56-input actor used another robot/configuration combination. Retrieve it together with its matching assets. [Earlier publication](https://github.com/liambansbach/legged-robot_rl_genesis/tree/7d1f87c87fe1b190b4278fe870c69d6c652a3ce5)
- Geometric reference tracking and the subsequent objective refinement produced the 58-input parent at checkpoint 1999. Its full checkpoint and truth-input TorchScript actor remain in `reference/`. [Refinement measurements](go2w_refinement_transfer_2026-10-09.json)
- The selected checkpoint 2197 pairs that frozen actor with the supervised warmup estimator. Subsequent joint fine-tuning improved nominal velocity estimation but increased long quiet-standing drift and stressed actuation slew. On the published screen, six nominal and three stressed cases exceeded the frozen pair's stop-path comparison tolerances. The evidence covers simulation and export. Cross-simulator turning response, stopping and hardware behavior remain open. [Frozen package and results](../ressources/pretrained/go2w/go2w_locomotion/README.md)

The dated experiment narratives, reconstruction notes and original diagnostic commands are available at their publication revision. Recorded measurements retain the source paths and checkpoint identities from those runs. [Experiment archive at 9c9bda3](https://github.com/liambansbach/legged-robot_rl_genesis/tree/9c9bda3dabbf8f5807afcceca23340c8b91ba9cf/docs)
