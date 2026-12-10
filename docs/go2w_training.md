# Go2-W locomotion

The Go2-W task trains a wheeled quadruped to stand, drive, stop and recover from disturbances. The repository includes checkpoint 2197 from the earlier 002 release. Replay restores the configuration saved with the checkpoint. [Pretrained model and deployment contract](../ressources/pretrained/go2w/go2w_locomotion/README.md)

## Leg drives, jitter and holding load

Schemas 10 and 11 use Kp = 25 Nm/rad and Kd = 0.8 Nm·s/rad for the twelve position-controlled leg joints. The four velocity-controlled wheels use Kp = 0 and Kd = 1. The policy issues a target every 20 ms, held for four 5 ms physics steps. For Isaac or ROS, map the exported `nominal_kp` and `nominal_kd` by `joint_order` and check the active motor commands after takeover. Stand-up controllers can have separate gains.

At a fixed position error, reducing Kp from 40 to 25 reduces proportional torque by 37.5%. The equilibrium error can grow if the stance still requires the same support torque. Compare mean torque, torque RMS and RMS about the mean to distinguish persistent loading from alternating corrections. Compare measured motor temperatures at similar initial temperature, payload and terrain. [Motor heating and RMS current](https://support.maxongroup.com/hc/en-us/articles/360004427413-On-the-heating-of-motors-in-hand-held-tools)

| Joint family | Nominal reflected armature (kg·m²) | Training interval (kg·m²) |
|---|---:|---:|
| Hip abduction | 0.017 | 0.01445–0.01955 |
| Thigh | 0.019 | 0.01615–0.02185 |
| Calf | 0.036 | 0.03060–0.04140 |
| Wheel | 0.010 | 0.00850–0.01150 |

The leg values round the four-limb means from the IIT DLS Lab Go2 IsaacLab identification. Their measured robot, simulator, friction fit and distal mechanics limit transfer to this Go2-W. Unitree's Go2-W MuJoCo file provides a joint default of 0.01. The wheel value is a model prior. The ±15% band is an experimental choice, sampled independently per joint family and environment and held across resets. Armature models acceleration-dependent torque in the simulators. The motor command carries gains and targets. [IIT identified Go2 parameters](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/main/robot_model/go2/isaaclab_identified_parameters.py) · [Unitree Go2-W model](https://github.com/unitreerobotics/unitree_mujoco/blob/main/unitree_robots/go2w/go2w.xml)

Run the same composed actor in the recovery screen with `--velocity_source estimated`, one seed and three fresh output directories. Select `--screen_actuation saved`, then `leg_pd`, then `leg_pd_armature`. These settings vary only nominal actuation. The takeover record includes the first target minus the measured starting posture. Compare `phase_actuation` and `final_second_actuation` for repeated target changes (rad/s), largest target steps (rad), actual leg velocity and each hip's signed, total RMS and mean-removed RMS torque. Use the same command phase and inspect failures alongside the final window. The 50 Hz samples resolve policy-boundary motion. Faster motor oscillations require high-rate LowState data. The estimator screen also exercises saved sensor noise, a one-tick delay and two-tick holding.

Add `--screen_sensor_stress` to repeat the recovery or rolling comparison with a saved estimator, the run's sensor noise, a one-tick sensor delay and two-tick sample holding. Compare each named case across profiles at the same seed. The two tire-friction cases share a physical reset and receive separate noise realizations in this condition.

Schemas 10 and 11 support the optional `--quiet_stand_filter` on the combined actor and estimator in play, evaluation and export. Use the same flag in the estimator screen that provides the recorded export histories. At zero command, the model uses the last issued action to smooth small leg-target changes. Its upper bound on the instantaneous deviation from the raw target is 0.00975 rad. The effect fades with body rotation, tilt and the correction clock. A motion command passes through the raw targets immediately. Wheel targets pass through at every tick. The combined ONNX includes this operation and expects the previously issued action in its history.

Record takeover, stand and driving with Unitree LowState and, when available, LowCmd. On the ROS laptop, source the Unitree messages and run the tool for each measured interval. It reports per-joint torque, temperature and reported velocity, plus the velocity derived from encoder positions at 50 Hz. Check sample gaps and the number of supported encoder intervals. LowCmd adds position-target tracking error and target slew.

```sh
python robot_gym/scripts/analyze_go2w_motors.py path/to/bag --start 15 --end 315 > stand.json
python robot_gym/scripts/analyze_go2w_motors.py path/to/bag --start 315 --end 615 > drive.json
```

## Inspect the terrain

From the checkout root in PowerShell, activate the environment and replay 002. Drag to orbit and scroll to zoom. Add `--follow_camera` for tracking.

```powershell
conda activate genesis-gpu
$pkg = (Resolve-Path 'ressources/pretrained/go2w/go2w_locomotion/checkpoint').Path
python -m robot_gym.scripts.play --task go2w --load_run "$pkg" --checkpoint 2197 --terrain_patch uneven --command_vx 0.25 --steps 750
```

Ordinary replay restores the saved surface, a plane for 002. Use `--terrain current` to sample the current configuration or `--terrain plane` for the infinite plane. Available mild patches are `flat`, `uneven`, `uphill`, `downhill`, `left_high` and `right_high`.

The 60 × 20 m training field gives long commands room to finish. Resets vary XY within each patch and start 70% of episodes on flat ground, 20% on uneven ground and 10% on ramps. The uneven field combines 0.5–2 m waves, with 9 mm target RMS and a 27 mm peak limit on a 10 cm grid. Ramps reach ±4°. Physics and scoring use the collision triangles. Wheel clearance uses the oriented cylinder and the local triangle tangent. Episodes time out when the base comes within 0.6 m of the outer edge.

## Train and screen

From the checkout root, use the bundled checkpoint or the path to your own compatible stage parent. This example trains for 100 PPO updates with 1,024 environments and 64 policy ticks per rollout. Checkpoints are saved every 25 iterations and at the final iteration.

```powershell
$parent = (Resolve-Path 'ressources/pretrained/go2w/go2w_locomotion/checkpoint/model_2197.pt').Path
python -m robot_gym.scripts.train --task go2w --init_stage_from "$parent" --experiment_name go2w_motor_transfer_truth --num_envs 1024 --max_iterations 100 --seed 1 --logger tensorboard --headless
$truth = (Get-ChildItem logs/go2w_motor_transfer_truth -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
python -m robot_gym.scripts.evaluate --task go2w --eval_mode recovery_screen --load_run "$truth" --checkpoint 99 --comparison_checkpoint "$parent" --velocity_source truth --seed 1729 --headless --output evaluation/corrective_99
python -m robot_gym.scripts.evaluate --task go2w --eval_mode rolling_transitions --load_run "$truth" --checkpoint 99 --comparison_checkpoint "$parent" --velocity_source truth --seed 1729 --headless --output evaluation/rolling_99
```

Stage initialization transfers the actor, its normalizer and action standard deviations into the current contact model and clock. Native PPO trains the actor and a fresh critic with fresh Adam state and a shared fixed learning rate of 1e-4. Ordinary `--resume` restores the saved configuration and learning state. The paired truth screen uses identical physical starts and runs each actor with its own clock. To test an older run under the current wheel contact model, add `--screen_physics current` to the recovery screen.

Add `--training_diagnostics` to record value loss, measured KL, action standard deviations and per-command rewards in `diagnostics.jsonl`. Watch falls, catch time outside disturbance windows, hip RMS/peaks and time above 10 Nm. Compare recovery occupancy and mean reward by command family. A sustained nonterminal return below −0.025 per tick warrants inspecting the fall incentive at γ = 0.995 and terminal cost −5. The threshold assumes a constant future reward. The matched screen measures actual unload/lift/reload events, braking distance, subsequent drift, recovery displacement, settling and high-friction behavior.

In each phase of `metrics.json`, `corrective_landings` counts steps that start from observed wheel support at zero command and improve the stepping hip. Its error must exceed 0.06 rad at stand entry and before lift-off, then stay at least 0.015 rad below both values for 0.20 s after recontact. Each confirmed step includes wheel clearance and horizontal base travel during the swing. Read these alongside the full stop path and final hip errors.

The rolling screen switches directly from lateral travel or yaw to longitudinal travel. Compare each hip's error at handoff and after five seconds, unloaded landings, forward tracking and lateral drift. Straight travel on flat ground and a cross-slope checks for unnecessary stepping.

## Refit the estimator

Select an actor from the preceding comparisons, then fit the estimator with the actor frozen and clean simulated body velocity as the training target. The example uses checkpoint 50. Estimator runs have their own checkpoint numbering.

```powershell
python -m robot_gym.scripts.train --task go2w --resume --load_run "$truth" --checkpoint 50 --estimator_init --estimator_stage warmup --experiment_name go2w_motor_transfer_estimator --num_envs 1024 --max_iterations 100 --seed 2 --logger tensorboard --headless
$pair = (Get-ChildItem logs/go2w_motor_transfer_estimator -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
python -m robot_gym.scripts.evaluate --task go2w --eval_mode recovery_screen --load_run "$pair" --checkpoint -1 --seed 1729 --headless --output evaluation/indoor_pair
python -m robot_gym.scripts.evaluate --task go2w --estimator_screen --load_run "$pair" --checkpoint -1 --comparison_checkpoint "$truth/model_50.pt" --headless --output evaluation/indoor_estimator
```

The recovery screen runs matched truth and estimated inputs for a saved pair. Compare settling, independent corrective steps, falls and stop paths along with velocity RMS and bias. [Portable export](velocity_estimator.md#compare-and-export)

The 003 hardware run showed alternating leg targets after a reverse-to-stop transition. The recorded ONNX policy, two reproducible input-filter variants and their replay results are available in the [Go2-W leg velocity comparison](../ressources/pretrained/go2w/go2w_003/README.md).

## Fine-tune with measured drive feedback

To start a hardware-feedback experiment from the native schema-11 actor/estimator run, set `$pair` to its checkpoint directory. The command restores the actor, estimator, critic, normalizers and optimizers. The new run saves its schema-12 settings. Subsequent resumes and replay use those settings directly.

```powershell
python -m robot_gym.scripts.train --task go2w --resume --load_run "$pair" --checkpoint 398 --estimator_stage finetune --hardware_feedback --experiment_name go2w_identified_drive --num_envs 384 --max_iterations 50 --training_seconds 20000 --seed 41 --logger tensorboard --headless
```

In this stage the leg PD reads an encoder offset and rate fitted to motor telemetry at 12–38 Hz. The offset obeys `J·x'' + c·x' + k·x = motor torque − slow torque` with a 0.16 s torque baseline. Genesis applies the resulting limited torque every 5 ms. The critic sees link motion and the actor sees the encoder response. The fit describes the moving drive under load. A separate link-angle measurement would be needed to identify the physical transmission.

Each reset draws a target delay of 0, 5 or 10 ms for all motors. Twenty percent of episodes use rigid explicit leg PD. Other episodes scale compliance between 0.65 and 1 times the fitted response. Wheel-axis friction is 0.22 Nm. The phase clock, gains, armature distribution and PPO rewards come from the parent run. The estimator receives one sensor frame per policy tick on the default 003 path.

Use `--hardware_feedback 0` with the same parent and seed to train on raw leg velocities. Give this run its own experiment name. The chosen weight is saved in both the new training configuration and the export contract.

The ROS profile and training history apply the same external `leg_velocity_filter` of 0.5 to the twelve leg velocities before appending each 50 Hz frame. The first sample after reset passes through. The ONNX accepts this preprocessed history. In the portable NumPy helper, pass `leg_velocity_filter=0.5` and the twelve leg velocity columns to `PolicyHistory` when supplying raw frames. For recorded, already filtered histories, use the default weight of zero. The bounded stand filter is an independent action-side option selected at export. [Export and history contract](velocity_estimator.md#compare-and-export)

For matched replay, add `--feedback_test 1 10 0.5` to the play or recovery-screen command for either the schema-11 parent or its schema-12 continuation. The arguments select the fraction of the fitted compliance, target delay in ms and weight on the previous filtered leg velocity. Use `--feedback_test 1 10 0` to measure the weights' sensitivity with raw input. Use `--feedback_test 0 0 0.5` for rigid explicit PD at zero delay.

### Continue over a wider range of drive responses

Schema 13 continues a schema-12 actor and estimator with their saved leg-velocity filter. Set `$pair` to the native parent directory and select its checkpoint. The example runs 1,000 additional PPO updates. The training clock uses the cumulative wall time stored in the checkpoint.

```powershell
python -m robot_gym.scripts.train --task go2w --resume --load_run "$pair" --checkpoint 447 --robust_feedback 0.0001 --num_envs 4096 --max_iterations 1000 --training_seconds 172800 --seed 91 --experiment_name go2w_robust_raw --logger tensorboard --headless
```

Over 150 completed updates, new episodes progressively cover 0.5–1.5 times the identified compliance, zero to 15 ms of target delay in 5 ms steps, and 0.7–2 times the fitted spring stiffness. One stiffness factor applies to the twelve leg drives for the episode. Fifteen percent of resets use rigid leg PD. Native resumes restore the curriculum counter, optimizer and filter settings. Start them with `--resume` and the saved schema-13 run and checkpoint.

The coefficient multiplies an estimate of the squared sensitivity of the twelve mean leg actions to the normalized actor input. A zero coefficient gives the PPO control arm and still logs the measured penalty. TensorBoard records the unweighted and weighted penalties, the RMS leg target rate and target alternation during zero command at compliance ≥ 1 and delay ≥ 10 ms. The latter two statistics use the sampled training actions. Use deterministic replay to evaluate a checkpoint.

Use `--feedback_test 1 15 0.5 0.7` to replay the filtered arm with the nominal compliance, 15 ms of delay and 70% stiffness. Use a third argument of zero for the raw arm. Keep the action-side stand filter off for the first candidate screens. Check steady longitudinal target rate, settling after each command release, tracking errors, lateral wheel lift and push response against the same reference on the same drive model.

## Training assumptions

Schema 11 varies the action-rate and leg-effort costs with the correction and catch state. The estimator can train with a mixture of nominal and delayed sensor histories. The optional stand filter is applied at estimated inference and export.

| Cost coefficient before multiplying by the 20 ms policy tick | Schema 9 | Schema 10 | Schema 11 |
|---|---:|---:|---:|
| Squared change of the 12 normalized leg actions during ordinary commanded motion | 0.01 | 0.02 | 0.02 |
| Same change in quiet standing | 0.01 | 0.06 | 0.12 |
| Same change at full posture-correction or catch activation | 0.01 | 0.02 | 0.002 |
| Additional squared hip torque in quiet standing, per Nm² | 0 | 0.003 | 0.003 |
| Additional squared hip torque at zero command during full correction or catch | 0 | 0.003 | 0 |

Schema 11 also fades the normalized leg-effort cost to 10% at full correction or catch. The wheel-effort cost retains its weight. The existing bounded correction clock and catch-relief state supply the interpolation. When their activation ends, sustained hip load again incurs the full standing cost even if a hip is still displaced. These coefficients shape the training return. Position targets, motor gains, and effort limits have separate physical units.

The recovery screen records signed and RMS hip torque 1–3 s after the last complete physical step in each zero-command phase. A step needs measured unloading, clearance and reloading. A phase with no observed step or incomplete follow-up is labeled explicitly. The final five seconds of the long handover fixtures also cover trials where the robot settles without a step. Keep real joint temperature in the hardware comparison.

- The actor uses 58 inputs and 16 actions at 50 Hz. The joint order, action scales and reference pose match the preceding stage. The last two slots encode a command-only clock through schema 7. Schema 8 adds hip correction at zero command. Schemas 9–11 also permit correction while rolling forward or backward. Deployment must use the exported clock mode before normalizing the frame or updating estimator history. The 74-input critic receives clean proprioception, the actor's clock, seven straight-motion features and nine recovery features.
- Position action scales remain 0.30/0.35/0.40 rad for hip/thigh/calf, preserving the trained target range for catching and lateral travel.
- Reset poses mix 50% nominal stance, 40% measured handover residuals and 10% unilateral hip stress. Additional physical variation is ±0.025 rad on the legs and ±0.05 rad/s at the joints. The selected stress hip retains its 0.20–0.30 rad offset. Wheel friction spans 0.6–1.4.
- The truth actor receives an episode bias bounded by ±[0.032, 0.023, 0.032] m/s and a per-tick residual bounded by ±[0.015, 0.008, 0.008] m/s. Their combined axis bounds are ±[0.047, 0.031, 0.040] m/s, sized against the total errors in the published estimator screen. The division into persistent and short-term uncertainty is a training assumption. The gyro, gravity and encoders use the synchronized quiet trace plus the documented moving-encoder assumption. Measurements are cached at the policy boundary. [Sensor provenance](../ressources/robots/go2w/README.md#quiet-sensor-recording)
- Wheel contact uses the elliptic friction cone, impedance ratio 100 and zero no-slip iterations. When lateral and yaw commands are within their gait deadbands (0.01 m/s and 0.10 rad/s), the largest measured hip-reference error ramps the clock from zero at 0.045 rad to full at 0.075 rad. The correction gets two cycles and can finish an active swing. Commanded lateral/yaw stepping or half a cycle below the lower hip threshold re-arms it. Switching between forward, reverse and stand preserves the budget.
- At stand and during straight rolling, the most displaced hip gets the full requested lift for its swing. Each other wheel can help within the same envelope (up to 6 cm); its minimum lift scales with its own offset beyond the slope allowance and the lower hip threshold. This choice holds through the swing. Straight rolling uses half the additional standing hip cost, with full velocity and heading tracking. Sampled handoffs from a stepping command to straight travel last at least two gait periods.
- Each hip contributes to the stand pose cost, with extra weight on the largest error and a terrain allowance used only for scoring. Body tilt above 0.18 rad or roll/pitch rate above 1.2 rad/s can trigger an emergency catch on any command. Release requires 0.2 s below 0.13 rad and 0.7 rad/s. Relief lasts 0.8 s and fades by 1.6 s. During relief, the phase cost approaches the cost of staying planted during the requested swing, giving the actor freedom to place a catching foot. Loaded lateral tire travel, actual wheel speed at rest and peak hip effort remain costly.
- Pushes arrive every 5–10 s and last 0.10–0.20 s. The three force ranges of 20–50, 50–100 and 100–150 N receive 60%, 25% and 15% of events. In matched plane tests, actor 598 with estimator 750 recovered from 60 N without a measured landing. Temporarily holding its leg targets caused falls under mirrored lateral 150 N pushes both at rest and while rolling. The trained policy kept its balance in all four cases with active legs.
- Measured and asymmetric starts receive a 5–8 s stand command. Releases from motion use the same range and may receive a longer navigation hold. The sampler draws sustained stepping segments of 3–6 s and can also draw long holds for pure yaw. The longitudinal tracking reward uses an absolute exponential with a 0.02 m/s precision scale. At 0.008 m/s error it loses 0.083 reward units per second, including the broad tracking penalty. The same formula applies during straight travel. Evaluate braking, corrective motion and the final second of stand separately.
- Reserve samples expand one axis at a time to vx [−1.0, 1.5], vy ±0.6 m/s or yaw ±1.5 rad/s. Combined commands stay inside the core ranges (vx [−0.3, 1.0] m/s, vy ±0.3 m/s, yaw ±1.0 rad/s). They are then scaled until |vx| + |vy| + 0.19 m·|yaw| ≤ 1.30 m/s, which leaves headroom below the 1.65 m/s wheel speed limit (18 rad/s × 0.0917 m). The screen also probes combinations beyond the training envelope.
- A per-axis box clip does not keep commands inside this envelope. The full-stick corner (1.0, 0.3, 1.0) needs 1.15× the wheel budget. Raised manual limits allow (1.5, 0.5, ±1.5). Exports of runs with a wheel budget list the envelope under `command_envelope.trained`. Apply `deployment_history.limit_command` after joystick or navigation scaling. It scales all axes by one factor, so the direction and turn radius stay the same. Manual play applies it by default.
- For controllers with only per-axis limits, choose a box inside the mixed envelope. For example, vx [−0.30, 0.85] m/s, vy ±0.25 m/s and yaw ±1.00 rad/s give a maximum combined demand of 1.29 m/s. Such a box also limits single-axis commands.

Current software keeps nominal replay, recovery and estimator screening. The development-only yaw, scrubbing, reference and continuation workflows, their CLI and historical evidence are available together at [revision 2a919f8](https://github.com/liambansbach/legged-robot_rl_genesis/tree/2a919f8e804d1725cf0c546599694e9a67047831).
