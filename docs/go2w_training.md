# Go2-W locomotion

The current task trains indoor standing takeover, stopping and corrective steps. The published 002 checkpoint (2197) contains the actor from 1999 and an estimator fitted during warmup, with zero subsequent actor PPO updates. The recorded hardware collapse used 001. Its roughly 0.30 rad hip servo error was target minus measured position. The post-stand templates use measured position minus the reference of each recording. The persistent loading seen with 002 was reproduced in simulation. [Published package](../ressources/pretrained/go2w/go2w_locomotion/README.md)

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

Use a fresh experiment name and output directory. Set `$parent` to the truth actor you want to improve. The released 002 checkpoint also works as a starting point. The pilot below runs 100 PPO updates, about 26.2 million transitions at 4096 environments. Intermediate checkpoints are saved every 25 iterations and the final checkpoint is 99.

```powershell
$parent = Join-Path $pkg 'model_2197.pt'
python -m robot_gym.scripts.train --task go2w --init_stage_from "$parent" --experiment_name go2w_corrective_truth --num_envs 4096 --max_iterations 100 --seed 1 --logger tensorboard --training_diagnostics --headless
$truth = (Get-ChildItem logs/go2w_corrective_truth -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
python -m robot_gym.scripts.evaluate --task go2w --eval_mode recovery_screen --load_run "$truth" --checkpoint 99 --comparison_checkpoint "$parent" --velocity_source truth --seed 1729 --headless --output evaluation/corrective_99
python -m robot_gym.scripts.evaluate --task go2w --eval_mode rolling_transitions --load_run "$truth" --checkpoint 99 --comparison_checkpoint "$parent" --velocity_source truth --seed 1729 --headless --output evaluation/rolling_99
```

Stage initialization transfers the actor, its normalizer and action standard deviations into the current contact model and clock. Native PPO trains the actor and a fresh critic with fresh Adam state and a shared fixed learning rate of 1e-4. Ordinary `--resume` restores the saved configuration and learning state. The paired truth screen uses identical physical starts and runs each actor with its own clock. To test an older run under the current wheel contact model, add `--screen_physics current` to the recovery screen.

Read value loss, measured KL and action standard deviations together with the per-command rewards in `diagnostics.jsonl`. Watch falls, catch time outside disturbance windows, hip RMS/peaks and time above 10 Nm. Compare recovery occupancy and mean reward by command family. A sustained nonterminal return below −0.025 per tick warrants inspecting the fall incentive at γ = 0.995 and terminal cost −5. The threshold assumes a constant future reward. The matched screen measures actual unload/lift/reload events, braking distance, subsequent drift, recovery displacement, settling and high-friction behavior.

In each phase of `metrics.json`, `corrective_landings` counts steps that start from observed wheel support at zero command and improve the stepping hip. Its error must exceed 0.06 rad at stand entry and before lift-off, then stay at least 0.015 rad below both values for 0.20 s after recontact. Each confirmed step includes wheel clearance and horizontal base travel during the swing. Read these alongside the full stop path and final hip errors.

The rolling screen switches directly from lateral travel or yaw to longitudinal travel. Compare each hip's error at handoff and after five seconds, unloaded landings, forward tracking and lateral drift. Straight travel on flat ground and a cross-slope checks for unnecessary stepping.

## Refit the estimator

After selecting a truth actor, freeze it and fit the history estimator on its rollout states using clean body-frame simulator velocity. The example uses checkpoint 99. Its output run has its own checkpoint numbering.

```powershell
python -m robot_gym.scripts.train --task go2w --resume --load_run "$truth" --checkpoint 99 --estimator_init --estimator_stage warmup --experiment_name go2w_indoor_estimator --max_iterations 100 --training_seconds 7200 --seed 2 --logger tensorboard --headless
$pair = (Get-ChildItem logs/go2w_indoor_estimator -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
python -m robot_gym.scripts.evaluate --task go2w --eval_mode recovery_screen --load_run "$pair" --checkpoint -1 --seed 1729 --headless --output evaluation/indoor_pair
python -m robot_gym.scripts.evaluate --task go2w --estimator_screen --load_run "$pair" --checkpoint -1 --comparison_checkpoint "$truth/model_99.pt" --headless --output evaluation/indoor_estimator
```

The recovery screen runs matched truth and estimated inputs for a saved pair. Compare settling, independent corrective steps, falls and stop paths along with velocity RMS and bias. [Portable export](velocity_estimator.md#compare-and-export)

## Training assumptions

- The actor uses 58 inputs and 16 actions at 50 Hz. The PD gains, joint order and reference pose match 002. The last two slots encode a command-only clock through schema 7. Schema 8 adds hip correction at zero command. Schema 9 also permits correction while rolling forward or backward. Deployment must use the exported clock mode before normalizing the frame or updating estimator history. The 74-input critic receives clean proprioception, the actor's clock, seven straight-motion features and nine recovery features.
- Reset poses mix 50% nominal stance, 40% measured handover residuals and 10% unilateral hip stress. Additional physical variation is ±0.025 rad on the legs and ±0.05 rad/s at the joints. The selected stress hip retains its 0.20–0.30 rad offset. Wheel friction spans 0.6–1.4.
- The truth actor receives an episode bias bounded by ±[0.032, 0.023, 0.032] m/s and a per-tick residual bounded by ±[0.015, 0.008, 0.008] m/s. Their combined axis bounds are ±[0.047, 0.031, 0.040] m/s, sized against the total errors in the published estimator screen. The division into persistent and short-term uncertainty is a training assumption. The gyro, gravity and encoders use the synchronized quiet trace plus the documented moving-encoder assumption. Measurements are cached at the policy boundary. [Sensor provenance](../ressources/robots/go2w/README.md#quiet-sensor-recording)
- Wheel contact uses the elliptic friction cone, impedance ratio 100 and zero no-slip iterations. When lateral and yaw commands are within their gait deadbands (0.01 m/s and 0.10 rad/s), the largest measured hip-reference error ramps the clock from zero at 0.045 rad to full at 0.075 rad. The correction gets two cycles and can finish an active swing. Commanded lateral/yaw stepping or half a cycle below the lower hip threshold re-arms it. Switching between forward, reverse and stand preserves the budget.
- At stand and during straight rolling, the most displaced hip gets the full requested lift for its swing. Each other wheel can help within the same envelope (up to 6 cm); its minimum lift scales with its own offset beyond the slope allowance and the lower hip threshold. This choice holds through the swing. Straight rolling uses half the additional standing hip cost, with full velocity and heading tracking. Sampled handoffs from a stepping command to straight travel last at least two gait periods.
- Each hip contributes to the stand pose cost, with extra weight on the largest error and a terrain allowance used only for scoring. Body tilt above 0.18 rad or roll/pitch rate above 1.2 rad/s can trigger an emergency catch on any command. Release requires 0.2 s below 0.13 rad and 0.7 rad/s. Relief lasts 0.8 s and fades by 1.6 s. During relief, the phase cost approaches the cost of staying planted during the requested swing, giving the actor freedom to place a catching foot. Loaded lateral tire travel, actual wheel speed at rest and peak hip effort remain costly.
- Pushes arrive every 5–10 s and last 0.10–0.20 s. The three force ranges of 20–50, 50–100 and 100–150 N receive 60%, 25% and 15% of events. In matched plane tests, actor 598 with estimator 750 recovered from 60 N without a measured landing. Temporarily holding its leg targets caused falls under mirrored lateral 150 N pushes both at rest and while rolling. The trained policy kept its balance in all four cases with active legs.
- Measured and asymmetric starts receive a 5–8 s stand command. Releases from motion use the same range and may receive a longer navigation hold. The sampler draws sustained stepping segments of 3–6 s and can also draw long holds for pure yaw. The longitudinal tracking reward uses an absolute exponential with a 0.02 m/s precision scale. At 0.008 m/s error it loses 0.083 reward units per second, including the broad tracking penalty. The same formula applies during straight travel. Evaluate braking, corrective motion and the final second of stand separately.
- Reserve samples expand one axis at a time to vx [−1.0, 1.5], vy ±0.6 m/s or yaw ±1.5 rad/s. Mixed commands respect wheel headroom. The screen also probes combinations beyond the training envelope.

Current software keeps nominal replay, recovery and estimator screening. The development-only yaw, scrubbing, reference and continuation workflows, their CLI and historical evidence are available together at [revision 2a919f8](https://github.com/liambansbach/legged-robot_rl_genesis/tree/2a919f8e804d1725cf0c546599694e9a67047831).
