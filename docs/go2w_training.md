# Go2-W indoor locomotion

One policy drives, stops and recovers on predominantly flat terrain. [B1599 checkpoint and results](../ressources/pretrained/go2w/go2w_b1599/README.md) · [Training configuration](../robot_gym/envs/go2w/go2w_config.py) · [Velocity estimation and sensor measurements](velocity_estimator.md) · [Published 002 controller](../ressources/pretrained/go2w/go2w_locomotion/README.md)

## Train and evaluate

In PowerShell at the repository root, activate `genesis-gpu`. A fresh training run reads no parent. The following example records native PPO diagnostics and caps training at four hours.

```powershell
python -m robot_gym.scripts.train --task go2w --headless --seed 17 --num_envs 4096 --max_iterations 1600 --training_seconds 14400 --experiment_name go2w_scratch --run_name bounded --logger tensorboard --training_diagnostics
$run = (Get-ChildItem logs/go2w_scratch -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
python -m robot_gym.scripts.evaluate --task go2w --load_run "$run" --checkpoint 1599 --eval_mode recovery_screen --screen_physics current --velocity_source estimated --seed 1729 --headless --output evaluation/go2w_scratch/final
```

Checkpoints are saved every 50 updates and at completion. The first update has label 0. Use the actual saved label if the time cap ends the run early. `--resume --load_run "$run" --checkpoint N` restores the saved configuration, networks, normalizers, optimizers and drive curriculum. The physics episode restarts. `--max_iterations` on resume counts additional updates. An explicit `--training_seconds` counts previous estimator training time too. Joint training has no time cap by default.

Read `config.yaml` for the resolved settings, `preparation.json` for provenance and status, and `diagnostics.jsonl` for one row per update. Look at falls, command exposure, per-family tracking, post-stop drift, estimator error, action saturation, KL divergence and PPO clip fraction. Exploration changes all training measurements. Compare deterministic checkpoints on the same fixtures before selecting a policy.

- `recovery_screen` runs 27 cases, including ±4° slopes, uneven terrain, 0.035 m/s, 1 m/s, mixed turns, handovers and lateral pushes. Each case has a 2 s takeover, 3 s command and 5 s release. The extreme corners exceed the training envelope. Report failures separately.
- `rolling_transitions` checks the switch from stepping to straight travel or stopping. `--screen_physics current` uses the current contact model and terrain for comparisons. Each controller keeps its own target limits, gains, history and estimator. Compare initial physical state hashes.
- Add `--screen_sensor_stress` to test the saved noise model, 20 ms sensor delay and 40 ms sample holding. These extra timing faults are a sensitivity test. `--feedback_test 1 20 0` selects nominal compliance, 20 ms drive delay and unfiltered speed on schema 15. Use a fresh output directory per test.
- The [estimator screen](velocity_estimator.md) substitutes true velocity for an otherwise identical actor. Keep the estimated-velocity result for controller selection. A paired actor swap requires identical action and observation contracts.

## Control and observations

The measured URDF, wheel radius (0.09167 m), 5 ms physics tick and 20 ms control period are unchanged. Nominal positions remain 0, 0.70 and −1.40 rad. Forward kinematics sets the reference height to 0.42774 m and reset adds 3 mm clearance. The pose defines sensor offsets and position targets. During standing the controller may choose other thigh and calf angles.

| Joint | Kp | Kd | Scale per action unit | Maximum absolute target offset | Dimensionless bound |
|---|---:|---:|---:|---:|---:|
| Hip | 25 | 0.8 | 0.20 rad | 0.50 rad | 2.5 |
| Thigh | 25 | 0.8 | 0.25 rad | 0.75 rad | 3 |
| Calf | 25 | 0.8 | 0.25 rad | 0.50 rad | 2 |
| Wheel | 0 | 0.5 | 6 rad/s | 20 rad/s | 3.333… |

Compute each dimensionless bound from the physical limit divided by the scale. The ±100 numerical guard is inactive with these settings. All leg intervals remain at least 0.02 rad inside the URDF limits. Clip the issued action before adding it to history. Multiply once by the scale and add the reference only for legs. At 1.5 m/s pure rolling needs 16.36 rad/s. Actual speed also depends on load and slip.

**Deployment interface v4** embeds these bounds in both exported models. A receiver must understand the 16 values in `action_bound`, preserve `joint_order`, and avoid clipping again at ±1. The ROS/Isaac controller must set the nominal gains separately. Schema 15 uses raw leg speed. The optional old stand smoother is disabled. Compare any proposed 0.05–0.20 previous-sample weight using the same noisy rollouts first.

The 58-input actor receives the estimate immediately. The 74-input critic receives the clean state, straight-motion reference and recovery features. The two phase slots retain the rolling posture clock. At zero lateral and yaw demand, hip error from 0.045 to 0.075 rad activates up to two correction cycles. The clock uses measured hips. The critic's terrain-aware hip allowance stays private. Use `deployment_history.limit_command` after joystick scaling. The mixed-command envelope is |vx| + |vy| + 0.19 |yaw| ≤ 1.30 m/s, with single-axis reserve ranges recorded separately.

## Objectives

Rates are multiplied by 0.02 s exactly once. Falling costs 5 once. The axis tracking weights are 1.35, 1 and 1 for vx, vy and yaw. Broad tracking retains a linear tail and a narrow exponential term for low speeds. Straight-line heading and cross-track penalties address accumulated drift. Phase clearance, unloading, contact and lateral scrubbing still encourage actual stepping for lateral motion.

- The full pose and wheel corridor penalties are gone. Hip alignment alone discourages splay while standing or rolling. Body clearance has a ±25 mm free band. The controller can unload the thighs without matching a second stand pose.
- Target change costs use the squared differences of consecutive issued physical targets, summed over joints. Weights are 0.32 per rad² for legs and 0.00025 per (rad/s)² for wheels. These correspond to 0.02 and 0.009 in dimensionless units at scales 0.25 and 6. Rescaling the network cannot change the cost of the same physical movement.
- Requests outside the physical range pay 0.4 times the sum of squared excess fractions, `sum(((requested - issued) / bound)^2)`. The excess cost is zero throughout the feasible range, including the limit. A request at 150% on one actuator adds a cost of 0.1 per second. Without this term a policy can suppress exploration by sending the mean far beyond the clipping limit. The initial schema 15 run omitted this term. Its saved configuration still restores that exact objective.
- A single continuous load cost replaces normalized effort and separate hip and stand-support terms. Weight each squared leg torque by 1 for hip/thigh or 0.25 for calf. Add the maximum hip square to discourage concentration and the sum of wheel squares. The rate coefficient is 0.00045. A stationary motor under load still pays this cost.
- Positive mechanical power has coefficient 0.001. Sum positive torque × speed per motor before aggregation. Training samples legs at each PD update and wheels at the policy boundary. Braking on one motor cannot cancel work elsewhere.
- Evaluation uses all four substeps for every motor, reading limited control torque before integration and using midpoint joint speed for work. The comparable historical leg load index weights hip/thigh/calf by 0.5/0.5/0.125. It excludes wheels and the extra peak term. The final complete second of each phase supplies MAE, load, positive work and distance. J/m is omitted below 5 cm of travel. Command targets precede actuator delay. These mechanical proxies do not establish battery power or temperature.

## Randomization and optimizer

85% of resets start on flat ground, 5% on 5 mm RMS unevenness (15 mm peak) and 10% on signed ramps up to 4°. The wheel contact friction range is 0.2–1.4. Base mass varies by −1 to +3 kg with proportional base inertia. COM shifts by up to 25 mm per axis. The reflected armature prior varies ±5% by joint family and PD gains ±10%. Nominal leg armatures are 0.017/0.019/0.036 kg·m² from the [Go2 identification](https://github.com/iit-DLSLab/sim2real-robot-identification/blob/main/robot_model/go2/isaaclab_identified_parameters.py). Wheel armature is a model prior of 0.010 kg·m². No new URDF or friction fit is assumed.

The 003 compliance model affects both simulated PD torque and measured encoder state. During the first 200 updates, episode draws expand from 0–10 to 0–20 ms of drive latency in 5 ms steps. The separate policy-tick delay is zero. At 20 ms all four substeps use the previous target. On takeover the previous target is the measured pose and zero wheel speed. The default evaluation delay is 5 ms.

Episodes last up to 40 s. A rollout has 32 ticks per environment, 4 minibatches and 5 epochs. Native PPO uses adaptive KL scheduling (initial 0.001, target 0.01), γ 0.99, λ 0.95 and clip 0.2. Actor and critic retain 512/256/128 ELU layers and observation normalization. Initial action standard deviation 0.6 and entropy coefficient 0.005 temper exploration of the wider target range. Observation normalization and action scaling serve independent purposes.

## Evidence and limits

[Genesis Forge](https://docs.genesisforge.io/en/latest/guide/sim_to_real.html#match-your-robot) motivates matching the plant and measurement path. [mjlab tracking](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/tracking/tracking_env_cfg.py#L154-L228) uses a small set of perturbations and an action-rate weight of −0.1 for a different task. [robot_lab Go2-W](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_go2w/rough_env_cfg.py) and [its PPO settings](https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_go2w/agents/rsl_rl_ppo_cfg.py) motivate smaller scales and adaptive learning. [Unitree](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py#L122-L163) uses different damping for its public leg model. Proprietary training gains remain unknown.

[Matsuzawa et al., Tables 3, 7 and 8](https://arxiv.org/pdf/2606.21387#page=30) use 40 s episodes, 0.25/6 scales and 50 Hz on flat terrain. They address concentrated joint load and oscillations and add two EMA histories to raw measurements. Their 3–8 latency steps lack a stated time base. At 4 ms these would mean 12–32 ms, at 20 ms they would mean 60–160 ms. Our delay range is an experimental assumption. [Ji et al., Table IV](https://arxiv.org/pdf/2202.05481#page=7) support testing concurrent estimation. Their results on Mini Cheetah do not quantify a Go2-W improvement.

Saved configurations remain authoritative for replay. Schema 13/14 motor experiments are replay-only after removal of the local regularized PPO copy and one-off fine-tuning flags. Keep archived weights and measured traces for controlled comparisons. For hardware logs use `python robot_gym/scripts/analyze_go2w_motors.py path/to/bag --start 15 --end 315` in a sourced ROS environment. Compare electrical power and temperature at matched payload, starting temperature and terrain.
