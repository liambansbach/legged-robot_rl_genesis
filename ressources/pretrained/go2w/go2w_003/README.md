# Go2-W 003 · leg velocity feedback

[policy.onnx](policy.onnx) is the Genesis actor and body-velocity estimator from checkpoint 398, recorded on a Go2-W under the deployment name **003**. During one stop after reversing, the leg targets alternated at 25 Hz for several seconds after the command reached zero. Replaying the same targets in Genesis and Isaac produced a smaller encoder response than the hardware recording. The two variants below test how much the controller's response depends on the twelve measured leg velocities.

## Build the filter variants

Run these commands from the repository root. Generation uses NumPy and ONNX only. The script prints the SHA-256 of each output.

```sh
python -m pip install numpy onnx==1.19.1
python ressources/pretrained/go2w/go2w_003/build_filters.py evaluation/go2w_003
```

| Model | Weight on previous filtered velocity | SHA-256 prefix |
| --- | ---: | --- |
| `policy.onnx` | 0% | `3e2a69fd768b` |
| `003_dq25.onnx` | 25% | `51e468477590` |
| `003_dq50.onnx` | 50% | `e5abe010a328` |

All three models accept a float32 `history` of shape `[batch, 5, 55]`, oldest frame first, at 50 Hz. They return `clipped_actions` and estimated body velocity `velocity_m_s`. Supply raw frames and repeat the initial frame at reset. Each new graph initializes the oldest velocity from its measurement and applies `filtered = (1 - weight) * measured + weight * previous_filtered` across the four remaining frames. Both actor and estimator consume this history. The wheel velocities pass through directly. The original bounded quiet-stand filter still operates on leg actions.

The 55 slots comprise body gyro (3), projected gravity (3), command (3), leg position offsets (12), joint velocities (16), previously issued clipped actions (16), and posture clock (2). Joint and action order is FL, FR, RL, RR with hip, thigh, calf and wheel per leg. Position targets use offsets of 0.30, 0.35 and 0.40 rad per unit action around [0, 0.70, −1.40] rad. Wheel targets use 18 rad/s per unit action. The 003 controller uses the `command_or_rolling_posture` clock with a 0.8 s period, 0.65 stance fraction and hip thresholds of 0.045 and 0.075 rad. [Clock and history construction](../../../../docs/velocity_estimator.md#compare-and-export)

## Reverse and stop comparison

The first three columns measure the RMS change in consecutive leg position targets across twelve joints, divided by the 20 ms policy period (rad/s). The hardware replay covers 3,983 recorded policy ticks. Each variant receives the measured sensor sequence and feeds back its own previous action. The Genesis runs close the loop with the same commands and a delayed encoder response set to 75% of the response fitted to this stop.

| Model | Recorded sensors, stop (95–102 s) | Genesis, reverse | Genesis, stop | Nominal Genesis, lateral wheel-height span p95 |
| --- | ---: | ---: | ---: | ---: |
| 003 | 11.15 | 11.91 | 10.607 | 50.2 mm |
| 003_dq25 | 7.69 | 0.66 | 0.0011 | 49.6 mm |
| 003_dq50 | 5.62 | 0.79 | 0.0012 | 44.2 mm |

The lighter filter retained more wheel lift during lateral travel. At full fitted encoder response, reverse target slew reached 7.08 rad/s with the lighter filter and 0.23 rad/s with the stronger one. An earlier Genesis actor/estimator pair (200/299) also settled without an added input filter at 75% encoder response, reaching 0.0008 rad/s in the stop. This comparison used the same mechanics and commands.

In a separate simulated command sequence, both the original and the lightly filtered controller settled after reversing. Only the original 003 was run on hardware in this comparison. The filtered variants still need a matched robot trial.
