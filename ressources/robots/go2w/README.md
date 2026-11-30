# Go2-W robot assets

`urdf/go2w_measured_ed8dc93.urdf` is the current model. Its exact bytes are
SHA256 `d298cc7bf4894e869840bdab9ac60f09548d998444018e61854636cff46b1d8c`.
The copy in `ressources/pretrained/go2w/go2w_locomotion/robot/` is a portable snapshot, checked
against this source; do not edit the snapshot independently.

The other retained file, `go2w_reference_original.urdf`, is a historical thesis
model, **not a pristine manufacturer export**. It matches this repository at
`0ca8d747a94341ed94d59075c2899c5348de688a` after CRLF-to-LF normalization.
It already has cylindrical wheel collisions and the thesis camera assembly.
The snapshots were recorded in `372dd1de5cc8f4cb135b3f475f96de1a38384d58`;
the measured model came from navigation commit
`ed8dc93b3065a8e2a3a5919f032ed4690529117c`. See the unchanged historical
[native reference](../../../docs/go2w_native_reference.json) for that provenance.
Both the current composed policy and its privileged parent actor use the
**measured** model. The historical reference URDF is for older comparisons only.

| XML reviewed | Total authored mass | Wheel cylinder radius | Camera assembly |
| --- | ---: | ---: | --- |
| Retained reference | 19.523 kg | .086 m | Geometry present, camera/mount inertials zero |
| Removed `go2w_description.urdf` | 19.63898 kg | .086 m | Intermediate .11598 kg camera body with estimated COM/inertia |
| Current measured model | 19.68371 kg | .09167 m | .12072 kg camera plus .03999 kg mounts/adapter; estimated COM/inertias |

All three have 40 authored links, 39 joints (16 actuated), identical actuator
order, joint axes and limits. Order is FL, FR, RL, RR, each hip/thigh/calf/wheel;
hip axes are +X, other actuated axes +Y. Wheel collision offsets and .052 m
width are unchanged. The measured radius comes from the owner's approximate
.576 m loaded tread circumference, **not an identified rolling radius**. Wheel
visual X/Z scaling changes; vendor wheel inertias remain unchanged.

Relative to the reference, the measured camera base moves from
`(.295, 0, .075)` to `(.29236, 0, .079)` m. Other fixed transforms, including
the authored `imu` mount `(-.02557, 0, .04232)` m with zero RPY, are unchanged.
Only camera/mount masses, COMs and inertias, that camera base transform, wheel
radius and visual scaling differ. The URDF comments distinguish owner mass/pose
measurements from uniform-density STL COM/inertia estimates and approximate
mount/adapter assumptions. Those comments and all measured bytes are preserved.

The removed intermediate file was the camera-body update in
`c2c2febed2fc4aea20d874876091a3377f2e9ed2`; it was neither the selected measured
model nor the original published policy's model. Current visualization launch
files now explicitly use the measured model. No old filename is redirected to a
different robot. Recover incompatible older policies **with their matching code
and assets** at `7d1f87c87fe1b190b4278fe870c69d6c652a3ce5` or their recorded
historical revision. The diagnostic geometry test retains its reference model.

## Quiet sensor recording

[`config/quiet_50hz.npz`](config/quiet_50hz.npz) is the original `traces/quiet_50hz.npz` from the November 2026 Go2-W Sim2Real audit (SHA-256 `a90fa68aaf0b1f210fa3c8ff29c0338d80f5e601f4e6568f8d1d2586b460675b`). The audit's `scripts/standing_evidence.py` selected the most recent Unitree LowState message at each 20 ms grid point. Times below are seconds from the start of each recording.

| NPZ prefix | Recording | Quiet interval | Samples |
|---|---|---|---:|
| `incident` | 25 Nov 2026, robot folded before stand-up and the Policy 001 handover | [5, 20) s | 750 |
| `june` | 23 Jun 2026, mapping recording | [2, 8) s | 300 |
| `july` | 2 Jul 2026, domain recording | [12.5, 17.5) s | 250 |

Each prefix has `_sample_s` and `_state_s` (grid time and selected state time), `_q` and `_dq` (16 motor positions in rad and velocities in rad/s), IMU `_gyro` (rad/s), `_acc` (m/s²), `_quat` (wxyz) and `_gravity` (world down expressed in body axes, unit length). Motor columns are hip, thigh and calf for FR, FL, RR and RL, followed by the four wheels in that same leg order.

Training maps motors by name. It samples a session median for gyro bias and replays synchronized, linearly detrended residuals from the folded interval. The intervals measure quiet-state scatter and temporal correlation. The additional speed-dependent encoder uncertainty is a bounded training assumption. [Sensor model](../../../robot_gym/envs/go2w/sensors.py)

Both retained models use the same 13 mesh files in `dae/`; none was removed.
Case-sensitive names, relative references and authored attribution are retained.
The current portable policy includes that complete dependency closure.
