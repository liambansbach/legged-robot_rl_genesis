"""Portable deterministic actor: trained normalization plus the actuator action bound."""

import json
import hashlib
import importlib.metadata
import shutil
from pathlib import Path
import torch


class BoundedPolicy(torch.nn.Module):
    def __init__(self, actor, observation_limit: float, action_limit):
        super().__init__()
        self.actor = actor
        self.observation_limit = observation_limit
        self.register_buffer("action_limit", torch.as_tensor(action_limit, dtype=torch.float32))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor(
            observations.clamp(-self.observation_limit, self.observation_limit)
        ).clamp(-self.action_limit, self.action_limit)


def tensor_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_onnx(model, filename, histories):
    """CPU eager/ORT parity on recorded measured inputs, including full batches."""
    import numpy as np
    import onnxruntime as ort
    session = ort.InferenceSession(str(filename), providers=["CPUExecutionProvider"])
    histories = np.asarray(histories, dtype=np.float32)
    maxima = np.zeros(2)
    with torch.no_grad():
        for start in range(0, len(histories), 256):
            inputs = histories[start:start+256]
            expected = model(torch.from_numpy(inputs))
            actual = session.run(None, {"history": inputs})
            for i, (a, b) in enumerate(zip(expected, actual)):
                np.testing.assert_allclose(a.numpy(), b, atol=2e-5, rtol=2e-5)
                maxima[i] = max(maxima[i], float(np.max(np.abs(a.numpy() - b))))
    # Batch-one is the controller use case.
    one = session.run(None, {"history": histories[:1]})
    expected = model(torch.from_numpy(histories[:1]))
    for a, b in zip(expected, one):
        np.testing.assert_allclose(a.detach().numpy(), b, atol=2e-5, rtol=2e-5)
    return dict(samples=len(histories), max_action_error=float(maxima[0]),
                max_velocity_error_m_s=float(maxima[1]), atol=2e-5, rtol=2e-5,
                runtime=ort.__version__, provider="CPUExecutionProvider")


def _validated_action_history(recording, env, bounds, checkpoint_hash):
    """Interface 4 requires histories collected by the same bounded controller."""
    import numpy as np

    if (str(recording.get("checkpoint_sha256", "")) != checkpoint_hash
            or str(recording.get("velocity_source", "")) != "estimated"):
        raise ValueError("Use estimated parity histories from this checkpoint's estimator screen")
    if not np.array_equal(recording.get("action_bound"), bounds):
        raise ValueError("Parity histories must use the exported policy's per-joint action bounds")
    spec = env.velocity_estimator_spec()
    field = next(f for f in spec["fields"] if f["name"] == "previous_issued_clipped_action")
    history = recording["histories"]
    shape = (env.cfg.velocity_estimator["history_length"], len(spec["feature_indices"]))
    if history.shape[1:] != shape or not len(history) or not np.isfinite(history).all():
        raise ValueError("Parity histories need nonempty finite frames with the exported history shape")
    issued = history[:, :, field["start"]:field["stop"]]
    if (np.abs(issued) > bounds).any():
        raise ValueError("Issued actions in parity histories exceed the exported action bounds")
    return history


def export_policy(runner, env, path, onnx=False, parity_histories=None):
    from robot_gym.utils.diagnostics import sha256
    from robot_gym.utils.velocity_estimator import enabled, deployment_policy
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Refusing to overwrite export: {path}; choose --export_dir")
    task_metadata = env.export_metadata()
    bounds = getattr(env, "action_limits", None)
    bounds = bounds.tolist() if torch.is_tensor(bounds) else env.cfg.normalization.clip_actions
    checkpoint_hash = None
    recording_metadata = {}
    if onnx and enabled(env.cfg):
        import numpy as np
        if parity_histories is None:
            raise ValueError("Combined ONNX export requires --parity_histories from the estimator screen")
        with np.load(parity_histories, allow_pickle=False) as recording:
            filtered = bool(task_metadata.get('quiet_stand_filter'))
            if bool(recording.get('quiet_stand_filter', False)) != filtered:
                raise ValueError("Parity histories must use the exported policy's quiet-stand filter setting")
            phase = task_metadata.get('phase', {})
            mode = phase.get('observation_mode')
            if mode and ('clock_mode' in recording or 'posture_gate_rad' in phase):
                if (str(recording.get('clock_mode', '')) != mode or not np.array_equal(
                        np.asarray(recording.get('posture_gate_rad', []), dtype=np.float32),
                        np.asarray(phase.get('posture_gate_rad', []), dtype=np.float32))):
                    raise ValueError("Parity histories must use the exported policy's clock mode and hip thresholds")
                recording_metadata.update(clock_mode=mode, posture_gate_rad=phase.get('posture_gate_rad', []))
            if filtered:
                recording_metadata['quiet_stand_filter'] = True
            leg_weight = task_metadata.get('leg_velocity_filter', 0.)
            if float(recording.get('leg_velocity_filter', 0.)) != leg_weight:
                raise ValueError("Parity histories must use the exported policy's leg velocity filter")
            if leg_weight:
                recording_metadata['leg_velocity_filter'] = leg_weight
            if getattr(runner, "checkpoint_path", None):
                checkpoint_hash = sha256(runner.checkpoint_path)
            if isinstance(bounds, list):
                history = _validated_action_history(recording, env, bounds, checkpoint_hash)
                recording_metadata.update(action_bound=bounds, checkpoint_sha256=checkpoint_hash,
                                          velocity_source="estimated")
            else:
                history = recording['histories']
            reset, reset_frames = recording['reset'], recording['reset_frames']
    path.mkdir(parents=True, exist_ok=True)
    actor = runner.alg.get_policy().as_jit().cpu().eval()
    policy = BoundedPolicy(
        actor,
        float(env.cfg.normalization.clip_observations),
        bounds,
    ).eval()
    torch.jit.script(policy).save(str(path / "policy_1.pt"))
    contract = {
        "observation_dim": env.num_obs,
        "action_dim": env.num_actions,
        "joint_order": env.joint_names,
        "control_type": env.cfg.control.control_type,
        "action_scale": env.action_scale[0].tolist(),
        "default_joint_angles": env.default_dof_pos[0].tolist(),
        "nominal_kp": env.base_p_gains.tolist(),
        "nominal_kd": env.base_d_gains.tolist(),
        "effort_limits": env.torque_limits.tolist(),
        "joint_velocity_limits": env.dof_vel_limits.tolist(),
        "checkpoint": str(getattr(runner, "checkpoint_path", None)),
        "action_bound": bounds,
        "policy_dt": env.dt,
        "physics_dt": env.cfg.sim.dt,
        "observation_normalization": "embedded",
        "quaternion_convention": "wxyz",
        "observation_order": [
            "body_linear_velocity",
            "body_angular_velocity",
            "projected_gravity",
            "body_velocity_command",
            "joint_position_error",
            "joint_velocity",
            "previous_clipped_action",
        ],
        "observation_scales": {
            "lin_vel": env.obs_scales.lin_vel,
            "ang_vel": env.obs_scales.ang_vel,
            "dof_pos": env.obs_scales.dof_pos,
            "dof_vel": env.obs_scales.dof_vel,
        },
    }
    contract.update(task_metadata)
    source_path = getattr(runner, 'source_config_path', None)
    if source_path is not None:
        source_config = Path(source_path)
        contract['source_config_sha256'] = hashlib.sha256(source_config.read_bytes()).hexdigest()
        shutil.copyfile(source_config, path / 'training_config.yaml')
    if (enabled(env.cfg) or 'posture_gate_rad' in task_metadata.get('phase', {})
            or 'trained' in task_metadata.get('command_envelope', {})):  # Ships limit_command.
        shutil.copyfile(Path(__file__).with_name('deployment_history.py'), path / 'deployment_history.py')
    if enabled(env.cfg):
        from robot_gym.utils.helpers import class_to_dict
        import numpy as np
        from robot_gym.utils.diagnostics import source_identity
        identity = source_identity(Path(__file__).resolve().parents[2])
        combined = deployment_policy(runner, env)
        spec = env.velocity_estimator_spec()
        live = set(spec["live_feature_indices"])
        sensors, controller = [], []
        slots = [""] * env.num_obs
        for slot, axis in zip(spec["velocity_indices"], "xyz"):
            slots[slot] = f"body_linear_velocity_{axis}"
        for field in spec["fields"]:
            indices = set(range(field["start"], field["stop"]))
            if indices - live:
                sensors.append(field["name"])
            if indices & live:
                controller.append(field["name"])
            for i in indices:
                slots[spec["feature_indices"][i]] = f"{field['name']}[{i - field['start']}]"
        if "observation_order" not in task_metadata:
            contract["observation_order"] = slots
        torch.jit.script(combined).save(str(path / "estimated_policy.pt"))
        contract['combined_torchscript_sha256'] = hashlib.sha256((path / 'estimated_policy.pt').read_bytes()).hexdigest()
        code_files = sorted((Path(__file__).parents[1]).rglob('*.py'))
        digest = hashlib.sha256()
        for source in code_files:
            digest.update(source.relative_to(Path(__file__).parents[1]).as_posix().encode())
            digest.update(source.read_bytes())
        contract['source_python_tree_sha256'] = digest.hexdigest()
        contract.update(interface_version=4 if isinstance(bounds, list) else 3, inference_path="estimated velocity from startup",
            external_input={"name": "history", "shape": ["batch", env.cfg.velocity_estimator['history_length'],
                            len(spec['feature_indices'])], "dtype": "float32"},
            outputs=["clipped_actions", "velocity_m_s"],
            estimator={"configuration": env.cfg.velocity_estimator, "features": spec,
                "normalization": "fixed feature_mean/std embedded before MLP; initialized from parent actor statistics when available",
                "history": "Oldest to newest. Pad with the first measured frame on reset. Append once per policy boundary. Refresh only the newest live_feature_indices on controller changes.",
                "span_s": (env.cfg.velocity_estimator['history_length'] - 1) * env.dt,
                "target_timestamp": "current policy boundary even if sensor channels are delayed/held",
                "startup": "no simulator-velocity bootstrap; estimator used at first action",
                "sensor_timing_status": ("Quiet scatter, gyro offsets and sampling cadence measured; moving errors and transport delay remain uncertain"
                                         if getattr(env.cfg.noise, "quiet_trace", None) else
                                         "simulation assumptions; hardware timestamps, bias, delay and filtering are unmeasured"),
                "required_sensors": sensors,
                "controller_state": controller},
            actor_tensor_sha256=tensor_hash(runner.alg.actor.state_dict()),
            estimator_tensor_sha256=tensor_hash(runner.alg.estimator.state_dict()),
            stage_counters=runner.alg.stage_counts,
            runtime={name: importlib.metadata.version(name) for name in ('torch', 'genesis-world', 'rsl-rl-lib')},
            source_head=identity['head'],
            source_dirty=None if identity['status'] is None else bool(identity['status']),
            validation_status="simulation/export screen only; no demonstrated sim2real")
        velocity = contract.setdefault('velocity', {})
        velocity.update(source='learned from measured history', target=spec['target'],
                        actor_indices=spec['velocity_indices'], scale=spec['velocity_scale'])
        (path / 'runtime_config.json').write_text(json.dumps(class_to_dict(env.cfg), indent=2), encoding='utf-8')
        if onnx:
            screen = Path(parity_histories).with_name('metrics.json')
            if screen.exists():
                summary = json.loads(screen.read_text(encoding='utf-8'))
                definition = summary.get('definition', {})
                if (checkpoint_hash and definition.get('checkpoint_sha256') == checkpoint_hash and
                        bool(definition.get('quiet_stand_filter')) == bool(contract.get('quiet_stand_filter')) and
                        definition.get('leg_velocity_filter', 0.) == contract.get('leg_velocity_filter', 0.) and
                        definition.get('simulated_leg_drive') == contract.get('simulated_leg_drive')):
                    contract['simulation_screen'] = {key: summary[key] for key in
                        ('definition', 'comparisons', 'passed', 'qualification') if key in summary}
                    contract['simulation_screen']['metrics_sha256'] = hashlib.sha256(screen.read_bytes()).hexdigest()
                    shutil.copyfile(screen, path / 'screen_metrics.json')
            # Bind reference outputs to THIS model, not the rollout's outer run label.
            expected = [[], []]
            scripted = torch.jit.load(str(path / 'estimated_policy.pt')).eval()
            with torch.no_grad():
                for start in range(0, len(history), 256):
                    inputs = torch.from_numpy(history[start:start+256]).float()
                    eager = combined(inputs)
                    for i, (a, b) in enumerate(zip(eager, scripted(inputs))):
                        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
                        expected[i].append(a.numpy())
            np.savez_compressed(path / 'parity_samples.npz', histories=history, reset=reset,
                                reset_frames=reset_frames,
                                expected_actions=np.concatenate(expected[0]),
                                expected_velocity=np.concatenate(expected[1]), **recording_metadata)
            torch.onnx.export(combined, (torch.from_numpy(history[:1]).float(),), str(path / 'policy.onnx'),
                input_names=['history'], output_names=['clipped_actions', 'velocity_m_s'],
                dynamic_axes={'history': {0: 'batch'}, 'clipped_actions': {0: 'batch'}, 'velocity_m_s': {0: 'batch'}},
                opset_version=17, dynamo=False)
            contract['onnx_parity'] = validate_onnx(combined, path / 'policy.onnx', history)
            contract['onnx_parity']['recording_sha256'] = hashlib.sha256(Path(parity_histories).read_bytes()).hexdigest()
            contract['onnx_sha256'] = hashlib.sha256((path / 'policy.onnx').read_bytes()).hexdigest()
    elif onnx:
        torch.onnx.export(policy, (torch.zeros(1, env.num_obs, device='cpu'),), str(path / 'policy.onnx'),
            input_names=['observations'], output_names=['clipped_actions'],
            dynamic_axes={'observations': {0: 'batch'}, 'clipped_actions': {0: 'batch'}}, opset_version=17, dynamo=False)
    if env.cfg.control.armature is not None:
        from robot_gym.utils.diagnostics import joint_dynamics, write_json
        contract["actor_sha256"] = sha256(path / "policy_1.pt")
        contract["checkpoint_sha256"] = checkpoint_hash or sha256(runner.checkpoint_path)
        write_json(path / "runtime_dynamics.json", joint_dynamics(env.robot, env.joint_names))
    (path / "contract.json").write_text(json.dumps(contract, indent=2), encoding='utf-8')
    return policy
