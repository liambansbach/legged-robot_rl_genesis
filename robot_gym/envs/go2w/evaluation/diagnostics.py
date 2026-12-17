"""Go2-W reference checks and optional wheel/control measurements.

Ordinary replay restores complete saved configurations before these measurements.
"""

from pathlib import Path
import numpy as np
import torch

from robot_gym.utils.diagnostics import (
    wheel_cylinders, summed_normal_force,
    contact_solver_settings, cylinder_clearance, heading_wxyz,
)


def check_continuation_output(checkpoint, output):
    parent, output = Path(checkpoint).resolve().parent, Path(output).resolve()
    if output == parent or parent in output.parents:
        raise ValueError(
            f"Continuation output must be separate from its parent run: {output}"
        )
    if output.exists():
        raise ValueError(f"Continuation output must be fresh: {output}")

def comparison_actor(filename, target):
    """Only swap actors between identical observation and actuator interfaces."""
    import yaml
    from ..go2w_config import action_limits, restore_saved_config
    from robot_gym.utils.diagnostics import sha256
    from robot_gym.utils.helpers import class_to_dict

    checkpoint = Path(filename).resolve(strict=True)
    config_path = checkpoint.with_name("config.yaml")
    source, _ = restore_saved_config(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    fields = ("asset.joint_names", "asset.sha256", "init_state.default_joint_angles", "normalization",
              "control.action_scale", "control.control_type", "control.decimation", "sim.dt")
    for field in fields:
        a, b = source, target
        for key in field.split("."):
            a, b = getattr(a, key), getattr(b, key)
        if class_to_dict(a) != class_to_dict(b):
            raise ValueError(f"Incompatible comparison actor: {field}. Evaluate each with its own controller.")
    if (action_limits(source, source.asset.joint_names) != action_limits(target, target.asset.joint_names)
            or any(source.phase_guidance[k] != target.phase_guidance[k]
                   for k in ("period_s", "stance_fraction", "offsets"))):
        raise ValueError("Incompatible comparison actor limits or clock")
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                source_config=str(config_path), source_config_sha256=sha256(config_path),
                source_config_version=source.config_version, source_kp=source.control.stiffness,
                source_kd=source.control.damping, phase_observation_mode=source.phase_observation_mode,
                posture_gate_rad=source.phase_guidance.get('posture_gate_rad'))


class PhysicsDiagnostics:
    """No sampling, state writes, rewards or policy calls. Attached explicitly after build."""

    def __init__(self, env):
        self.env = env
        self.geometry = wheel_cylinders(
            env.urdf_reader.robot_file_path_absolute,
            env.cfg.asset.foot_link_names,
            env.device,
        )
        self.substep_forces = []
        self.normal_force = None

    def begin_step(self, raw_actions):
        self.raw_actions = raw_actions.detach().clone()
        self.substep_forces.clear()

    def after_substep(self):
        self.substep_forces.append(
            self.env.robot.get_dofs_control_force(self.env.joint_dof_idx).clone()
        )

    def contacts(self, contacts):
        self.normal_force = summed_normal_force(contacts, self.env.foot_link_indices)

    def capture(self):
        e = self.env
        q = e.robot.get_links_quat(e.foot_link_indices_local)
        scaled = e.applied_actions * e.action_scale
        leg_targets = (
            e.default_dof_pos[:, e.leg_action_indices] + scaled[:, e.leg_action_indices]
        )
        wheel_limit = e.dof_vel_limits[e.wheel_action_indices].clamp(
            max=e.cfg.control.wheel_velocity_target_limit
        )
        result = {
            "raw_actions": self.raw_actions.clone(),
            "applied_actions": e.applied_actions.clone(),
            "leg_position_targets": leg_targets,
            "wheel_velocity_targets": scaled[:, e.wheel_action_indices].clamp(
                -wheel_limit, wheel_limit
            ),
            "control_torques": e.torques.clone(),
            "control_torques_substep_max_abs": torch.stack(self.substep_forces)
            .abs()
            .amax(dim=0),
            "summed_normal_ground_force": self.normal_force.clone(),
            "wheel_clearance": cylinder_clearance(e.foot_pos, q, *self.geometry,
                                                  surface=getattr(e, 'terrain_surface', None)),
            "base_quat_wxyz": e.base_quat.clone(),
            "wheel_link_quat_wxyz": q.clone(),
            "base_heading": heading_wxyz(e.base_quat),
            "base_position": e.base_pos.clone(),
            "dof_position": e.dof_pos.clone(),
            "dof_velocity": e.dof_vel.clone(),
            "base_linear_velocity_body": e.base_lin_vel.clone(),
            "base_angular_velocity_body": e.base_ang_vel.clone(),
        }
        return result

def loaded_properties(env):
    """Read actual solver properties, not configured or sampled intent."""
    robot = env.robot
    geoms = [g for link in env.ankle_links for g in link.geoms]
    ratios = env.sim.rigid_solver.get_geoms_friction_ratio([g.idx for g in geoms])
    wheel = torch.stack([g.get_friction() for g in geoms])
    ground = env.ground_floor_entity.geoms[0].get_friction()
    result = {
        "contact_solver": contact_solver_settings(env.sim.rigid_solver),
        "mass": robot.get_links_mass().clone(),
        "com_local": robot.get_links_COM().clone(),
        "inertia_local": robot.get_links_inertia().clone(),
        "kp": robot.get_dofs_kp(env.joint_dof_idx).clone(),
        "kv": robot.get_dofs_kv(env.joint_dof_idx).clone(),
        "wheel_friction_ratio": ratios.clone(),
        "wheel_geometry_friction": wheel.clone(),
        "ground_geometry_friction": ground.clone(),
        "effective_friction": torch.maximum(ratios * wheel, ground).clamp_min(0.01),
        "friction_rule": "Genesis collider/contact.py: max(wheel geometry friction * ratio, ground geometry friction * ratio, 0.01); ground ratio=1",
    }
    if env.cfg.control.armature is not None:
        for field in ("armature", "stiffness", "damping", "frictionloss"):
            result[field] = getattr(robot, "get_dofs_" + field)(env.joint_dof_idx).clone()
    return result


def summarize(
    data, commands, done, dt, transition, leg_ids, limits, default_pos, target_span
):
    """Per-condition outcomes kept alongside survivor-only errors; units remain explicit."""
    velocity = np.concatenate(
        (
            data["base_linear_velocity_body"][..., :2],
            data["base_angular_velocity_body"][..., 2:3],
        ),
        axis=-1,
    )
    result = []
    for i in range(done.shape[1]):
        fallen = bool(done[:, i].any())
        end = int(np.flatnonzero(done[:, i])[0] + 1) if fallen else len(done)
        support = data["foot_contacts"][:end, i]
        final = slice(max(0, end - round(2 / dt)), end)
        target = data["leg_position_targets"][final, i]
        margin = target_span[leg_ids] - np.abs(target - default_pos[leg_ids])
        item = {
            "fell": fallen,
            "reset_count": int(done[:, i].sum()),
            "nonwheel_ground_contact_steps": int(
                (data["nonfoot_contact_count"][:end, i] > 0).sum()
            )
            if "nonfoot_contact_count" in data
            else None,
            "measurement_end_step_exclusive": end,
            "physical_summary_window": "Up to first fall inclusive; final window is its last <=2 seconds",
            "absolute_world_xyz_displacement_m": np.abs(
                data["base_position"][end - 1, i] - data["base_position"][0, i]
            ).tolist(),
            "survivor_velocity_rmse_vx_vy_yaw": None
            if fallen
            else np.sqrt(((velocity[:, i] - commands) ** 2).mean(axis=0)).tolist(),
            "final_velocity_all_six_axes": np.r_[
                data["base_linear_velocity_body"][final, i].mean(axis=0),
                data["base_angular_velocity_body"][final, i].mean(axis=0),
            ].tolist(),
            "unloaded_wheel_sample_fraction": float((~support).mean()),
            "any_wheel_unloaded_fraction": float((~support).any(axis=-1).mean()),
            "geometric_clearance_min_max_m": [
                float(data["wheel_clearance"][:end, i].min()),
                float(data["wheel_clearance"][:end, i].max()),
            ],
            "geometric_gap_gt_1mm_wheel_sample_fraction": float(
                (data["wheel_clearance"][:end, i] > 0.001).mean()
            ),
            "final_mean_normal_ground_force_N": data["summed_normal_ground_force"][
                final, i
            ]
            .mean(axis=0)
            .tolist(),
            "final_mean_control_torque_Nm": data["control_torques"][final, i]
            .mean(axis=0)
            .tolist(),
            "all_substeps_peak_abs_control_torque_Nm": data[
                "control_torques_substep_max_abs"
            ][:end, i]
            .max(axis=0)
            .tolist(),
            "torque_limit_margin_Nm": (
                limits - data["control_torques_substep_max_abs"][:end, i].max(axis=0)
            ).tolist(),
            "final_leg_target_offset_margin_rad": margin.min(axis=0).tolist(),
            "final_leg_position_error_rad": (
                data["dof_position"][final, i][:, leg_ids] - default_pos[leg_ids]
            )
            .mean(axis=0)
            .tolist(),
            "final_height_m": float(data.get("base_clearance", data["base_position"][..., 2])[final, i].mean()),
            "post_stop_absolute_drift": None,
        }
        if transition is not None and not fallen:
            # Boundary is the state immediately before the first zero command.
            pos = data["base_position"][transition - 1 :, i]
            heading = np.unwrap(data["base_heading"][transition - 1 :, i])
            item["post_stop_absolute_drift"] = {
                "absolute_world_xyz_m": np.abs(pos[-1] - pos[0]).tolist(),
                "xy_displacement_m": float(np.linalg.norm(pos[-1, :2] - pos[0, :2])),
                "xy_path_length_m": float(
                    np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum()
                ),
                "absolute_heading_rad": float(abs(heading[-1] - heading[0])),
                "heading_total_variation_rad": float(np.abs(np.diff(heading)).sum()),
            }
        result.append(item)
    return result
