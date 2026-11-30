"""GPU regression of the registered tasks and physical Go2-W randomization."""

import json
import torch
import genesis as gs
from robot_gym.envs import *  # noqa: F401,F403
from robot_gym.utils import get_args, task_registry


def check_selective_handover(env):
    env.set_fixed_command((0., 0., 0.))
    env.reset_kind_override = torch.full_like(env.all_env_ids, 2)
    history = env.sensor_history.history[1:].clone()
    phase = env.phase[1:].clone()
    delays = env.action_history[1:].clone()
    steps = env.episode_length_buf[1:].clone()
    tick = env.common_step_counter
    fields = ("foot_contacts", "foot_normal_force", "base_contact", "nonfoot_contact_count",
              "wheel_normal_force", "loaded_wheels", "wheel_contact_lateral_speed", "wheel_clearance")
    preserved = {name: getattr(env, name)[1:].clone() for name in fields}
    env.reset_idx(env.all_env_ids[:1])
    env._refresh_after_reset(env.all_env_ids[:1])
    fast = {name: getattr(env, name).clone() for name in fields}
    for name in fields:
        torch.testing.assert_close(fast[name][1:], preserved[name], rtol=0., atol=0.)
    env._update_robot_state()  # Compare every row with a new native manifold query.
    for name in fields:
        torch.testing.assert_close(fast[name], getattr(env, name))
    env.compute_observations()
    assert tick == env.common_step_counter and env.phase[0] == 0.
    assert env.reset_kind[0] == 2 and not env.action_history[0].any()
    assert not env.recovering[0] and not env.actions[0].any()
    assert .20 <= (env.dof_pos[0, env.hip_indices] - env.default_dof_pos[0, env.hip_indices]).abs().max() <= .30
    first = env.sensor_history.history[0]
    torch.testing.assert_close(first, first[-1].expand_as(first), atol=0., rtol=0.)
    torch.testing.assert_close(first[-1], env.obs_buf[0, 3:], atol=0., rtol=0.)
    torch.testing.assert_close(env.sensor_history.history[1:], history, atol=0., rtol=0.)
    torch.testing.assert_close(env.action_history[1:], delays, atol=0., rtol=0.)
    torch.testing.assert_close(env.phase[1:], phase, atol=0., rtol=0.)
    torch.testing.assert_close(env.episode_length_buf[1:], steps)


def smoke(args):
    cfg, _ = task_registry.get_cfgs(args.task)
    cfg.env.num_envs = args.num_envs or 8
    if args.seed is not None:
        cfg.seed = args.seed
    if args.task == "go2w" and cfg.env.num_envs < 2:
        raise ValueError("Go2-W friction smoke needs at least two environments")
    if args.task == "go2w":
        from robot_gym.utils.velocity_estimator import default_config
        cfg.velocity_estimator = default_config()
        cfg.env.capture_transitions = True
    cfg.sim.performance_mode = False
    cfg.noise.add_noise = False
    cfg.init_state.joint_position_noise = 0.0
    cfg.init_state.joint_velocity_noise = 0.0
    cfg.init_state.orientation_noise = (0.0, 0.0, 0.0)
    cfg.init_state.linear_velocity_noise = cfg.init_state.angular_velocity_noise = 0.0
    # Isolate the wrench test from mass/COM/gain differences. Friction remains randomized.
    cfg.domain_rand.randomize_base_mass = False
    cfg.domain_rand.randomize_com = False
    cfg.domain_rand.randomize_kp = False
    cfg.domain_rand.randomize_kd = False
    cfg.domain_rand.randomize_action_delay = False
    cfg.domain_rand.push_robots = False
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
    env.command_resampling_enabled = False
    env.commands.zero_()
    if args.task == "go2w" and env.current_terrain_type == "mild":
        env.terrain_reset_kind[:] = env.all_env_ids % len(env.terrain_starts)
        env.reset_kind_override = env.all_env_ids % 3
        env.reset()
        pos = env.robot.get_pos()
        height, normal = env.terrain_surface(pos[:, :2])
        torch.testing.assert_close(height, env.ground_floor_entity.get_terrain_height(pos[:, None, :2])[:, 0])
        # Sample inside both collision triangles and recover their gradients from Genesis heights.
        cell = ((pos[:, :2] - env.terrain_origin[:2]) / env.terrain_spacing).floor()
        uv = pos.new_tensor([[.2, .3], [.8, .7]])
        probe = env.terrain_origin[:2] + (cell[:, None] + uv) * env.terrain_spacing
        z, normals = env.terrain_surface(probe)
        ground = env.ground_floor_entity.get_terrain_height
        native_z = ground(probe)
        torch.testing.assert_close(z, native_z)
        delta = env.terrain_spacing / 16
        dx = (ground(probe + pos.new_tensor([delta, 0])) - native_z) / delta
        dy = (ground(probe + pos.new_tensor([0, delta])) - native_z) / delta
        torch.testing.assert_close(-normals[..., :2] / normals[..., 2:], torch.stack((dx, dy), -1),
                                   atol=3e-5, rtol=1e-4)
        from robot_gym.utils.diagnostics import cylinder_clearance
        vertical_gap = cylinder_clearance(env.foot_pos, env.robot.get_links_quat(env.foot_link_indices_local),
                                          *env.wheel_geometry, surface=env.terrain_surface, vertical=True)
        torch.testing.assert_close(vertical_gap.amin(1), torch.full_like(height, .003), atol=1e-4, rtol=0.)
        torch.testing.assert_close(env.terrain_kind, env.terrain_reset_kind)
    action = torch.zeros((env.num_envs, env.num_actions), device=env.device)
    for _ in range(100):
        obs, reward, done, _ = env.step(action)
        assert obs["policy"].shape == (env.num_envs, cfg.env.num_observations)
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
        assert torch.isfinite(env.torques).all()
    report = {
        "task": args.task,
        "observation_shape": list(obs["policy"].shape),
        "standing_height": env.base_clearance.tolist(),
    }
    if args.task == "go2w":
        assert env.wheel_action_indices == [3, 7, 11, 15]
        assert env.foot_contacts[0].all(), "All cylinders should contact the flat floor at nominal stand"
        if env.current_terrain_type == "mild":
            report["terrain_starts"] = env.terrain_kind.tolist()
            report["surface_normals_at_reset"] = normal.tolist()
            assert torch.isfinite(env.wheel_contact_lateral_speed).all()
        assert env.friction_coefficients.std() > 0.01
        # Contact-pair coefficient is max of the two geometry coefficients after DR ratios.
        geoms = [g for link in env.ankle_links for g in link.geoms]
        ratios = env.sim.rigid_solver.get_geoms_friction_ratio([g.idx for g in geoms])
        coefficients = torch.stack([g.get_friction() for g in geoms])
        ground = env.ground_floor_entity.geoms[0].get_friction()
        effective = torch.maximum(ratios * coefficients, ground)
        torch.testing.assert_close(
            effective, env.friction_coefficients.expand_as(effective)
        )
        report["effective_wheel_friction"] = effective.tolist()
        assert effective.std() > 0.01
        # Verify that a selective reset preserves the environment's actual randomized friction.
        other_pos = env.robot.get_pos()[1:].clone()
        other_q = env.robot.get_dofs_position(env.joint_dof_idx)[1:].clone()
        env.reset_idx(torch.tensor([0], device=env.device))
        torch.testing.assert_close(env.robot.get_pos()[1:], other_pos, atol=0., rtol=0.)
        torch.testing.assert_close(env.robot.get_dofs_position(env.joint_dof_idx)[1:], other_q, atol=0., rtol=0.)
        restored = env.sim.rigid_solver.get_geoms_friction_ratio([g.idx for g in geoms])
        torch.testing.assert_close(restored, ratios)
        for _ in range(100):
            env.step(action)
        baseline = env.base_lin_vel.clone()
        env.push_force[0, 0, 0] = 40.0
        env.push_steps_left[0] = round(0.15 / cfg.sim.dt)
        kp = env.robot.get_dofs_kp(env.joint_dof_idx).clone()
        kv = env.robot.get_dofs_kv(env.joint_dof_idx).clone()
        displacement = env.base_pos.clone()
        for _ in range(8):
            env.step(action)
        dv = env.base_lin_vel[0, 0] - baseline[0, 0]
        report["push_delta_vx"] = float(dv)
        report["push_displacement_x"] = float(env.base_pos[0, 0] - displacement[0, 0])
        assert abs(dv) > 0.01, "Known base wrench must cause measurable motion"
        assert env.push_steps_left[0] == 0
        torch.testing.assert_close(kp, env.robot.get_dofs_kp(env.joint_dof_idx))
        torch.testing.assert_close(kv, env.robot.get_dofs_kv(env.joint_dof_idx))
        # Compare all rows at the last integrated boundary, including terminal stress cases.
        state = env.transition_state
        predicted = (
            env.base_p_gains * (env.default_dof_pos - state["dof_pos"])
            - env.base_d_gains * state["dof_vel"]
        )
        predicted[:, env.v_control_mask] = (
            -env.base_d_gains[env.v_control_mask] * state["dof_vel"][:, env.v_control_mask]
        )
        torch.testing.assert_close(
            state["torques"],
            predicted.clamp(-env.torque_limits, env.torque_limits),
            atol=2e-4,
            rtol=2e-4,
        )
    if args.task == "go2w":
        env.step(torch.full_like(action, 2.0))
        assert env.actions.abs().max() == 1.0
        check_selective_handover(env)
        report["selective_handover_history"] = "passed"
    print(json.dumps(report, indent=2), flush=True)
    gs.destroy()
    print("SMOKE PASS; clean shutdown", flush=True)


if __name__ == "__main__":
    smoke(get_args())
