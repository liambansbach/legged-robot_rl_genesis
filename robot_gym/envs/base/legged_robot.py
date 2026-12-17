import numpy as np
import logging
logging.getLogger("genesis").propagate = False

import torch
from robot_gym.utils.math import gs_rand_float
from robot_gym.utils.urdf_reader import URDFReader
from robot_gym.utils.debug import VelocityArrowVisualizer

import genesis as gs
from genesis import Scene
from genesis.utils.geom import quat_to_xyz, transform_by_quat, inv_quat, xyz_to_quat, transform_quat_by_quat

from robot_gym.envs.base.base_task import BaseTask
from robot_gym.utils.helpers import class_to_dict
from .legged_robot_config import LeggedRobotCfg
from robot_gym.utils.terrain import build_terrain_spec, heightfield_surface

class LeggedRobot(BaseTask):
    """Shared locomotion loop, motor controls, contact state, resets and rewards."""

    def __init__(self, cfg: LeggedRobotCfg, sim_params, sim_device, headless):
        """Build a batched Genesis task with mixed position/velocity actuators."""
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = False

        # get robot info from urdf and update asset-config accordingly
        self.urdf_reader = URDFReader(robot_file_name=self.cfg.asset.robot_file)
        expected_joints = self.cfg.asset.joint_names
        if expected_joints is not None and list(expected_joints) != self.urdf_reader.joint_names:
            raise ValueError("Saved/configured joint order differs from the selected asset")
        self.validate_asset()
        print(f"Simulated asset: {self.urdf_reader.robot_file_path_absolute}", flush=True)

        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, sim_device, headless)

        self._enable_required_batching_for_domain_rand()

        self.create_sim()

        self._init_buffers()

        from robot_gym.utils.velocity_estimator import enabled, SensorHistory
        self.sensor_history = None
        if enabled(self.cfg):
            self.sensor_history = SensorHistory(self.num_envs, self.velocity_estimator_spec(),
                                                self.cfg.velocity_estimator, self.device,
                                                training=not getattr(self.cfg.env, 'play_mode', False))
            self.velocity_target = self.base_lin_vel.clone()

        self._prepare_reward_function()

    def _parse_cfg(self, cfg):
        self.dt = cfg.control.decimation * self.sim_params.dt
        self.obs_scales = cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(cfg.rewards.scales)
        self.command_ranges = class_to_dict(cfg.commands.ranges)


        self.max_episode_length_s = cfg.env.episode_length_s
        self.max_episode_length = int(np.ceil(self.max_episode_length_s / self.dt))

    def _enable_required_batching_for_domain_rand(self):
        """Enable per-environment parameter storage before Genesis builds the solver."""
        dr = self.cfg.domain_rand

        needs_dof_batching = (
            dr.randomize_kp
            or dr.randomize_kd
            or dr.randomize_armature
        )

        needs_link_batching = dr.randomize_base_mass or dr.randomize_com

        if needs_dof_batching:
            self.cfg.sim.batch_dofs_info = True

        if needs_link_batching:
            self.cfg.sim.batch_links_info = True

    def create_sim(self):
        """Build the Genesis scene, collision surface and robot instances."""
        self._create_genesis_scene()
        self._create_ground_plane()
        self._create_envs()

    def _create_genesis_scene(self):
        """ Initializes the genesis scene with the provided configuration"""

        rigid_overrides = {}
        if self.cfg.sim.integrator is not None:
            rigid_overrides["integrator"] = getattr(gs.integrator, self.cfg.sim.integrator)

        self.sim: Scene = Scene(
            show_viewer=not self.headless,
            sim_options=gs.options.SimOptions(
                dt=self.cfg.sim.dt,
                substeps=self.cfg.sim.substeps,
                gravity=self.cfg.sim.gravity,
            ),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=self.cfg.viewer.max_fps,
                camera_pos=self.cfg.viewer.pos,
                camera_lookat=self.cfg.viewer.lookat,
                camera_fov=self.cfg.viewer.fov,
            ),
            rigid_options=gs.options.RigidOptions(
                **rigid_overrides,
                constraint_solver=gs.constraint_solver.Newton,
                iterations=self.cfg.sim.iterations,
                ls_iterations=self.cfg.sim.ls_iterations,
                friction_cone=getattr(gs.friction_cone, self.cfg.sim.friction_cone),
                impratio=getattr(self.cfg.sim, "impratio", None),
                contact_resolution=getattr(gs.contact_resolution, self.cfg.sim.contact_resolution),
                constraint_timeconst=self.cfg.sim.constraint_timeconst,
                enable_multi_contact=self.cfg.sim.enable_multi_contact,
                enable_rolling_friction=self.cfg.sim.enable_rolling_friction,
                enable_torsional_friction=self.cfg.sim.enable_torsional_friction,
                enable_collision=self.cfg.sim.enable_collision,
                enable_joint_limit=self.cfg.sim.enable_joint_limit,
                enable_self_collision=self.cfg.sim.enable_self_collision,
                batch_links_info=self.cfg.sim.batch_links_info,
                batch_dofs_info=self.cfg.sim.batch_dofs_info,
            ),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=self.cfg.viewer.ref_env,
                show_world_frame=self.cfg.viewer.show_world_frame,
            ),
            profiling_options=gs.options.ProfilingOptions(
                show_FPS=False,
            ),
        )

    def _create_ground_plane(self):
        """
        Adds the configured terrain to the simulation.
        All terrain selection and generation logic lives in robot_gym.utils.terrain.
        """
        terrain_spec = build_terrain_spec(self.cfg.terrain)

        self.current_terrain_type = terrain_spec.terrain_type
        self.terrain_metadata = terrain_spec.metadata
        self.terrain_subterrain_types = terrain_spec.subterrain_types

        self.ground_floor_entity = self.sim.add_entity(
            terrain_spec.morph,
            surface=terrain_spec.surface,
            material=gs.materials.Rigid(friction=self.cfg.sim.ground_friction,
                sdf_max_res=self.terrain_metadata.get("sdf_max_res", 128),
                friction_rolling=self.cfg.sim.friction_rolling,
                friction_torsional=self.cfg.sim.friction_torsional),
        )
        if terrain_spec.terrain_type != "plane":
            ground = self.ground_floor_entity
            if "mesh_color" in self.terrain_metadata:
                for geom in ground.vgeoms:
                    geom.vmesh.set_color(self.terrain_metadata["mesh_color"])
            self.height_samples = torch.as_tensor(ground.terrain_hf, device=self.device)
            self.terrain_origin = self.height_samples.new_tensor(terrain_spec.morph.pos)
            self.terrain_spacing = float(ground.terrain_scale[0])
            cells = self.height_samples.new_tensor(self.height_samples.shape) - 1
            self.terrain_upper_xy = self.terrain_origin[:2] + cells * self.terrain_spacing
        if terrain_spec.spawn_centers:
            self.terrain_probabilities = self.height_samples.new_tensor(terrain_spec.spawn_probabilities)
            self.terrain_starts = self.height_samples.new_tensor(tuple(terrain_spec.spawn_centers.values()))
            widths = terrain_spec.spawn_half_widths
            self.terrain_spawn_widths = None if widths is None else self.height_samples.new_tensor(widths)
            self.terrain_kind = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            patch = getattr(self.cfg.terrain, "reset_patch", None)
            kind = -1 if patch is None else tuple(terrain_spec.spawn_centers).index(patch)
            self.terrain_reset_kind = torch.full_like(self.terrain_kind, kind)

    def terrain_surface(self, xy):
        """Privileged world elevation and upward unit normal, never substituted for gravity."""
        if getattr(self, "height_samples", None) is None:
            height = torch.zeros_like(xy[..., 0])
            return height, xy.new_tensor([0., 0., 1.]).expand(*height.shape, 3)
        return heightfield_surface(xy, self.height_samples, self.terrain_origin, self.terrain_spacing)

    def _create_envs(self):
        """Load the selected robot, preserving configured fixed contact links."""

        asset_path = self.urdf_reader.robot_file_path_absolute
        asset_file = self.urdf_reader.robot_file_name

        links_to_keep = self.cfg.asset.links_to_keep
        if links_to_keep is None:
            links_to_keep = self.cfg.asset.foot_link_names or []

        # Add robot entity to the simulation scene
        if self.urdf_reader.robot_file_format == "urdf":
            self.robot = self.sim.add_entity(
                gs.morphs.URDF(
                    file=str(asset_path),
                    fixed=False,
                    align=False,
                    pos=self.cfg.init_state.pos,
                    quat=self.cfg.init_state.rot,

                    # important for foot collision links connected via fixed joints
                    merge_fixed_links=self.cfg.asset.merge_fixed_links,
                    links_to_keep=list(links_to_keep),
                    **({"default_armature": self.cfg.asset.default_armature}
                       if self.cfg.asset.default_armature is not None else {}),
                ),
                material=gs.materials.Rigid(friction=1.0,
                    friction_rolling=self.cfg.sim.friction_rolling,
                    friction_torsional=self.cfg.sim.friction_torsional),
                visualize_contact=self.cfg.viewer.visualize_foot_contacts,
            )
            logging.info(f"URDF file {asset_file} loaded successfully.")
        elif self.urdf_reader.robot_file_format == "xml":
            self.robot = self.sim.add_entity(
                gs.morphs.MJCF(
                    file = str(asset_path),
                    fixed = False,
                    pos = self.cfg.init_state.pos,
                    quat = self.cfg.init_state.rot,

                    # important for foot collision links connected via fixed joints
                    merge_fixed_links=self.cfg.asset.merge_fixed_links,
                    links_to_keep=list(links_to_keep),
                ),
                material=gs.materials.Rigid(friction=1.0,
                    friction_rolling=self.cfg.sim.friction_rolling,
                    friction_torsional=self.cfg.sim.friction_torsional),
                visualize_contact=self.cfg.viewer.visualize_foot_contacts,
            )
            logging.info(f"XML file {asset_file} loaded successfully.")
        else:
            raise Exception("Neither 'URDF' nor 'XML' file was loaded. Therefore No robot is loaded into the simulation")


        # build genesis scene after adding all entities. -> Must be done before acquiring any tensor (e.g. forces, states, etc.)
        self.sim.build(n_envs=self.cfg.env.num_envs,
                       center_envs_at_origin=getattr(self.cfg.viewer, "center_envs_at_origin", True))

        if getattr(self.cfg.env, "capture_joint_dynamics", False):
            from robot_gym.utils.diagnostics import joint_dynamics
            self.joint_dynamics_after_build = joint_dynamics(
                self.robot, self.urdf_reader.joint_names
            )

        # randomize rigid body properties -> Domain randomization
        self._randomize_rigid_body_properties()

        # joint names exactly as they appear in robot file -> from the urdf reader file
        self.joint_names = list(self.urdf_reader.joint_names)

        self.cfg.asset.joint_names = list(self.joint_names)
        logging.info(f"Joint names: {self.joint_names}")
        print(f"Joint names: {self.joint_names}")

        #get index of each joint
        self.joint_dof_idx = [self.robot.get_joint(n).dofs_idx_local[0] for n in self.joint_names]

        # get number of dofs the robot has according to the urdf file
        self.num_dof = len(self.joint_names)
        self.num_actions = self.num_dof
        if self.cfg.env.num_actions != self.num_actions:
            raise ValueError(
                f"cfg.env.num_actions ({self.cfg.env.num_actions}) must match "
                f"the number of non-fixed robot joints ({self.num_actions})."
            )

        # get foot link names
        if not self.cfg.asset.foot_link_names:
            raise ValueError(
                "cfg.asset.foot_link_names must be set explicitly, e.g. "
                "['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']."
            )
        else:
            logging.info(f"Foot link names: {self.cfg.asset.foot_link_names}")
            self.ankle_links = [self.robot.get_link(n) for n in self.cfg.asset.foot_link_names]
            self.foot_link_indices_local = [link.idx_local for link in self.ankle_links]
            # get foot link indices (for contact calculations)
            self.foot_link_indices = torch.tensor(
                [link.idx for link in self.ankle_links],
                dtype=torch.long,
                device=self.device,
            )

        # get joint limits
        lower_lim, upper_lim = self.robot.get_dofs_limit(
            dofs_idx_local=self.joint_dof_idx
        )

        lower_lim = lower_lim.to(self.device)
        upper_lim = upper_lim.to(self.device)

        # If batch_dofs_info=True, Genesis may return shape (num_envs, num_dof).
        # Joint limits are not randomized per env, so keep one canonical per-DOF copy.
        if lower_lim.ndim == 2:
            lower_lim = lower_lim[0]
            upper_lim = upper_lim[0]

        if lower_lim.ndim != 1:
            raise RuntimeError(
                f"Unexpected joint limit shape: lower={lower_lim.shape}, upper={upper_lim.shape}"
            )

        logging.info(f"joint limits: lower: {lower_lim}, upper: {upper_lim}")
        self.dof_pos_limits = torch.stack([lower_lim, upper_lim], dim=1)


        # get force limits
        force_lower_lim, force_upper_lim = self.robot.get_dofs_force_range(
            dofs_idx_local=self.joint_dof_idx
        )

        force_upper_lim = force_upper_lim.to(self.device)

        # Same idea: torque limits are static per DOF.
        if force_upper_lim.ndim == 2:
            force_upper_lim = force_upper_lim[0]

        if force_upper_lim.ndim != 1:
            raise RuntimeError(
                f"Unexpected torque limit shape: upper={force_upper_lim.shape}"
            )

        logging.info(f"force limits: upper: {force_upper_lim}")
        self.torque_limits = force_upper_lim

        # Velocity limits follow the configured joint order.
        if self.cfg.control.dof_vel_limits is None:
            self.cfg.control.dof_vel_limits = self.urdf_reader.velocity_limits()
        self.dof_vel_limits = torch.tensor(
            self._expand_joint_cfg_value(self.cfg.control.dof_vel_limits, "dof_vel_limits"),
            dtype=torch.float,
            device=self.device,
        )

        # set PD gains
        self._build_pd_gains_from_cfg()
        self._set_pd_gains()
        self._set_motor_dynamics()

    def validate_asset(self):
        """Robot-specific geometry checks use this task's final parsed asset."""

    def _set_motor_dynamics(self):
        """Optional explicit motor dynamics; no changes to floating-base DOFs."""
        cfg, dr = self.cfg.control, self.cfg.domain_rand
        if cfg.armature is not None:
            if set(cfg.armature) != set(self.joint_names):
                raise ValueError("Armature must map exactly the actuated joint names")
            nominal = torch.tensor([cfg.armature[n] for n in self.joint_names], device=self.device)
            if cfg.armature_override is not None:
                nominal.fill_(cfg.armature_override)
            if not torch.isfinite(nominal).all() or (nominal < 0).any():
                raise ValueError("Armature values must be finite and nonnegative")
            self.armature_samples = nominal.expand(self.num_envs, -1).clone()
            if dr.randomize_armature:
                groups = dr.armature_groups
                names = [name for group in groups for name in group]
                bounds = torch.as_tensor(dr.armature_range, device=self.device, dtype=nominal.dtype)
                if bounds.shape == (2,):  # Historical runs used one absolute interval for every group.
                    bounds = bounds.expand(len(groups), 2)
                if bounds.shape != (len(groups), 2) or not torch.isfinite(bounds).all():
                    raise ValueError("Armature needs one finite [low, high] interval per group")
                low, high = bounds.unbind(dim=1)
                if sorted(names) != sorted(self.joint_names) or (low < 0).any() or (low > high).any():
                    raise ValueError("Armature needs ordered nonnegative bounds and disjoint complete joint groups")
                draws = low + (high - low) * torch.rand((self.num_envs, len(groups)), device=self.device)
                for i, group in enumerate(groups):
                    ids = [self.joint_names.index(name) for name in group]
                    self.armature_samples[:, ids] = draws[:, i:i+1]
            values = self.armature_samples if self.cfg.sim.batch_dofs_info else self.armature_samples[0]
            self.robot.set_dofs_armature(values, self.joint_dof_idx)
            torch.testing.assert_close(self.robot.get_dofs_armature(self.joint_dof_idx), values)
        elif dr.randomize_armature:
            raise ValueError("Armature randomization requires an explicit nominal mapping")
        for field in ("stiffness", "damping", "frictionloss"):
            value = getattr(cfg, "passive_" + field)
            if value is not None:
                passive = torch.tensor(self._expand_joint_cfg_value(value, field), device=self.device, dtype=torch.float)
                if not passive.isfinite().all() or (passive < 0).any():
                    raise ValueError(f"Passive {field} must be finite and nonnegative")
                if self.cfg.sim.batch_dofs_info:
                    passive = passive.expand(self.num_envs, -1).contiguous()
                getattr(self.robot, "set_dofs_" + field)(passive, self.joint_dof_idx)

    def _expand_joint_cfg_value(self, value, cfg_name):
        """Return one config value per joint while preserving scalar config behavior."""
        if isinstance(value, dict):
            missing = [name for name in self.joint_names if name not in value]
            if missing:
                raise KeyError(f"Missing {cfg_name} values for joints: {missing}")
            return [value[name] for name in self.joint_names]

        return [value for _ in self.joint_names]

    def _build_control_tensors(self):
        control_types = [
            str(value).upper()
            for value in self._expand_joint_cfg_value(self.cfg.control.control_type, "control_type")
        ]
        invalid = sorted(set(control_types) - {"P", "V", "T"})
        if invalid:
            raise NameError(f"Unknown controller type(s): {invalid}")

        self.action_scale = torch.tensor(
            self._expand_joint_cfg_value(self.cfg.control.action_scale, "action_scale"),
            dtype=torch.float,
            device=self.device,
        ).unsqueeze(0)

        self.p_control_mask = torch.tensor(
            [control_type == "P" for control_type in control_types],
            dtype=torch.bool,
            device=self.device,
        )
        self.v_control_mask = torch.tensor(
            [control_type == "V" for control_type in control_types],
            dtype=torch.bool,
            device=self.device,
        )
        self.t_control_mask = torch.tensor(
            [control_type == "T" for control_type in control_types],
            dtype=torch.bool,
            device=self.device,
        )

        self.p_control_dof_idx = [
            dof_idx for dof_idx, control_type in zip(self.joint_dof_idx, control_types)
            if control_type == "P"
        ]
        self.v_control_dof_idx = [
            dof_idx for dof_idx, control_type in zip(self.joint_dof_idx, control_types)
            if control_type == "V"
        ]
        self.t_control_dof_idx = [
            dof_idx for dof_idx, control_type in zip(self.joint_dof_idx, control_types)
            if control_type == "T"
        ]

        self.position_control_mask = self.p_control_mask.unsqueeze(0).float()
        self.dof_pos_obs_mask = self.position_control_mask

    def _build_pd_gains_from_cfg(self):
        """ Read the stiffness and damping values for each joint from the config file and store them in tensors.
        """
        self.base_p_gains = torch.tensor(
            self._expand_joint_cfg_value(self.cfg.control.stiffness, "stiffness"),
            dtype=torch.float,
            device=self.device,
        )
        self.base_d_gains = torch.tensor(
            self._expand_joint_cfg_value(self.cfg.control.damping, "damping"),
            dtype=torch.float,
            device=self.device,
        )

    def _set_pd_gains(self, env_ids=None, p_gains=None, d_gains=None):
        if p_gains is None:
            p_gains = self.base_p_gains
        if d_gains is None:
            d_gains = self.base_d_gains

        # If Genesis DOF batching is enabled, gains must be batched.
        if self.cfg.sim.batch_dofs_info:
            if env_ids is None:
                p_gains = p_gains.unsqueeze(0).repeat(self.num_envs, 1)
                d_gains = d_gains.unsqueeze(0).repeat(self.num_envs, 1)
            else:
                n = len(env_ids)
                p_gains = p_gains.unsqueeze(0).repeat(n, 1)
                d_gains = d_gains.unsqueeze(0).repeat(n, 1)

        self.robot.set_dofs_kp(
            kp=p_gains,
            dofs_idx_local=self.joint_dof_idx,
            envs_idx=env_ids,
        )
        self.robot.set_dofs_kv(
            kv=d_gains,
            dofs_idx_local=self.joint_dof_idx,
            envs_idx=env_ids,
        )

    def _randomize_pd_gains(self, env_ids):
        """ Randomizes the PD gains of selected environments based on the ranges defined in the config file.
        """
        if len(env_ids) == 0:
            return

        if not torch.is_tensor(env_ids):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)

        num_envs = len(env_ids)

        p = self.base_p_gains.unsqueeze(0).repeat(num_envs, 1)
        d = self.base_d_gains.unsqueeze(0).repeat(num_envs, 1)

        if self.cfg.domain_rand.randomize_kp:
            low, high = self.cfg.domain_rand.kp_scale_range
            p = p * gs_rand_float(low, high, (num_envs, 1), self.device)

        if self.cfg.domain_rand.randomize_kd:
            low, high = self.cfg.domain_rand.kd_scale_range
            d = d * gs_rand_float(low, high, (num_envs, 1), self.device)

        self.robot.set_dofs_kp(
            kp=p,
            dofs_idx_local=self.joint_dof_idx,
            envs_idx=env_ids,
        )
        self.robot.set_dofs_kv(
            kv=d,
            dofs_idx_local=self.joint_dof_idx,
            envs_idx=env_ids,
        )

    def _randomize_rigid_body_properties(self):
        """Sample one floor condition and modest payload uncertainty per environment."""
        dr = self.cfg.domain_rand
        self.base_link_idx = self.robot.base_link.idx_local
        base = [self.base_link_idx]
        if dr.randomize_friction:
            names = dr.friction_links
            ids = [self.robot.get_link(n).idx_local for n in names] if names else list(range(self.robot.n_links))
            # One floor/tire condition per environment, shared by all designated contact links.
            self.friction_link_indices = ids
            self.friction_coefficients = gs_rand_float(*dr.friction_range, (self.num_envs, 1), self.device)
            self.robot.set_friction_ratio(self.friction_coefficients.expand(-1, len(ids)), links_idx_local=ids)
        else:
            self.friction_coefficients = torch.ones((self.num_envs, 1), device=self.device)
        if dr.randomize_base_mass:
            nominal = self.robot.get_links_mass(base)
            target = nominal + gs_rand_float(*dr.added_mass_range, (self.num_envs, 1), self.device)
            if dr.scale_base_inertia_with_mass:
                # Public solver API; entity.set_links_mass leaves inertia unchanged.
                self.nominal_base_mass = nominal.clone()
                self.nominal_base_inertia = self.robot.get_links_inertia(base).clone()
                self.robot.solver.set_links_mass(target, [self.robot.base_link.idx], scale_inertia=True)
            else:
                self.robot.set_links_mass(target, base)
        if dr.randomize_com:
            nominal = self.robot.get_links_COM(base)
            self.robot.set_links_COM(nominal + gs_rand_float(*dr.com_shift_range, (self.num_envs, 1, 3), self.device), base)

    def _init_buffers(self):
        """ Initialize torch tensors which will contain simulation states and processed quantities
        """
        N, A, C, D = self.num_envs, self.num_actions, self.num_commands, self.num_dof

        self.base_pos = torch.zeros((N,3), device=self.device, requires_grad=False)
        self.base_lin_vel = torch.zeros((N, 3), device=self.device, requires_grad=False)
        self.base_ang_vel = torch.zeros((N, 3), device=self.device, requires_grad=False)

        self.base_quat = torch.zeros((N,4), device=self.device, requires_grad=False)
        self.rpy = torch.zeros((N,3), device=self.device, requires_grad=False) # roll, pitch, yaw (in euler angles)

        self.common_step_counter = 0
        self.extras = {"observations": {}}
        self.projected_gravity = torch.zeros((N, 3), device=self.device, requires_grad=False)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device).repeat(N,1)
        self.ground_normal = -self.global_gravity
        self.actions = torch.zeros((N, A), dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.torques = torch.zeros((N,A), dtype=torch.float, device=self.device, requires_grad=False)
        self.all_env_ids = torch.arange(N, device=self.device)
        self.push_force = torch.zeros((N, 1, 3), device=self.device)
        self.push_torque = torch.zeros_like(self.push_force)
        self.active_push_force = torch.zeros_like(self.push_force)
        self.active_push_torque = torch.zeros_like(self.push_force)
        self.push_steps_left = torch.zeros(N, dtype=torch.long, device=self.device)
        self.next_push_steps = self._sample_interval_steps(self.cfg.domain_rand.push_interval_range_s, N, self.dt)
        self.command_steps_left = torch.zeros(N, dtype=torch.long, device=self.device)
        self.command_resampling_enabled = True
        self.next_curriculum_step = self.max_episode_length
        self.nonfoot_contact_count = torch.zeros(N, device=self.device)
        self.base_contact = torch.zeros(N, dtype=torch.bool, device=self.device)

        # action delay buffers
        max_delay = int(getattr(self.cfg.domain_rand, "action_delay_steps_range", [0, 0])[1])
        self.applied_actions = torch.zeros_like(self.actions)
        self.action_delay_steps = torch.zeros(
            (N,),
            dtype=torch.long,
            device=self.device,
            requires_grad=False,
        )
        self.action_history = torch.zeros(
            (N, max_delay + 1, A),
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )

        self.commands = torch.zeros((N, C), dtype=torch.float, device=self.device, requires_grad=False)
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False)

        num_feet = len(self.ankle_links)
        self.current_ankle_heights = torch.zeros((N, num_feet), device=self.device, requires_grad=False)
        self.foot_contacts = torch.zeros((N, num_feet), dtype=torch.bool, device=self.device, requires_grad=False)
        self.prev_foot_contacts = torch.zeros((N, num_feet), dtype=torch.bool, device=self.device, requires_grad=False)
        self.feet_air_time = torch.zeros((N, num_feet), device=self.device, requires_grad=False)
        self.foot_euler = torch.zeros((N, num_feet, 3), device=self.device, requires_grad=False)
        self.foot_pos = torch.zeros((N, num_feet, 3), device=self.device, requires_grad=False)
        self.foot_lin_vel = torch.zeros((N, num_feet, 3), device=self.device, requires_grad=False)

        self._check_config_joint_names()

        # joint positions
        self.default_dof_pos = torch.tensor(
            [self.cfg.init_state.default_joint_angles[name] for name in self.joint_names],
            dtype=torch.float,
            device=self.device,
        ).unsqueeze(0)

        self._build_control_tensors()
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)

        # initialize velocity vector visualizer for debugging
        self.velocity_arrow_visualizer = VelocityArrowVisualizer(
            sim=self.sim,
            cfg=self.cfg,
            device=self.device,
        )


        # set initial state for the robots
        self._reset_dofs(torch.arange(self.num_envs, device=self.device))

        logging.info(f"Initialized buffers: num_envs={N}, num_dof={D}, num_actions={A}, num_commands={C}")

    def _check_config_joint_names(self):
        """Require named reference angles for all controlled joints."""
        missing = [name for name in self.joint_names if name not in self.cfg.init_state.default_joint_angles]
        if missing:
            raise KeyError(f"Missing default_joint_angles values for joints: {missing}")

    # Policy step and contact state

    # Genesis geometry kernels require ordinary tensors inside RSL-RL rollouts.
    @torch.inference_mode(False)
    @torch.no_grad()
    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """

        diagnostics = getattr(self, "physics_diagnostics", None)
        if diagnostics is not None:
            diagnostics.begin_step(actions)
        clip_actions = getattr(self, "action_limits", self.cfg.normalization.clip_actions)
        self.requested_actions = actions.to(self.device)
        self.actions = torch.clip(self.requested_actions, -clip_actions, clip_actions)

        # newest policy action at index 0, older actions shifted back
        self.action_history = torch.roll(self.action_history, shifts=1, dims=1)
        self.action_history[:, 0, :] = self.actions

        env_ids = self.all_env_ids
        self.applied_actions = self.action_history[
            env_ids,
            self.action_delay_steps,
        ]
        if self.cfg.domain_rand.push_robots:
            self._sample_pushes()
        # Genesis holds joint targets and recomputes PD forces at each physics step.
        drive = getattr(self, "leg_drive", None)
        if drive is None:
            self._control_dofs(self.applied_actions)
        else:
            drive.set_targets(self, self.applied_actions)
        for substep in range(self.cfg.control.decimation):
            if drive is not None:
                drive.apply(self, substep)
            self._apply_pushes()
            if diagnostics is not None and hasattr(diagnostics, "before_substep"):
                diagnostics.before_substep()
            self.sim.step()
            if diagnostics is not None:
                diagnostics.after_substep()

        self.post_physics_step()

        # Clip both RSL-RL observation groups at the policy boundary.
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)

        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

    def post_physics_step(self):
        """Score the completed transition, reset finished rows, then acquire the next observation."""

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self._update_robot_state()
        self.check_termination()

        self.update_task_state()

        if not getattr(self.cfg.env, "play_mode", False):
            self.compute_reward()

        if self.cfg.env.capture_transitions:
            self.transition_state = {name: getattr(self, name).clone() for name in (
                "commands", "base_lin_vel", "base_ang_vel", "rpy", "base_pos", "base_clearance", "nonfoot_contact_count",
                "dof_vel", "torques", "actions", "dof_pos", "foot_contacts", "foot_pos", "base_quat",
                "time_out_buf", "reset_buf", "episode_length_buf",
            )}
            if getattr(self.cfg, "physics_state_version", 1) < 2:
                # Preserve saved reward/termination angles; all newly recorded traces use body RPY.
                self.transition_state["rpy"] = quat_to_xyz(self.base_quat, rpy=True)
            self.transition_state["fallen"] = self._compute_fallen_mask().clone()
            self.transition_state.update(self.capture_task_state())
            if getattr(self, "physics_diagnostics", None) is not None:
                self.transition_state.update(self.physics_diagnostics.capture())
        # Reward the command that generated this transition, then choose the next command.
        self._post_physics_step_callback()
        self.extras.pop("episode", None)
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        if len(env_ids):
            self._refresh_after_reset(env_ids)
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf
        self.compute_observations()

        if not self.headless:
            self.velocity_arrow_visualizer.update(
                base_pos=self.base_pos,
                base_quat=self.base_quat,
                base_lin_vel=self.base_lin_vel,
                commands=self.commands,
                num_envs=self.num_envs,
                headless=self.headless,
            )

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]

    def _update_robot_state(self, *, refresh_contacts=True):
        """ Refresh robot state tensors from the simulation
        """
        # Base-Pos & -Orientation (Quaternions)
        self.base_pos[:] = self.robot.get_pos()
        self.foot_pos[:] = self.robot.get_links_pos(self.foot_link_indices_local)
        self.current_ankle_heights[:] = self.foot_pos[..., 2]
        self.base_quat[:] = self.robot.get_quat()
        body_rpy = getattr(self.cfg, "physics_state_version", 1) >= 2
        self.rpy[:] = quat_to_xyz(self.base_quat, rpy=body_rpy)

        # Base velocities in body coordinates
        inv_q = inv_quat(self.base_quat)
        self.projected_gravity[:] = transform_by_quat(self.global_gravity, inv_q)
        velocity = self.robot.get_vel()
        if self.height_samples is None:
            self.base_clearance = self.base_pos[:, 2]
            self.terrain_normal_velocity = velocity[:, 2]
        else:
            xy = torch.cat((self.base_pos[:, None, :2], self.foot_pos[..., :2]), dim=1)
            height, normal = self.terrain_surface(xy)
            self.base_clearance = self.base_pos[:, 2] - height[:, 0]
            self.current_ankle_heights -= height[:, 1:]
            self.ground_normal = normal[:, 0]
            self.terrain_normal_velocity = (velocity * self.ground_normal).sum(dim=-1)
        self.base_lin_vel[:] = transform_by_quat(velocity, inv_q)
        self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_q)

        # DOF-Pos & -Vel (only Motor-DOFs)
        self.dof_pos[:] = self.robot.get_dofs_position(dofs_idx_local=self.joint_dof_idx)
        self.dof_vel[:] = self.robot.get_dofs_velocity(dofs_idx_local=self.joint_dof_idx)

        self.torques[:] = self.robot.get_dofs_control_force(dofs_idx_local=self.joint_dof_idx)
        self.foot_lin_vel[:] = self.robot.get_links_vel(self.foot_link_indices_local)
        self.foot_euler[:] = quat_to_xyz(self.robot.get_links_quat(self.foot_link_indices_local), rpy=body_rpy)
        if refresh_contacts:
            self.foot_contacts[:] = self._compute_foot_contacts()

    def ground_contacts(self):
        """Ground-only solver manifold, including world normals and normal loads."""
        contacts = self.robot.get_contacts(
            exclude_self_contact=True,
            with_entity=self.ground_floor_entity,
            is_padded=True,
        )
        force = contacts["force_a"]
        if "normal" not in contacts:
            if getattr(self, "height_samples", None) is None:
                contacts["normal"] = force.new_tensor([0., 0., 1.]).expand_as(force)
            else:
                xy = torch.where(contacts["valid_mask"][..., None], contacts["position"][..., :2], 0.)
                contacts["normal"] = self.terrain_surface(xy)[1]
        # Equal and opposite pair forces have identical normal magnitudes on both sides.
        load = (force * contacts["normal"]).sum(dim=-1).abs()
        contacts["normal_load"] = torch.where(contacts["valid_mask"], load, 0.)
        return contacts

    def _compute_foot_contacts(self):
        """Compute binary foot-ground contacts for all feet."""
        num_feet = self.foot_link_indices.numel()
        contacts = self.ground_contacts()
        if getattr(self, "physics_diagnostics", None) is not None:
            self.physics_diagnostics.contacts(contacts)

        if getattr(self.cfg, "physics_state_version", 1) >= 2:
            # Each valid ground pair has exactly one robot link. Sum before thresholding.
            a, b = contacts["link_a"], contacts["link_b"]
            start, end = self.robot.link_start, self.robot.link_end
            ids = torch.where((a >= start) & (a < end), a, b) - start
            load = contacts["normal_load"]
            totals = load.new_zeros((a.shape[0], end - start))
            totals.scatter_add_(1, ids.long().clamp(0, end - start - 1), load)
            self.foot_normal_force = totals[:, self.foot_link_indices - start]
            loaded = totals > self.cfg.rewards.contact_force_threshold
            feet = loaded[:, self.foot_link_indices - start]
            self.nonfoot_contact_count[:] = loaded.sum(1) - feet.sum(1)
            self.base_contact[:] = loaded[:, self.robot.base_link.idx - start]
            self._update_ground_contacts(contacts)
            return feet

        self._update_ground_contacts(contacts)
        valid_mask = contacts["valid_mask"]              # (N, K)
        link_a = contacts["link_a"]                      # (N, K)
        link_b = contacts["link_b"]                      # (N, K)

        # Stack both contact sides into one common representation
        contact_links = torch.cat([link_a, link_b], dim=1)           # (N, 2K)
        contact_valid = torch.cat([valid_mask, valid_mask], dim=1)   # (N, 2K)

        normal_force = contacts["normal_load"].repeat(1, 2)

        force_threshold = self.cfg.rewards.contact_force_threshold
        contact_valid = contact_valid & (normal_force > force_threshold)

        # Invalidate non-contact entries
        invalid_fill = torch.full_like(contact_links, -1)
        contact_links = torch.where(contact_valid, contact_links, invalid_fill)

        # Compare all active contact links against all foot link ids
        # result shape: (N, 2K, num_feet)
        is_foot_contact = (contact_links.unsqueeze(-1) == self.foot_link_indices.view(1, 1, num_feet))

        # Reduce over all contact slots -> (N, num_feet)
        foot_contacts = is_foot_contact.any(dim=1)

        # Count undesired *ground* contacts without counting self-contact as a floor collision.
        robot_side = (contact_links >= self.robot.link_start) & (contact_links < self.robot.link_end)
        self.nonfoot_contact_count[:] = (robot_side & ~is_foot_contact.any(dim=2)).sum(dim=1)
        self.base_contact[:] = (contact_links == self.robot.base_link.idx).any(dim=1)
        return foot_contacts

    def _update_ground_contacts(self, contacts):
        """Tasks may collect additional support state from the same ground manifold."""

    def check_termination(self):
        """ Check if environments need to be reset
        """

        self.reset_buf = self._compute_fallen_mask()
        self.time_out_buf = self.episode_length_buf >= self.max_episode_length # no terminal reward for time-outs
        if self.height_samples is not None:
            # Truncate while the entire robot is still supported by the physical mesh.
            xy = self.base_pos[:, :2]
            self.time_out_buf |= ((xy < self.terrain_origin[:2] + .6) |
                                  (xy > self.terrain_upper_xy - .6)).any(dim=-1)
        self.reset_buf |= self.time_out_buf # robot-fallen OR time-out -> reset

    def _compute_fallen_mask(self) -> torch.Tensor:
        """Per-environment fall flag from configured base height, roll and pitch limits."""

        # Height check
        height = self.base_clearance
        too_low = height < self.cfg.termination.base_height_threshold

        # Orientation check (Roll & Pitch)
        roll = self.rpy[:, 0]
        pitch = self.rpy[:, 1]
        roll_thresh = self.cfg.termination.roll_threshold
        pitch_thresh = self.cfg.termination.pitch_threshold
        bad_orientation = (roll.abs() > roll_thresh) | (pitch.abs() > pitch_thresh)

        return too_low | bad_orientation

    def _post_physics_step_callback(self):
        """Resample commands at policy boundaries, after scoring the completed transition."""

        if self.command_resampling_enabled:
            self.command_steps_left -= 1
            self._resample_commands((self.command_steps_left <= 0).nonzero().flatten())

    # Episode reset

    def reset_idx(self, env_ids):
        """Reset selected rows and clear their action, sensor and disturbance histories."""
        if not torch.is_tensor(env_ids):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)

        if len(env_ids) == 0:
            return

        if getattr(self, "sensor_history", None) is not None:
            self.sensor_history.reset(env_ids)

        # Reset physics
        if self.cfg.commands.curriculum and self.common_step_counter >= self.next_curriculum_step:
            self.update_command_curriculum(env_ids)
            self.next_curriculum_step = self.common_step_counter + self.max_episode_length
        self.sim.reset(envs_idx=env_ids)
        if self.cfg.domain_rand.randomize_friction:
            # Scene reset restores build-time friction ratios; restore the sampled floor condition.
            self.robot.set_friction_ratio(
                self.friction_coefficients[env_ids].expand(-1, len(self.friction_link_indices)),
                links_idx_local=self.friction_link_indices, envs_idx=env_ids,
            )

        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self._resample_commands(env_ids)

        # reset buffers
        self.actions[env_ids] = 0.
        self.last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = 1
        self.prev_foot_contacts[env_ids] = False
        self.applied_actions[env_ids] = 0.
        self.action_history[env_ids] = 0.
        self.push_force[env_ids] = 0.0
        self.push_torque[env_ids] = 0.0
        self.push_steps_left[env_ids] = 0
        self.next_push_steps[env_ids] = self._sample_interval_steps(
            self.cfg.domain_rand.push_interval_range_s, len(env_ids), self.dt)
        self._sample_action_delay(env_ids)
        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
            self.episode_sums[key][env_ids] = 0.
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

    def _sample_reset_positions(self, env_ids):
        shape = (len(env_ids), self.num_dof)
        relative = getattr(self.cfg.init_state, "relative_joint_position_noise", 0.0)
        if relative:
            scale = torch.empty(shape, device=self.device).uniform_(1.0 - relative, 1.0 + relative)
            return self.default_dof_pos * scale
        amplitude = self.cfg.init_state.joint_position_noise
        noise = gs_rand_float(-amplitude, amplitude, shape, device=self.device)
        return self.default_dof_pos + noise * self.position_control_mask

    def _reset_dofs(self, env_ids):
        """Reset leg positions close to nominal and resample coherent controller gains."""
        if self.cfg.domain_rand.randomize_kp or self.cfg.domain_rand.randomize_kd:
            self._randomize_pd_gains(env_ids)

        if len(env_ids) == 0:
            return

        if not torch.is_tensor(env_ids):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        else:
            env_ids = env_ids.to(device=self.device, dtype=torch.long)


        reset_pos = self._sample_reset_positions(env_ids)

        # Stay safely inside finite hard limits for position-controlled joints.
        lower = self.dof_pos_limits[:, 0].unsqueeze(0) + 0.02
        upper = self.dof_pos_limits[:, 1].unsqueeze(0) - 0.02
        finite_limits = torch.isfinite(lower) & torch.isfinite(upper)
        clamp_mask = self.position_control_mask.bool() & finite_limits
        clamped_pos = torch.max(torch.min(reset_pos, upper), lower)
        reset_pos = torch.where(clamp_mask, clamped_pos, reset_pos)

        self.dof_pos[env_ids] = reset_pos

        self.dof_vel[env_ids] = 0.0

        self.robot.set_dofs_position(
            position=self.dof_pos[env_ids],
            dofs_idx_local=self.joint_dof_idx,
            envs_idx=env_ids,
            zero_velocity=True,
        )

    def _reset_root_states(self, env_ids):
        cfg = self.cfg.init_state
        n = len(env_ids)
        angles = (2 * torch.rand((n, 3), device=self.device) - 1) * torch.tensor(cfg.orientation_noise, device=self.device)
        nominal = torch.tensor(cfg.rot, device=self.device).expand(n, -1)
        quat = transform_quat_by_quat(xyz_to_quat(angles, rpy=getattr(self.cfg, "physics_state_version", 1) >= 2), nominal)
        if self.height_samples is not None:
            pos = torch.tensor(cfg.pos, device=self.device).expand(n, -1).clone()
            if hasattr(self, "terrain_starts"):
                kinds = torch.multinomial(self.terrain_probabilities, n, replacement=True)
                forced = self.terrain_reset_kind[env_ids]
                kinds = torch.where(forced >= 0, forced, kinds)
                self.terrain_kind[env_ids] = kinds
                pos[:, :2] += self.terrain_starts[kinds]
                if self.terrain_spawn_widths is not None:
                    offset = (2 * torch.rand_like(pos[:, :2]) - 1) * self.terrain_spawn_widths[kinds]
                    pairs = getattr(self, "reset_pairs", None)
                    if pairs and len(env_ids) == self.num_envs and torch.equal(env_ids, self.all_env_ids):
                        source, target = zip(*pairs)
                        offset[list(target)] = offset[list(source)]
                    pos[:, :2] += offset
            height, normal = self.terrain_surface(pos[:, :2])
            # Shortest world rotation taking up to the local surface normal.
            align = torch.stack((1 + normal[:, 2], -normal[:, 1], normal[:, 0], torch.zeros_like(height)), dim=-1)
            quat = transform_quat_by_quat(quat, torch.nn.functional.normalize(align, dim=-1))
            pos[:, 2] += height
            self.robot.set_pos(pos, envs_idx=env_ids)
        self.robot.set_quat(quat, envs_idx=env_ids)
        vel = torch.zeros((n, self.robot.n_dofs), device=self.device)
        vel[:, :3] = gs_rand_float(-cfg.linear_velocity_noise, cfg.linear_velocity_noise, (n, 3), self.device)
        vel[:, 3:6] = gs_rand_float(-cfg.angular_velocity_noise, cfg.angular_velocity_noise, (n, 3), self.device)
        vel[:, self.joint_dof_idx] = gs_rand_float(-cfg.joint_velocity_noise, cfg.joint_velocity_noise, (n, self.num_dof), self.device)
        self.robot.set_dofs_velocity(vel, envs_idx=env_ids)

    def _refresh_after_reset(self, env_ids):
        self._update_robot_state()

    def _sample_action_delay(self, env_ids):
        if len(env_ids) == 0:
            return

        if not getattr(self.cfg.domain_rand, "randomize_action_delay", False):
            self.action_delay_steps[env_ids] = 0
            return

        low, high = self.cfg.domain_rand.action_delay_steps_range
        self.action_delay_steps[env_ids] = torch.randint(
            low=int(low),
            high=int(high) + 1,
            size=(len(env_ids),),
            device=self.device,
            dtype=torch.long,
        )

    # Commands, actuators and disturbances

    def _sample_interval_steps(self, interval, count, dt):
        low, high = [max(1, int(round(v / dt))) for v in interval]
        return torch.randint(low, high + 1, (count,), device=self.device)

    def _reset_command_timer(self, env_ids):
        interval = self.cfg.commands.resampling_time_range
        if interval is None:
            interval = [self.cfg.commands.resampling_time] * 2
        self.command_steps_left[env_ids] = self._sample_interval_steps(interval, len(env_ids), self.dt)

    def _resample_commands(self, env_ids):
        """ Randomly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        if self._apply_fixed_command(env_ids):
            return
        self._reset_command_timer(env_ids)
        # Normal resampling
        self.commands[env_ids, 0] = gs_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = gs_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 2] = gs_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)

        # set small commands to zero
        self.commands[env_ids, :2] *= (
            torch.norm(self.commands[env_ids, :2], dim=1) > self.cfg.commands.linear_deadzone
        ).unsqueeze(1)

        self.commands[env_ids, 2] *= (
            torch.abs(self.commands[env_ids, 2]) > self.cfg.commands.yaw_deadzone
        )

        # optionally replace some commands with "stand still" commands (all zeros) -> better standing behavior
        stand_prob = float(getattr(self.cfg.commands, "stand_command_probability", 0.0))

        if stand_prob > 0.0 and len(env_ids) > 0:
            stand_env_mask = torch.rand(len(env_ids), device=self.device) < stand_prob
            stand_env_ids = env_ids[stand_env_mask]

            self.commands[stand_env_ids, 0] = 0.0
            self.commands[stand_env_ids, 1] = 0.0
            self.commands[stand_env_ids, 2] = 0.0

    def update_command_curriculum(self, env_ids):
        """ Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids] / self.episode_length_buf[env_ids].clamp(min=1)) > 0.8 * self.reward_scales["tracking_lin_vel"]:
            self.command_ranges["lin_vel_x"][0] = np.clip(self.command_ranges["lin_vel_x"][0] - 0.5, -self.cfg.commands.max_curriculum, 0.)
            self.command_ranges["lin_vel_x"][1] = np.clip(self.command_ranges["lin_vel_x"][1] + 0.5, 0., self.cfg.commands.max_curriculum)

    def set_fixed_command(self, command):
        """Pin a play command without changing training ranges; None restores sampling."""
        if command is None:
            if getattr(self, "_fixed_command", None) is not None:
                self._fixed_command = None
                self.command_resampling_enabled = self._resampling_before_fixed
            return
        value = torch.as_tensor(command, dtype=self.commands.dtype, device=self.device)
        if value.shape != (3,) or not torch.isfinite(value).all():
            raise ValueError("Fixed command must contain three finite values: vx, vy, yaw")
        if getattr(self, "_fixed_command", None) is None:
            self._resampling_before_fixed = self.command_resampling_enabled
        self._fixed_command = value.clone()
        self.command_resampling_enabled = False
        self._apply_fixed_command()
        self.compute_observations()  # The very next policy call sees the new command.

    def _apply_fixed_command(self, env_ids=None):
        """Used before both generic and Go2-W family sampling, including episode resets."""
        value = getattr(self, "_fixed_command", None)
        if value is None:
            return False
        self.commands[slice(None) if env_ids is None else env_ids] = value
        return True

    def _control_dofs(self, actions):
        """Set position (rad), velocity (rad/s) or torque (Nm) targets in joint order."""
        actions_scaled = actions * self.action_scale

        if self.p_control_dof_idx:
            targets = actions_scaled[:, self.p_control_mask] + self.default_dof_pos[:, self.p_control_mask]
            self.robot.control_dofs_position(targets, self.p_control_dof_idx)

        if self.v_control_dof_idx:
            limit = getattr(self.cfg.control, "wheel_velocity_target_limit", float("inf"))
            limits = self.dof_vel_limits[self.v_control_mask].clamp(max=limit)
            targets = actions_scaled[:, self.v_control_mask].clamp(-limits, limits)
            self.robot.control_dofs_velocity(targets, self.v_control_dof_idx)

        if self.t_control_dof_idx:
            torques = actions_scaled[:, self.t_control_mask]
            self.robot.control_dofs_force(torques, self.t_control_dof_idx)

    def _sample_pushes(self):
        """Sample horizontal forces in Newtons; never change the actuator control mode."""
        self.next_push_steps -= 1
        ids = (self.next_push_steps <= 0).nonzero().flatten()
        n = len(ids)
        if not n:
            return
        dr = self.cfg.domain_rand
        angle = gs_rand_float(-np.pi, np.pi, (n,), self.device)
        magnitude = gs_rand_float(*dr.push_force_range, (n,), self.device)
        self.push_force[ids, 0, 0] = magnitude * torch.cos(angle)
        self.push_force[ids, 0, 1] = magnitude * torch.sin(angle)
        self.push_force[ids, 0, 2] = 0.0
        self.push_torque[ids] = gs_rand_float(*dr.push_torque_range, (n, 1, 3), self.device)
        self.push_steps_left[ids] = self._sample_interval_steps(dr.push_duration_range_s, n, self.cfg.sim.dt)
        self.next_push_steps[ids] = self._sample_interval_steps(dr.push_interval_range_s, n, self.dt)

    def _apply_pushes(self):
        # Wrenches last one physics step, so reapply while the sampled duration remains.
        active = (self.push_steps_left > 0).view(-1, 1, 1)
        torch.mul(self.push_force, active, out=self.active_push_force)
        torch.mul(self.push_torque, active, out=self.active_push_torque)
        self.robot.apply_links_external_wrench(
            force=self.active_push_force, torque=self.active_push_torque,
            links_idx_local=[self.base_link_idx], ref=gs.link_ref_frame.link_COM,
        )
        self.push_steps_left.sub_(1).clamp_(min=0)

    # Observations

    def velocity_estimator_spec(self):
        """Canonical actor layout; position offsets include the masked V-joint slots."""
        from robot_gym.utils.velocity_estimator import feature_spec
        n = self.num_actions
        return feature_spec(self, [
            ("body_gyro", 3, "rad/s", self.obs_scales.ang_vel),
            ("projected_gravity", 3, "unit vector", 1.),
            ("command", 3, "m/s, m/s, rad/s", self.commands_scale.tolist()),
            ("joint_position_offset", n, "rad", self.obs_scales.dof_pos),
            ("joint_velocity", n, "rad/s", self.obs_scales.dof_vel),
            ("previous_issued_clipped_action", n, "dimensionless", 1.),
        ], {"command", "previous_issued_clipped_action"})

    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:3] = noise_scales.lin_vel * noise_level * self.obs_scales.lin_vel
        noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
        noise_vec[6:9] = noise_scales.gravity * noise_level
        noise_vec[9:12] = 0. # commands
        dof_pos_noise_mask = getattr(
            self,
            "dof_pos_obs_mask",
            torch.ones((1, self.num_actions), device=self.device),
        ).squeeze(0)
        noise_vec[12:12+self.num_actions] = (
            noise_scales.dof_pos
            * noise_level
            * self.obs_scales.dof_pos
            * dof_pos_noise_mask
        )
        noise_vec[12+self.num_actions:12+2*self.num_actions] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
        noise_vec[12+2*self.num_actions:12+3*self.num_actions] = 0. # previous actions

        return noise_vec

    def compute_observations(self):
        dof_pos_err = torch.where(
            self.dof_pos_obs_mask.bool(),
            self.dof_pos - self.default_dof_pos,
            torch.zeros_like(self.dof_pos),
        )
        self.obs_buf = torch.cat((  self.base_lin_vel * self.obs_scales.lin_vel,
                                    self.base_ang_vel  * self.obs_scales.ang_vel,
                                    self.projected_gravity,
                                    self.commands[:, :3] * self.commands_scale,
                                    dof_pos_err * self.obs_scales.dof_pos,
                                    self.dof_vel * self.obs_scales.dof_vel,
                                    self.actions
                                    ),dim=-1)
        measured = self.measured_observations(self.obs_buf)
        if measured is not None:
            self.privileged_obs_buf = self.obs_buf
            self.obs_buf = measured
        elif self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

        if self.common_step_counter % 5 == 0 and not self.headless and self.cfg.viewer.print_debug_velocities:
            print("---- Step: ", self.common_step_counter, " ----")
            print("commands", self.commands[:, :3])
            print("base lin vel", self.base_lin_vel[0])
            print("base ang vel", self.base_ang_vel[0])

    # Rewards

    def _prepare_reward_function(self):
        """Integrate reward rates over the policy tick and keep discrete event costs unscaled."""
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key)
            elif key not in getattr(self.cfg.rewards, "discrete_reward_names", ()):
                self.reward_scales[key] *= self.dt
        # Replay never evaluates a reward. In particular it must not depend on
        # discontinued training-only objectives in a saved controller.
        if getattr(self.cfg.env, "play_mode", False):
            self.episode_sums = {}
            return
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name = '_reward_' + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums
        self.episode_sums = {name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
                             for name in self.reward_scales.keys()}

    def compute_reward(self):
        """ Compute rewards
            Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
            adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            raw = self.reward_functions[i]()
            rew = raw * self.reward_scales[name]
            if getattr(self, "training_diagnostics", None) is not None:
                self.training_diagnostics.reward_term(name, raw, rew)
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if getattr(self, "training_diagnostics", None) is not None:
            self.training_diagnostics.reward(self.rew_buf, self.commands)
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.)
        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination()
            rew = rew * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def _stand_mask(self):
        return (torch.norm(self.commands[:, :3], dim=1) < self.cfg.commands.stand_threshold).float()

    def _reward_lin_vel_z(self):
        if self.height_samples is not None:
            return self.terrain_normal_velocity.square()
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self):
        # Penalize non flat base orientation
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = self.base_clearance
        return torch.square(base_height - self.cfg.rewards.base_height_target)

    def _reward_torques(self):
        # Penalize torques
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self):
        # Penalize dof velocities
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_dof_acc(self):
        # Penalize dof accelerations
        return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf

    def _reward_dof_pos_limits(self):
        """
        Penalize joint positions only when they enter the outer soft-limit zone.

        soft_dof_pos_limit = 0.9 means:
        - 0 penalty inside 90% of the URDF joint range
        - linear penalty only in the last 10% before the hard lower/upper limit
        """
        if getattr(self.cfg.rewards, "legacy_walking", False):
            lower, upper = self.dof_pos_limits.unbind(1)
            return ((lower - self.dof_pos).clamp(min=0) + (self.dof_pos - upper).clamp(min=0)).sum(dim=1)
        controlled = self.position_control_mask.bool()
        lower = torch.where(
            controlled.squeeze(0),
            self.dof_pos_limits[:, 0],
            self.default_dof_pos.squeeze(0),
        )
        upper = torch.where(
            controlled.squeeze(0),
            self.dof_pos_limits[:, 1],
            self.default_dof_pos.squeeze(0),
        )
        finite_limits = torch.isfinite(lower) & torch.isfinite(upper)

        mid = 0.5 * (lower + upper)
        half_range = 0.5 * (upper - lower)

        soft = float(self.cfg.rewards.soft_dof_pos_limit)

        dist_from_mid = torch.abs(self.dof_pos - mid)
        allowed_dist = soft * half_range

        violation = torch.where(
            finite_limits.unsqueeze(0) & controlled,
            (dist_from_mid - allowed_dist).clip(min=0.0),
            torch.zeros_like(self.dof_pos),
        )

        return torch.sum(violation, dim=1)

    def _reward_dof_vel_limits(self):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        return torch.sum((torch.abs(self.dof_vel) - self.dof_vel_limits*self.cfg.rewards.soft_dof_vel_limit).clip(min=0., max=1.), dim=1)

    def _reward_torque_limits(self):
        # penalize torques too close to the limit
        return torch.sum((torch.abs(self.torques) - self.torque_limits*self.cfg.rewards.soft_torque_limit).clip(min=0.), dim=1)

    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error/self.cfg.rewards.tracking_sigma)

    def _reward_feet_air_time(self):
        # Reward for long swing phases, i.e. for feet being in the air for a long time before touchdown.
        contact = self.foot_contacts                     # (N, num_feet), bool
        contact_filt = torch.logical_or(contact, self.prev_foot_contacts)

        first_contact = (self.feet_air_time > 0.0) & contact_filt

        self.feet_air_time += self.dt

        rew_air_time = torch.sum(
            torch.clamp(self.feet_air_time - 0.5, min=0.0) * first_contact.float(),
            dim=1
        )

        # no reward when command is near zero
        rew_air_time *= (torch.norm(self.commands[:, :2], dim=1) > 0.1).float()

        # reset airtime for feet that are now in filtered contact
        self.feet_air_time *= (~contact_filt).float()

        # update previous contact memory
        self.prev_foot_contacts[:] = contact

        return rew_air_time

    def _reward_stand_still(self):
        """
        Positive standing reward for true zero commands.

        Rewards:
        - low base xy velocity
        - low yaw velocity
        - joints near default pose
        - low joint velocity
        - low action magnitude
        - both feet in contact
        """
        stand_mask = self._stand_mask()
        if getattr(self.cfg.rewards, "legacy_walking", False):
            # The saved negative scale multiplies a cost for displacement and speed.
            pos_err = (self.dof_pos - self.default_dof_pos).abs().sum(dim=1)
            return (pos_err + 0.1 * self.dof_vel.abs().sum(dim=1)) * stand_mask

        pos_mask = self.position_control_mask
        num_pos_dof = pos_mask.sum(dim=1).clamp(min=1.0)
        q_delta = torch.where(
            pos_mask.bool(),
            self.dof_pos - self.default_dof_pos,
            torch.zeros_like(self.dof_pos),
        )
        q_err = torch.sum(torch.square(q_delta), dim=1) / num_pos_dof
        dq_err = torch.mean(torch.square(self.dof_vel), dim=1)
        action_err = torch.mean(torch.square(self.actions), dim=1)

        base_xy_err = torch.sum(torch.square(self.base_lin_vel[:, :2]), dim=1)
        yaw_err = torch.square(self.base_ang_vel[:, 2])


        both_feet_contact = torch.all(self.foot_contacts, dim=1).float()

        score = torch.exp(
            -8.0 * q_err
            -0.05 * dq_err
            -2.0 * base_xy_err
            -1.0 * yaw_err
            -0.25 * action_err
        )

        # Still give some reward if posture is good, but full reward only with both feet down.
        contact_factor = 0.5 + 0.5 * both_feet_contact

        return stand_mask * contact_factor * score

    def _reward_feet_slide(self):
        """
        Penalize horizontal foot sliding while feet are in contact.
        Useful for sim2sim because foot slip differs strongly between Genesis and Isaac/PhysX.
        """
        foot_xy_vel = torch.norm(self.foot_lin_vel[:, :, :2], dim=2)
        return torch.sum(foot_xy_vel * self.foot_contacts.float(), dim=1)

    def _reward_survive(self):
        return (~self._compute_fallen_mask()).float()

    def _gait_gate(self):
        """Activate clearance gradually above the command dead zone."""
        def ramp(magnitude, full):
            return ((magnitude - 0.03) / (full - 0.03 + 1e-8)).clamp(0.0, 1.0)

        vx, vy, yaw = self.commands[:, :3].abs().unbind(dim=1)
        return torch.maximum(torch.maximum(ramp(vx, 0.25), ramp(vy, 0.10)), ramp(yaw, 0.10))

    def _reward_foot_swing_clearance(self):
        swing = (~self.foot_contacts).float()
        clearance = (self.current_ankle_heights - self.cfg.asset.contact_height).clamp(min=0.0)
        error = clearance - self.cfg.rewards.clearance_target
        per_foot = torch.exp(-error.square() / (2.0 * self.cfg.rewards.clearance_sigma**2 + 1e-8))
        count = swing.sum(dim=1)
        reward = (per_foot * swing).sum(dim=1) / count.clamp(min=1.0)
        return self._gait_gate() * (reward * (count > 0.0).float())
