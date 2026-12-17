"""Go2-W instrumentation of installed RSL-RL PPO interfaces; no PPO copy.

Wraps the existing rollout/batch/log-prob/KL calls once, returns their exact results,
and never performs an extra actor forward or random draw. Unsupported paths fail.
"""

import inspect
import importlib.metadata
import json
from pathlib import Path

import torch

from robot_gym.utils.diagnostics import json_safe


def verify_resume_state(runner, checkpoint):
    """Read-only, exact comparison with the parent; no forwards or RNG draws."""
    if importlib.metadata.version("rsl-rl-lib") != "5.5.1":
        raise ValueError("Go2-W full-state continuation is validated for RSL-RL 5.5.1")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)

    def compare(expected, actual, path):
        if torch.is_tensor(expected):
            equal = (
                torch.is_tensor(actual)
                and expected.dtype == actual.dtype
                and torch.equal(expected, actual.detach().cpu())
            )
        elif isinstance(expected, dict):
            equal = isinstance(actual, dict) and expected.keys() == actual.keys()
            if equal:
                for key in expected:
                    compare(expected[key], actual[key], f"{path}.{key}")
        elif isinstance(expected, (list, tuple)):
            equal = isinstance(actual, (list, tuple)) and len(expected) == len(actual)
            if equal:
                for index, (a, b) in enumerate(zip(expected, actual)):
                    compare(a, b, f"{path}.{index}")
        else:
            equal = expected == actual
        if not equal:
            raise ValueError(
                f"Loaded continuation state differs from checkpoint: {path}"
            )

    # Native save includes both normalizers (all buffers/counters) in the models.
    state = runner.alg.save()
    for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
        compare(saved[key], state[key], key)
    compare(saved["iter"], runner.current_learning_iteration, "iteration")
    learning_rate = saved["optimizer_state_dict"]["param_groups"][0]["lr"]
    compare(learning_rate, runner.alg.learning_rate, "algorithm.learning_rate")
    return {
        "exact_state_match": True,
        "rsl_rl_version": "5.5.1",
        "source_iteration": saved["iter"],
        "loaded_learning_rate": learning_rate,
        "optimizer_learning_rates": [
            g["lr"] for g in runner.alg.optimizer.param_groups
        ],
        "optimizer_step_counts": sorted({int(s["step"]) for s in saved["optimizer_state_dict"]["state"].values()
                                          if "step" in s}),
        "actor_and_critic_state_keys": {
            k: list(state[k]) for k in ("actor_state_dict", "critic_state_dict")
        },
        "std_before_update": json_safe(std_parameters(runner.alg.actor.distribution)),
    }


def std_parameters(distribution):
    if (
        distribution.__class__.__name__ != "GaussianDistribution"
        or distribution.std_type != "log"
    ):
        raise ValueError(
            "Diagnostics require state-independent GaussianDistribution(std_type='log')"
        )
    raw = distribution.log_std_param.detach()
    low, high = distribution.log_std_range
    return {
        "raw_log_std": raw.clone(),
        "effective_std": raw.clamp(low, high).exp(),
        "raw_log_std_bounds": [low, high],
        "effective_std_bounds": distribution.std_range,
        "at_or_below_lower_bound": raw <= low,
        "at_or_above_upper_bound": raw >= high,
        "strictly_outside_bounds": (raw < low) | (raw > high),
    }


class TrainingDiagnostics:
    families = ["stand", "straight", "arc", "yaw", "precision", "lateral", "mixed"]

    def __init__(self, runner, env, path):
        self.runner, self.env, self.path = runner, env, Path(path)
        alg = runner.alg
        # Optional local algorithms delegate policy optimization to native PPO.
        from rsl_rl.algorithms import PPO
        from robot_gym.utils.estimator_ppo import EstimatorPPO
        source = inspect.getsource(PPO.update)
        if getattr(alg, 'stage', None) == 'warmup':
            raise ValueError("Warmup has no PPO diagnostics; estimator errors are logged by the native runner")
        required = (
            "get_kl_divergence(batch.old_distribution_params, distribution_params)",
            "actions_log_prob - torch.squeeze(batch.old_actions_log_prob)",
        )
        if type(alg) not in (PPO, EstimatorPPO) or any(s not in source for s in required):
            raise ValueError(
                "Unsupported installed PPO path for diagnostics; inspect its batch/KL interfaces"
            )
        if (
            alg.is_multi_gpu
            or alg.actor.is_recurrent
            or alg.use_mixed_precision
            or hasattr(alg.actor, "_orig_mod")
        ):
            raise ValueError(
                "Diagnostics support eager, single-GPU, float32 MLP PPO only"
            )
        std_parameters(alg.actor.distribution)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise ValueError(f"Refusing to overwrite training diagnostics: {self.path}")
        self.command_families = getattr(env, "diagnostic_command_families", None)
        if self.command_families is None:
            self.command_families = torch.full(
                (env.num_envs,), -1, dtype=torch.long, device=env.device
            )
        self.family_ids = torch.arange(len(self.families), device=env.device)
        self.previous_mean = self.previous_sample = None
        self.previous_valid = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self.stop_ticks = torch.full_like(self.previous_valid, -1, dtype=torch.long)
        self.current_batch = None
        self.original_batch_size = None
        self.iteration = runner.current_learning_iteration
        self.reset_aggregates()
        self.source = {
            "ppo_path": inspect.getfile(type(alg)),
            "lr_scheduler_bounds": [1e-5, 1e-2],
            "joint_order": env.joint_names,
            "mirror_loss_enabled": bool(alg.symmetry and alg.symmetry.use_mirror_loss),
        }
        self.install(alg)
        env.training_diagnostics = self

    def reset_aggregates(self):
        self.rollout = {}
        self.rewards = None
        self.recovery_by_family = None
        self.kl = []
        self.measured_kl = []
        self.ppo_clip = []
        self.original_clip = []
        self.tracking = None
        self.term_totals = {}
        self.posture = None
        self.scrubbing = None
        self.command_holds = None

    def reward_term(self, name, raw, weighted):
        """Per-update scalar sums; no retained environment histories."""
        if name not in self.term_totals:
            self.term_totals[name] = [0, raw.new_zeros(()), weighted.new_zeros(())]
        total = self.term_totals[name]
        total[0] += raw.numel()  # Shape metadata needs no per-tick CPU-to-CUDA scalar copy.
        total[1].add_(raw.detach().sum())
        total[2].add_(weighted.detach().sum())

    def add(self, key, value, mask=None):
        value = value.detach().float()
        if value.numel() == 0:
            return
        if mask is None:
            summed, samples = value.sum(dim=0), len(value)
        else:
            # Fixed-size reduction avoids boolean indexing/nonzero synchronization.
            shape = (len(mask),) + (1,) * (value.ndim - 1)
            summed = torch.where(mask.reshape(shape), value, 0).sum(dim=0)
            samples = mask.sum()
        if key in self.rollout:
            total, count = self.rollout[key]
        else:
            total, count = torch.zeros_like(summed), 0
        self.rollout[key] = (total + summed, count + samples)

    def record_stop_velocity(self, observations, velocity_scale):
        """Pair the actor's pre-action vx with its same-tick target after braking."""
        policy = observations["policy"]
        moving = policy[:, 9:12].ne(0).any(dim=1)
        # -1 excludes initial stands. A stop can span multiple PPO updates.
        ticks = torch.where(self.previous_valid.reshape(-1), self.stop_ticks, -1)
        self.stop_ticks = torch.where(moving, 0, ticks + (ticks >= 0))
        vx = observations["velocity_target"][:, 0]
        error = policy[:, 0] / velocity_scale - vx
        # At 50 Hz the first eligible observation is 76 intervals after the zero edge.
        self.add("stop_vx", torch.stack((vx, vx.abs(), error, error.abs()), dim=1),
                 self.stop_ticks > round(1.52 / self.env.dt))

    def targets(self, actions):
        e = self.env
        clip = getattr(e, "action_limits", e.cfg.normalization.clip_actions)
        value = actions.clamp(-clip, clip) * e.action_scale
        wheels = e.wheel_action_indices
        value[:, wheels] = value[:, wheels].clamp(
            -e.cfg.control.wheel_velocity_target_limit,
            e.cfg.control.wheel_velocity_target_limit,
        )
        return (
            value  # Nominal P offset cancels in slew; units rad (legs), rad/s (wheels).
        )

    def record_actions(self, actions, mean):
        clip = getattr(self.env, "action_limits", self.env.cfg.normalization.clip_actions)
        self.add("raw_mean", mean)
        self.add("raw_mean_squared", mean.square())
        self.add("sampled_action_clipping_fraction", actions.abs() > clip)
        self.add("deterministic_mean_saturation_fraction", mean.abs() >= clip)
        mean_target, sample_target = (
            self.targets(mean.detach()),
            self.targets(actions.detach()),
        )
        if self.previous_mean is not None:
            ids = self.previous_valid
            self.add(
                "mean_target_slew_squared_per_s2",
                ((mean_target - self.previous_mean) / self.env.dt).square(), ids,
            )
            self.add(
                "sampled_target_slew_squared_per_s2",
                ((sample_target - self.previous_sample) / self.env.dt).square(), ids,
            )
        self.previous_mean, self.previous_sample = (
            mean_target.clone(),
            sample_target.clone(),
        )

    def reward(self, raw, commands):
        # raw is the dt-scaled nonterminal reward sum, before only_positive_rewards.
        value = torch.stack(((self.env.command_hold_kind == 1).sum(), (self.env.command_hold_kind == 2).sum()))
        self.command_holds = value if self.command_holds is None else self.command_holds + value
        from genesis.utils.geom import quat_to_xyz
        angles = quat_to_xyz(self.env.base_quat, rpy=True)[:, :2]
        valid = ~self.env.reset_buf.bool() & (self.env.nonfoot_contact_count == 0)
        families = self.command_families[:, None] == self.family_ids
        mask = valid[:, None] & families
        samples = torch.where(mask[..., None], angles[:, None], 0)
        value = torch.cat((mask.sum(0)[:, None], samples.sum(0), samples.square().sum(0)), dim=1)
        self.posture = value if self.posture is None else self.posture + value
        from ..phase import step_demand
        moving = valid & (step_demand(commands) > 0)
        speed = getattr(self.env, "wheel_contact_lateral_speed", self.env.wheel_center_lateral_speed)
        speed2 = torch.where(moving[:, None] & self.env.loaded_wheels, speed.square(), 0.)
        scrub = torch.stack((moving.sum(), (moving & (raw < 0)).sum(), speed2.mean(1).sum()))
        self.scrubbing = scrub if self.scrubbing is None else self.scrubbing + scrub
        masks = torch.cat((torch.ones_like(raw[:, None], dtype=torch.bool),
                           (self.command_families == -1)[:, None], families), dim=1)
        values = torch.where(masks, raw.detach()[:, None], 0)
        summary = torch.stack((masks.sum(0), values.sum(0), (values < 0).sum(0),
                               (-values.clamp_max(0)).sum(0)), dim=1).float()
        self.rewards = summary if self.rewards is None else self.rewards + summary
        if hasattr(self.env, "base_lin_vel"):
            # Use the same command and completed transition as the tracking reward,
            # before resampling or resetting any environment.
            actual = torch.cat((self.env.base_lin_vel[:, :2], self.env.base_ang_vel[:, 2:3]), dim=1)
            absolute_error = masks.float().T @ (actual - commands[:, :3]).abs()
            self.tracking = absolute_error if self.tracking is None else self.tracking + absolute_error
        if hasattr(self.env, "catch_outside_disturbance"):
            recover = self.env.recovering
            fallen = self.env.reset_buf.bool() & ~self.env.time_out_buf
            values = torch.stack((recover, self.env.balance_catch, self.env.catch_outside_disturbance,
                                  raw.detach() * recover, fallen, fallen & recover), dim=1)
            summary = masks.float().T @ values
            self.recovery_by_family = summary if self.recovery_by_family is None else self.recovery_by_family + summary

    def install(self, alg):
        original_act, original_step, original_update = (
            alg.act,
            alg.process_env_step,
            alg.update,
        )
        original_batches = alg.storage.mini_batch_generator
        original_prob, original_kl = (
            alg.actor.get_output_log_prob,
            alg.actor.get_kl_divergence,
        )

        def act(obs):
            result = original_act(obs)
            with torch.no_grad():
                self.record_actions(result, alg.actor.output_mean.detach())
                if hasattr(alg, "velocity_input"):
                    self.record_stop_velocity(alg.transition.observations, alg.velocity_input.velocity_scale)
            return result

        def process_env_step(obs, rewards, dones, extras):
            result = original_step(obs, rewards, dones, extras)
            self.previous_valid = ~dones.bool()
            return result

        def batches(*args, **kwargs):
            for batch in original_batches(*args, **kwargs):
                self.current_batch = batch
                self.original_batch_size = batch.observations.batch_size[0]
                yield batch
            self.current_batch = None
            self.original_batch_size = None

        def log_prob(actions):
            result = original_prob(actions)
            if self.current_batch is not None:
                with torch.no_grad():
                    # Native symmetry retains old parameters for original samples only.
                    # Reuse this pass's distributions even when fixed LR skips scheduler KL.
                    n = self.original_batch_size
                    if alg.schedule != "adaptive" or alg.desired_kl is None:
                        current = tuple(p[:n] for p in alg.actor.output_distribution_params)
                        self.measured_kl.append(original_kl(self.current_batch.old_distribution_params, current).mean())
                    ratio = (
                        result - self.current_batch.old_actions_log_prob.squeeze()
                    ).exp()
                    clipped = ((ratio - 1).abs() > alg.clip_param).float()
                    self.ppo_clip.append(clipped.mean())
                    self.original_clip.append(clipped[:n].mean())
            return result

        def kl(old, new):
            result = original_kl(old, new)
            self.kl.append(result.detach().mean())
            self.measured_kl.append(self.kl[-1])
            return result

        def update():
            result = original_update()
            self.flush(alg, result)
            return result

        alg.act, alg.process_env_step, alg.update = act, process_env_step, update
        alg.storage.mini_batch_generator = batches
        alg.actor.get_output_log_prob, alg.actor.get_kl_divergence = log_prob, kl

    def flush(self, alg, losses):
        # A mask can exclude an entire rollout; omit it as before, never emit NaN.
        vectors = {key: total / count for key, (total, count) in self.rollout.items() if count > 0}
        stop_vx = vectors.pop("stop_vx", None)
        for key in list(vectors):
            if "squared_per_s2" in key:
                vectors[key.replace("squared_per_s2", "rms_per_s")] = vectors.pop(
                    key
                ).sqrt()
        std = std_parameters(alg.actor.distribution)
        groups = {}
        joint_groups = {"legs": self.env.leg_action_indices, "wheels": self.env.wheel_action_indices}
        for joint in ("hip", "thigh", "calf"):
            joint_groups[joint] = [i for i, name in enumerate(self.env.joint_names) if name.endswith(f"_{joint}_joint")]
        for name, ids in joint_groups.items():
            if not len(ids):
                continue
            groups[name] = {
                key: value[ids].float().mean()
                for key, value in {**vectors, **std}.items()
                if torch.is_tensor(value) and value.shape == (16,)
            }
        rewards = {}
        for name, values in zip(("all", "unlabelled_initial", *self.families), self.rewards):
            count, total, negative, discarded = values.tolist()
            if count:
                rewards[name] = {
                    "sample_count": int(count),
                    "raw_nonterminal_mean": total / count,
                    "negative_fraction": negative / count,
                    "clipped_fraction": negative / count
                    if self.env.cfg.rewards.only_positive_rewards
                    else 0.0,
                    "discarded_negative_magnitude_per_sample": discarded / count
                    if self.env.cfg.rewards.only_positive_rewards
                    else 0.0,
                }
        row = {
            "iteration": self.iteration,
            "source": self.source,
            "action_vectors": vectors,
            "std_parameters_after_update": std,
            "groups": groups,
            "scheduler_kl_per_minibatch": self.kl,
            "measured_kl_per_minibatch": self.measured_kl,
            "measured_kl_scope": "Old versus current distribution on original samples. Reuses scheduler KL for adaptive PPO.",
            "ppo_clip_fraction_per_minibatch": self.ppo_clip,
            "learning_rate_after_update": alg.learning_rate,
            "ppo": {
                "learning_rate": alg.learning_rate,
                "kl": torch.stack(self.measured_kl).mean(),
                "clip_fraction": torch.stack(self.original_clip).mean(),
                "clip_fraction_with_augmentation": torch.stack(self.ppo_clip).mean(),
                **{k: v for k, v in losses.items() if k in ("value", "entropy", "surrogate")
                   or k.startswith(("estimator_rmse_", "estimator_bias_"))},
            },
            "nonterminal_reward": rewards,
            "reward_terms": {name: {"raw_mean": float(total[1] / total[0]),
                                     "weighted_mean_per_tick": float(total[2] / total[0])}
                             for name, total in self.term_totals.items()},
            "command_time_exposure": {
                name: {
                    "environment_seconds": values["sample_count"] * self.env.dt,
                    "fraction": values["sample_count"] / rewards["all"]["sample_count"],
                }
                for name, values in rewards.items() if name != "all"
            },
            "slew_definition": "Consecutive clipped/scaled targets on sampled rollout states, excluding reset boundaries; mean path is a counterfactual at those same states; no extra policy calls",
        }
        if self.tracking is not None:
            row["tracking_by_family"] = {
                name: dict(zip(("vx_mae_m_s", "vy_mae_m_s", "yaw_mae_rad_s"),
                               (errors / rewards[name]["sample_count"]).tolist()))
                for name, errors in zip(("all", "unlabelled_initial", *self.families), self.tracking)
                if name in rewards
            }
        if stop_vx is not None:
            mean, absolute, bias, mae = stop_vx.tolist()
            row["stop_vx"] = {"samples": int(self.rollout["stop_vx"][1]),
                              "mean_m_s": mean, "mean_abs_m_s": absolute,
                              "estimator_bias_m_s": bias, "estimator_mae_m_s": mae}
        row["body_posture_by_family"] = {
            name: {"samples": int(v[0]), "signed_mean_roll_pitch_rad": (v[1:3]/v[0]).tolist(),
                   "rms_roll_pitch_rad": (v[3:5]/v[0]).sqrt().tolist()}
            for name, v in zip(self.families, self.posture) if v[0] > 0}
        row["posture_scope"] = "Valid rollout states by current command family, including command transients; base quaternion extrinsic xyz, not mesh tilt"
        if self.recovery_by_family is not None:
            # Constant infinite-horizon continuation value equal to an immediate terminal cost.
            threshold = self.env.reward_scales["termination"] * (1. - alg.gamma)
            row["fall_break_even_reward_per_tick"] = threshold
            row["recovery_by_family"] = {}
            for name, v in zip(("all", "unlabelled_initial", *self.families), self.recovery_by_family.tolist()):
                if name not in rewards:
                    continue
                recovery, catching, outside, reward_sum, falls, recovery_falls = v
                row["recovery_by_family"][name] = {
                    "recovery_s": recovery * self.env.dt, "catch_s": catching * self.env.dt,
                    "catch_outside_disturbance_s": outside * self.env.dt,
                    "recovery_fraction": recovery / rewards[name]["sample_count"],
                    "recovery_raw_nonterminal_mean": reward_sum / recovery if recovery else None,
                    "falls": int(falls), "falls_in_recovery": int(recovery_falls),
                }
            row["catch_window_definition"] = "During a push or the following second, or the first second after a nonnominal reset. All catches may trigger recovery."
        if self.scrubbing is not None and self.scrubbing[0] > 0:
            n, negative, speed2 = self.scrubbing.tolist()
            contact_speed = hasattr(self.env, "wheel_contact_lateral_speed")
            metric = "loaded_contact_lateral_rms_m_s" if contact_speed else "loaded_center_lateral_rms_m_s"
            row["lateral_scrubbing"] = {"valid_demand_samples": int(n), "negative_nonterminal_reward_fraction": negative/n,
                metric: (speed2/n)**.5,
                "definition": ("Load-weighted lateral contact-point speed" if contact_speed
                               else "Loaded cylinder-center lateral velocity surrogate")
                              + ", RMS across all four wheels during step demand (unloaded wheels count as zero)"}
        if self.command_holds is not None:
            row["command_hold_time_exposure"] = {
                "range_s": [self.env.cfg.commands.holds["long_hold_s"], self.env.cfg.commands.holds["extended_hold_s"]],
                "environment_seconds": self.command_holds * self.env.dt,
                "fraction": self.command_holds / rewards["all"]["sample_count"],
                "definition": "Actual rollout ticks in selected long/extended holds, including episode truncation"}
        with self.path.open("a") as stream:
            stream.write(json.dumps(json_safe(row), allow_nan=False) + "\n")
        self.iteration += 1
        self.reset_aggregates()
