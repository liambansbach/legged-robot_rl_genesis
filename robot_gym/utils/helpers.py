"""Shared CLI, configuration conversion, checkpoint selection and seeding."""

import os
import torch
import numpy as np
import random
import argparse

def class_to_dict(obj) -> dict:
    if not  hasattr(obj,"__dict__"):
        return obj
    result = {}
    for key in dir(obj):
        if key.startswith("_"):
            continue
        element = []
        val = getattr(obj, key)
        if callable(val):
            continue
        if isinstance(val, list):
            for item in val:
                element.append(class_to_dict(item))
        else:
            element = class_to_dict(val)
        result[key] = element
    return result

def update_class_from_dict(obj, values):
    """Restore nested config objects; authored dictionaries replace dictionaries."""
    for key, value in values.items():
        if key.startswith("_"):
            raise ValueError(f"Private configuration key is not supported: {key}")
        current = getattr(obj, key, None)
        if isinstance(value, dict) and current is not None and hasattr(current, "__dict__"):
            update_class_from_dict(current, value)
        else:
            setattr(obj, key, value)


def set_seed(seed):
    if seed == -1:
        seed = np.random.randint(0, 10000)
    print("Setting seed: {}".format(seed))
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_load_path(root, load_run=-1, checkpoint=-1):
    if not os.path.isdir(root) and not (load_run is not None and os.path.isabs(str(load_run))):
        raise ValueError(f"No runs in this directory: {root}")

    if str(load_run) == "-1":
        load_run = -1
    if str(checkpoint) == "-1":
        checkpoint = -1

    if load_run == -1:
        runs = [
            os.path.join(root, run)
            for run in os.listdir(root)
            if run != "exported" and os.path.isdir(os.path.join(root, run)) 
        ]

        if len(runs) == 0:
            raise ValueError(f"No runs in this directory: {root}")

        # Robust across month changes: use filesystem modification time
        runs.sort(key=os.path.getmtime)
        load_run = runs[-1]
    else:
        load_run = os.path.join(root, load_run)

    if not os.path.isdir(load_run):
        raise ValueError(f"Run directory does not exist: {load_run}")

    if checkpoint == -1:
        models = [
            file
            for file in os.listdir(load_run)
            if file.startswith("model") and file.endswith(".pt")
        ]

        if len(models) == 0:
            raise ValueError(f"No model checkpoints found in: {load_run}")

        # Prefer model_final.pt if it exists
        if "model_final.pt" in models:
            model = "model_final.pt"
        else:
            def model_iteration(filename):
                stem = os.path.splitext(filename)[0]  # model_100 -> model_100
                try:
                    return int(stem.split("_")[-1])
                except ValueError:
                    return -1

            models.sort(key=model_iteration)
            model = models[-1]
    else:
        model = f"model_{checkpoint}.pt"

    load_path = os.path.join(load_run, model)

    if not os.path.isfile(load_path):
        raise ValueError(f"Checkpoint does not exist: {load_path}")

    return load_path

def update_cfg_from_args(env_cfg, cfg_train, args, *, replay=False):
    """Return the effective config pair. Resume uses the exact saved objects and schema."""
    from robot_gym.utils.task_registry import task_registry
    if env_cfg is not None and env_cfg.asset.name != task_registry.env_cfgs[args.task].asset.name:
        raise ValueError(f"Configuration asset {env_cfg.asset.name!r} conflicts with task {args.task!r}")
    task = task_registry.get_task_class(args.task)
    if args.resume and not replay:
        if getattr(args, "init_stage_from", None):
            raise ValueError("--init_stage_from starts a separate truth-input training run")
        saved_env, saved_train, checkpoint = task_registry.load_saved_run(args, replay=False)
        args.resolved_checkpoint = str(checkpoint)
        # A current config class can expose new class defaults even after its
        # instance dictionary is replaced. Keep the saved object's exact fields.
        if env_cfg is not None:
            env_cfg = saved_env
        if cfg_train is not None:
            cfg_train = saved_train
    if not replay:
        task.configure(env_cfg, cfg_train, args)
    from robot_gym.utils.velocity_estimator import configure
    configure(env_cfg, args, cfg_train)
    if env_cfg is not None:
        if args.num_envs is not None:
            env_cfg.env.num_envs = args.num_envs
        if args.seed is not None:
            env_cfg.seed = args.seed
        if args.training_diagnostics:
            env_cfg.env.record_command_families = True
    if cfg_train is not None:
        if args.seed is not None:
            cfg_train.seed = args.seed
        if getattr(args, "logger", None):
            cfg_train.runner.logger = args.logger
        # alg runner parameters
        if args.max_iterations is not None:
            cfg_train.runner.max_iterations = args.max_iterations
        if args.resume:
            cfg_train.runner.resume = args.resume
        if args.experiment_name is not None:
            cfg_train.runner.experiment_name = args.experiment_name
        if args.run_name is not None:
            cfg_train.runner.run_name = args.run_name
        if args.load_run is not None:
            cfg_train.runner.load_run = args.load_run
        if args.checkpoint is not None:
            cfg_train.runner.checkpoint = args.checkpoint

    return env_cfg, cfg_train

def get_args(*, play=False):
    parser = argparse.ArgumentParser(description="RL Policy")
    if play:
        parser.add_argument("--allow_untrained_commands", action="store_true",
                            help="Manual control: send combined commands outside the task's trained envelope unchanged")
        from robot_gym.utils.terrain import MILD_PATCHES
        parser.add_argument("--terrain", choices=("current", "plane"),
                            help="Override the saved training terrain for this replay")
        parser.add_argument("--terrain_patch", "--preview_terrain", choices=MILD_PATCHES,
                            help="Start each episode on this mild terrain patch")
        parser.add_argument("--follow_camera", action="store_true", help="Follow the first robot in the viewer")

    custom_parameters = [
        {"name": "--estimator_init", "action": "store_true", "help": "Initialize a new estimator from a full actor checkpoint; requires --resume"},
        {"name": "--estimator_stage", "choices": ["warmup", "finetune"], "help": "Explicit stage; omitted restores the saved stage"},
        {"name": "--velocity_source", "choices": ["truth", "estimated"], "help": "Replay input; estimator checkpoints default to estimated from startup"},
        {"name": "--sensor_delay_steps", "type": int, "help": "Estimator-path sensor delay in policy ticks; unmeasured sensitivity setting"},
        {"name": "--sensor_hold_steps", "type": int, "help": "Estimator-path coherent sensor acquisition interval"},
        {"name": "--training_seconds", "type": float, "default": 1800, "help": "Estimator training wall-time budget including previous stages (seconds)"},
        {"name": "--estimator_screen", "action": "store_true", "help": "Matched estimator screen through the shared evaluation entry point"},
        {"name": "--comparison_checkpoint", "help": "Comparison actor checkpoint for estimator screening or a Go2-W truth recovery screen"},
        {"name": "--onnx", "action": "store_true", "help": "Also export ONNX and validate recorded histories with ONNX Runtime"},
        {"name": "--parity_histories", "help": "Screen NPZ containing recorded histories for ONNX parity"},
        {"name": "--export_dir", "help": "Optional fresh export directory; existing exports are never overwritten"},
        {"name": "--training_diagnostics", "action": "store_true", "help": "Opt-in RSL-RL and unclipped reward JSONL diagnostics"},
        {"name": "--output", "default": "evaluation", "help": "Evaluation output directory"},
        {"name": "--logger", "choices": ["tensorboard", "wandb"], "help": "Override training logger"},
        {"name": "--steps", "type": int, "help": "Replay policy ticks; default 1000, or unlimited in manual play; spans episode resets"},
        {"name": "--episode_length_s", "type": float, "help": "Replay episode timeout in seconds; session length is still --steps"},
        {"name": "--export", "action": "store_true", "help": "Opt-in replay export under the selected run/exported/model_<checkpoint>"},
        {"name": "--command_vx", "type": float, "help": "Fixed play vx in m/s; omitted axes default to zero"},
        {"name": "--command_vy", "type": float, "help": "Fixed play vy in m/s; omitted axes default to zero"},
        {"name": "--command_yaw", "type": float, "help": "Fixed play yaw rate in rad/s; omitted axes default to zero"},
        {"name": "--manual_control", "action": "store_true", "help": "Play only: hold W/S, A/D, Q/E in a keyboard input window to command the policy"},
        {"name": "--task", "type": str, "default": "dodo", "help": "Resume training or start testing from a checkpoint. Overrides config file if provided."},
        {"name": "--resume", "action": "store_true", "default": False, "help": "Resume training from a checkpoint"},
        {"name": "--experiment_name", "type": str, "help": "Name of the experiment to run or load. Overrides config file if provided."},
        {"name": "--run_name", "type": str, "help": "Training output label; compatibility replay selector when --load_run is absent"},
        {"name": "--load_run", "type": str, "help": "Saved run directory for replay or explicit training resume; -1 selects the latest run"},
        {"name": "--checkpoint", "type": int, "help": "Saved model checkpoint number. If -1: will load the last checkpoint. Overrides config file if provided."},
        {"name": "--headless", "action": "store_true", "default": False, "help": "Force display off at all times"},
        {"name": "--num_envs", "type": int, "help": "Number of environments to create. Overrides config file if provided."},
        {"name": "--seed", "type": int, "help": "Random seed. Overrides config file if provided."},
        {"name": "--max_iterations", "type": int, "help": "Maximum number of training iterations. Overrides config file if provided."},
    ]

    for param in custom_parameters:
        param = param.copy()
        name = param.pop("name")
        parser.add_argument(name, **param)
    # One device runs Genesis physics, PPO and inference. --rl_device is the historical name.
    parser.add_argument("--device", "--rl_device", dest="device", default="cuda:0",
                        help="Device for simulation, learning and inference: cpu or cuda")

    from robot_gym.utils.task_registry import task_registry
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--task", default="dodo")
    task_name = selection.parse_known_args()[0].task
    add_task_arguments = getattr(task_registry.get_task_class(task_name), "add_arguments", None)
    if add_task_arguments:
        add_task_arguments(parser)
    args = parser.parse_args()
    args._steps_explicit = args.steps is not None
    if args.steps is None:
        args.steps = 1000
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.episode_length_s is not None and (not np.isfinite(args.episode_length_s) or args.episode_length_s <= 0):
        parser.error("--episode_length_s must be finite and positive")
    if args.onnx and not args.export:
        parser.error("--onnx requires --export")
    if args.estimator_init and (not args.resume or args.estimator_stage == 'finetune'):
        parser.error("--estimator_init requires --resume and the warmup stage")
    if not np.isfinite(args.training_seconds) or args.training_seconds <= 0:
        parser.error("--training_seconds must be finite and positive")

    device_type, separator, device_id = args.device.partition(":")
    if device_type not in ("cpu", "cuda") or (separator and (device_type != "cuda" or not device_id.isdecimal())):
        parser.error("--device must be cpu, cuda or cuda:<index>")
    if device_type == "cuda" and int(device_id or 0) != 0:
        # gs.init receives only the backend and uses torch's current CUDA device (0 here).
        # Accepting cuda:1 would place PPO and physics on different GPUs.
        parser.error("Select another GPU with CUDA_VISIBLE_DEVICES and pass --device cuda")
    # Compatibility attributes for existing scripts and saved CLI manifests.
    args.rl_device = args.sim_device = args.device
    args.sim_device_type, args.sim_device_id = device_type, int(device_id or 0)

    return args
