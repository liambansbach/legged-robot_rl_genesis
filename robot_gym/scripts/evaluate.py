"""Evaluate a saved policy against the selected task's command schedules."""

import robot_gym.envs  # Register task-specific CLI arguments.
from robot_gym.utils.helpers import get_args


if __name__ == "__main__":
    args = get_args()
    if args.task == "go2w" and args.estimator_screen:
        if args.screen_actuation != "saved" or args.screen_sensor_stress:
            raise ValueError("Motor and sensor screen settings require recovery_screen or rolling_transitions")
        from robot_gym.envs.go2w.evaluation.estimator import evaluate_estimator as evaluate
    elif args.task == "go2w":
        from robot_gym.envs.go2w.evaluation.evaluate import evaluate
    else:
        from robot_gym.utils.estimator_evaluation import evaluate
    evaluate(args)
