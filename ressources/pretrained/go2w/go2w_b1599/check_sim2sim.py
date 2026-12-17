"""Run B1599 inference on simulated histories without Genesis or a live robot."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parent


def check_digest(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Hash mismatch for {path.name}")


def compare(name, actual, expected, tolerance=2e-5):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"{name}: unexpected shape or non-finite value")
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=2e-5, err_msg=name)
    print(f"{name} OK, max absolute error {np.max(np.abs(actual - expected)):.7g}")


def check_adapter(path, contract, reference):
    """Compare issued actions and motor targets after mapping them back to policy order."""
    wheels = np.array([contract["control_type"][j] == "V" for j in contract["joint_order"]])
    targets = reference * np.asarray(contract["action_scale"])
    targets[:, ~wheels] += np.asarray(contract["default_joint_angles"])[~wheels]
    with np.load(path, allow_pickle=False) as data:
        compare("Action for next frame", data["issued_actions"], reference)
        compare("Leg targets [rad]", data["targets"][:, ~wheels], targets[:, ~wheels])
        compare("Wheel targets [rad/s]", data["targets"][:, wheels], targets[:, wheels], 1.5e-4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="Optional simulator outputs in policy order (NPZ)")
    args = parser.parse_args()
    contract = json.loads((ROOT / "contract.json").read_text(encoding="utf-8"))
    if contract["interface_version"] != 4:
        raise ValueError("Expected per-joint action bounds from interface v4")
    model = ROOT / "policy.onnx"
    samples = ROOT / "parity_samples.npz"
    check_digest(model, contract["onnx_sha256"])
    check_digest(samples, contract["parity_samples_sha256"])
    check_digest(ROOT / "checkpoint/config.yaml", contract["source_config_sha256"])
    check_digest(ROOT / "checkpoint/model_1599.pt", contract["checkpoint_sha256"])
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    with np.load(samples, allow_pickle=False) as data:
        if str(data["checkpoint_sha256"]) != contract["checkpoint_sha256"]:
            raise ValueError("Parity samples belong to a different checkpoint")
        history = data["histories"]
        shape = (contract["onnx_parity"]["samples"], *contract["external_input"]["shape"][1:])
        if history.shape != shape or history.dtype != np.float32 or not np.isfinite(history).all():
            raise ValueError(f"Expected finite float32 histories with shape {shape}")
        actions, velocity = session.run(contract["outputs"], {contract["external_input"]["name"]: history})
        reference = data["expected_actions"]
        compare("ONNX actions", actions, reference)
        compare("ONNX velocity", velocity, data["expected_velocity"])
        bounds = np.asarray(contract["action_bound"])
        np.testing.assert_array_equal(bounds, data["action_bound"])
        fields = contract["estimator"]["features"]["fields"]
        previous = next(f for f in fields if f["name"] == "previous_issued_clipped_action")
        issued = history[:, :, previous["start"]:previous["stop"]]
        if (np.abs(actions) > bounds + 1e-6).any() or (np.abs(issued) > bounds + 1e-6).any():
            raise ValueError("Out-of-range action")
        if args.adapter:
            check_adapter(args.adapter, contract, reference)
        print(f"Verified {len(history)} histories. Closed-loop behavior requires separate testing.")


if __name__ == "__main__":
    main()
