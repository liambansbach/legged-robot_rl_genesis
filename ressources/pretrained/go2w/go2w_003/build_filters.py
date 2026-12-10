"""Build the two leg-velocity filter variants of the Go2-W 003 ONNX policy."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


BASE_SHA256 = "3e2a69fd768bf4b0756ffc5f5177f9ef1e33d5e480cd911a2203f348b726521b"


def build(model_bytes, weight):
    model = onnx.load_model_from_string(model_bytes)
    graph = model.graph
    # Both the actor and the estimator receive the same filtered history.
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == "history":
                node.input[i] = "dq_window"
    # Joint velocities start at slot 21. Each leg contributes hip, thigh, calf, wheel.
    mask = np.zeros(55, dtype=bool)
    for leg in range(4):
        mask[21 + 4 * leg:24 + 4 * leg] = True
    for name, value in (("dq_mask", mask), ("dq_current", np.float32(1 - weight)),
                        ("dq_previous", np.float32(weight))):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
    frames = [f"dq_frame_{i}" for i in range(5)]
    nodes = [helper.make_node("Split", ["history"], frames, axis=1)]
    filtered = [frames[0]]
    for i, frame in enumerate(frames[1:], 1):
        cur, prev, mixed, out = [f"dq_{s}_{i}" for s in ("cur", "prev", "mixed", "out")]
        nodes.extend([
            helper.make_node("Mul", [frame, "dq_current"], [cur]),
            helper.make_node("Mul", [filtered[-1], "dq_previous"], [prev]),
            helper.make_node("Add", [cur, prev], [mixed]),
            helper.make_node("Where", ["dq_mask", mixed, frame], [out]),
        ])
        filtered.append(out)
    nodes.append(helper.make_node("Concat", filtered, ["dq_window"], axis=1))
    original_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes + original_nodes)
    helper.set_model_props(model, {"source_onnx_sha256": BASE_SHA256, "leg_dq_previous_weight": str(weight),
                                   "history_filter": "oldest raw; four causal updates per 5-frame window"})
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for 003_dq25.onnx and 003_dq50.onnx")
    args = parser.parse_args()
    source = Path(__file__).with_name("policy.onnx").read_bytes()
    if hashlib.sha256(source).hexdigest() != BASE_SHA256:
        parser.error("The adjacent policy.onnx does not match the recorded 003 export.")
    args.output.mkdir(parents=True, exist_ok=True)
    for percent in (25, 50):
        target = args.output / f"003_dq{percent}.onnx"
        data = build(source, percent / 100)
        if target.exists():
            if target.read_bytes() != data:
                parser.error(f"{target} already exists with different contents")
        else:
            with target.open("xb") as output:
                output.write(data)
        print(f"{hashlib.sha256(data).hexdigest()}  {target}")
