#!/usr/bin/env python3
"""Generate dummy ONNX models for integration testing.

Produces two models with known weights so that inference outputs are
deterministic and verifiable:

  test_dynamic.onnx      - single input (batch, 4), single output (batch, 2), dynamic batch
  test_multi_input.onnx  - two inputs (batch, 3) + (batch, 5), single output (batch, 2), dynamic batch
  test_mixed_batch.onnx  - inputs rows (n, 3) and index (m,) with independent batches,
                           outputs picked (m, 1) and doubled (n, 3)

Build TensorRT engines from these with trtexec:

  trtexec --onnx=test/test_dynamic.onnx --saveEngine=test/test_dynamic.engine \
          --minShapes=input:1x4 --optShapes=input:4x4 --maxShapes=input:8x4

  trtexec --onnx=test/test_multi_input.onnx --saveEngine=test/test_multi_input.engine \
          --minShapes=input_a:1x3,input_b:1x5 --optShapes=input_a:4x3,input_b:4x5 \
          --maxShapes=input_a:8x3,input_b:8x5

  trtexec --onnx=test/test_mixed_batch.onnx --saveEngine=test/test_mixed_batch.engine \
          --minShapes=rows:1x3,index:1 --optShapes=rows:2x3,index:4 \
          --maxShapes=rows:4x3,index:8
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SCRIPT_DIR = Path(__file__).parent


def make_dynamic_model():
    """Single input, single output, dynamic batch.

    Graph: output = relu(input @ W + B)
    Input: (batch, 4) Output: (batch, 2)

    W is [[1, 0],    B is [0.5, -0.5]
          [0, 1],
          [1, 1],
          [0, 0]]

    So for input [1, 2, 3, 4]:
      matmul = [1*1+2*0+3*1+4*0, 1*0+2*1+3*1+4*0] = [4, 5]
      add    = [4.5, 4.5]
      relu   = [4.5, 4.5]
    """
    W = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.float32)
    B = np.array([0.5, -0.5], dtype=np.float32)

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["input", "W"], ["matmul_out"]),
            helper.make_node("Add", ["matmul_out", "B"], ["add_out"]),
            helper.make_node("Relu", ["add_out"], ["output"]),
        ],
        "dynamic_batch",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 4])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 2])],
        initializer=[
            numpy_helper.from_array(W, name="W"),
            numpy_helper.from_array(B, name="B"),
        ],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    path = SCRIPT_DIR / "test_dynamic.onnx"
    onnx.save(model, str(path))
    print(f"wrote {path}")


def make_multi_input_model():
    """Two inputs concatenated, single output, dynamic batch.

    Graph: output = concat(input_a, input_b) @ W
    input_a: (batch, 3), input_b: (batch, 5) -> concat -> (batch, 8) -> matmul -> (batch, 2)

    W is [[1, 0],    (8x2 - sums first 3 and last 5 elements separately)
          [1, 0],
          [1, 0],
          [0, 1],
          [0, 1],
          [0, 1],
          [0, 1],
          [0, 1]]

    So for input_a=[1,2,3], input_b=[1,1,1,1,1]:
      concat  = [1,2,3,1,1,1,1,1]
      output  = [1+2+3, 1+1+1+1+1] = [6, 5]
    """
    W = np.zeros((8, 2), dtype=np.float32)
    W[:3, 0] = 1.0  # first 3 rows sum into output[0]
    W[3:, 1] = 1.0  # last 5 rows sum into output[1]

    graph = helper.make_graph(
        [
            helper.make_node("Concat", ["input_a", "input_b"], ["concat_out"], axis=1),
            helper.make_node("MatMul", ["concat_out", "W"], ["output"]),
        ],
        "multi_input",
        [
            helper.make_tensor_value_info(
                "input_a", TensorProto.FLOAT, ["batch", 3]
            ),
            helper.make_tensor_value_info(
                "input_b", TensorProto.FLOAT, ["batch", 5]
            ),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 2])],
        initializer=[numpy_helper.from_array(W, name="W")],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    path = SCRIPT_DIR / "test_multi_input.onnx"
    onnx.save(model, str(path))
    print(f"wrote {path}")


def make_mixed_batch_model():
    """Two inputs whose leading dimensions vary independently.

    Graph: picked  = sum(gather(rows, index), axis=1)
           doubled = rows * 2
    rows: (n, 3), index: (m,) int64 -> picked: (m, 1), doubled: (n, 3)

    So for rows=[[1,2,3],[10,20,30]], index=[1,0,1]:
      picked  = [[60], [6], [60]]
      doubled = [[2,4,6], [20,40,60]]
    """
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["rows", "index"], ["gathered"], axis=0),
            helper.make_node("ReduceSum", ["gathered", "axes"], ["picked"], keepdims=1),
            helper.make_node("Mul", ["rows", "two"], ["doubled"]),
        ],
        "mixed_batch",
        [
            helper.make_tensor_value_info("rows", TensorProto.FLOAT, ["n", 3]),
            helper.make_tensor_value_info("index", TensorProto.INT64, ["m"]),
        ],
        [
            helper.make_tensor_value_info("picked", TensorProto.FLOAT, ["m", 1]),
            helper.make_tensor_value_info("doubled", TensorProto.FLOAT, ["n", 3]),
        ],
        initializer=[
            numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes"),
            numpy_helper.from_array(np.array(2.0, dtype=np.float32), name="two"),
        ],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    path = SCRIPT_DIR / "test_mixed_batch.onnx"
    onnx.save(model, str(path))
    print(f"wrote {path}")


def make_bench_model(num_layers=16, hidden_dim=512):
    """Deep MLP for benchmarking CUDA graph capture/replay overhead.

    Graph: input -> (matmul -> relu) * (N-1) -> matmul -> output
    All weight matrices are hidden_dim x hidden_dim with small random values.
    The many sequential ops generate enough kernel launches that the CPU-side
    dispatch cost becomes measurable vs. a single graph launch.

    Build TensorRT engine:

      trtexec --onnx=test/bench_deep_mlp.onnx --saveEngine=test/bench_deep_mlp.engine \\
              --minShapes=input:1x512 --optShapes=input:16x512 --maxShapes=input:64x512
    """
    rng = np.random.default_rng(42)
    nodes = []
    initializers = []

    prev = "input"
    for i in range(num_layers):
        w_name = f"W_{i}"
        mm_out = f"mm_{i}"

        W = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float32) * 0.02
        initializers.append(numpy_helper.from_array(W, name=w_name))

        is_last = i == num_layers - 1
        out_name = "output" if is_last else mm_out
        nodes.append(helper.make_node("MatMul", [prev, w_name], [out_name]))

        if not is_last:
            relu_out = f"relu_{i}"
            nodes.append(helper.make_node("Relu", [mm_out], [relu_out]))
            prev = relu_out

    graph = helper.make_graph(
        nodes,
        "bench_deep_mlp",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", hidden_dim])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", hidden_dim])],
        initializer=initializers,
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    path = SCRIPT_DIR / "bench_deep_mlp.onnx"
    onnx.save(model, str(path))
    print(f"wrote {path} ({num_layers} layers, hidden_dim={hidden_dim})")


if __name__ == "__main__":
    make_dynamic_model()
    make_multi_input_model()
    make_mixed_batch_model()
    make_bench_model()
