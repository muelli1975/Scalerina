"""Adapt the published 1× ONNX graphs for Scalerina."""
from pathlib import Path
import sys


def prepare_remaster(model):
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    for port in (*graph.input, *graph.output, *graph.value_info):
        if port.type.tensor_type.elem_type == TensorProto.FLOAT16:
            port.type.tensor_type.elem_type = TensorProto.FLOAT
    for tensor in graph.initializer:
        if tensor.data_type == TensorProto.FLOAT16:
            values = numpy_helper.to_array(tensor).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))

    # The three downsampling stages require dimensions divisible by eight.
    # Pad the bottom and right edges, then crop the output back to its input size.
    constants = {"axes_hw": [2, 3], "eight": [8], "zeros": [0, 0], "pad_prefix": [0] * 6}
    for name, values in constants.items():
        graph.initializer.append(numpy_helper.from_array(np.array(values, dtype=np.int64), name))
    body = list(graph.node)
    for node in body:
        for index, name in enumerate(node.input):
            if name == "input":
                node.input[index] = "aligned_rgb"
        for index, name in enumerate(node.output):
            if name == "output":
                node.output[index] = "restored_rgb"

    op = helper.make_node
    del graph.node[:]
    graph.node.extend([
        op("Shape", ["input"], ["shape"]),
        op("Gather", ["shape", "axes_hw"], ["hw"], axis=0),
        op("Mod", ["hw", "eight"], ["remainder"]),
        op("Sub", ["eight", "remainder"], ["complement"]),
        op("Mod", ["complement", "eight"], ["pad_hw"]),
        op("Concat", ["pad_prefix", "pad_hw"], ["pads"], axis=0),
        op("Pad", ["input", "pads"], ["aligned_rgb"], mode="edge"),
        *body,
        op("Slice", ["restored_rgb", "zeros", "hw", "axes_hw"], ["output"]),
    ])


def prepare_denoise(model):
    from onnx import TensorProto, helper

    graph = model.graph
    named = {node.name: node for node in graph.node}
    weights = {tensor.name: tensor for tensor in graph.initializer}
    graph.initializer.extend([
        helper.make_tensor("restoration_channel_axis", TensorProto.INT64, [1], [1]),
        helper.make_tensor("restoration_channel_end", TensorProto.INT64, [1], [64]),
        helper.make_tensor("restoration_channel_start", TensorProto.INT64, [1], [16]),
    ])
    nodes = []
    for node in graph.node:
        if node.op_type != "ScatterND":
            nodes.append(node)
            continue
        # The source model computes the first 16 channels with a 17×17
        # convolution and copies channels 16–63. Concatenating these tensors
        # avoids the exporter-generated scatter indices and their dynamic shapes.
        convolution = named[node.name.removesuffix("/ScatterND") + "/conv/Conv"]
        if weights[convolution.input[1]].dims[:2] != [16, 16]:
            raise ValueError(f"Unexpected RealPLKSR channel split at {node.name}")
        remainder = node.output[0] + "_unchanged"
        nodes.extend([
            helper.make_node("Slice", [node.input[0], "restoration_channel_start",
                                       "restoration_channel_end", "restoration_channel_axis"], [remainder]),
            helper.make_node("Concat", [convolution.output[0], remainder], list(node.output), axis=1),
        ])

    # Preserve graph order while dropping the shape and index calculations
    # that were only consumed by the replaced ScatterND operations.
    required = {port.name for port in graph.output}
    retained = []
    for node in reversed(nodes):
        if required.intersection(node.output):
            retained.append(node)
            required.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(retained))


if __name__ == "__main__":
    method, source, destination, *dependencies = sys.argv[1:]
    if dependencies:
        sys.path.insert(0, str(Path(dependencies[0]).resolve()))
    import onnx

    model = onnx.load(source)
    {"remaster_drunet": prepare_remaster, "denoise_realplksr": prepare_denoise}[method](model)
    onnx.checker.check_model(model)
    onnx.save(model, destination)
