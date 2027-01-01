"""Adapt the published Remaster DRUNet ONNX graph for Scalerina."""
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


if __name__ == "__main__":
    source, destination, *dependencies = sys.argv[1:]
    if dependencies:
        sys.path.insert(0, str(Path(dependencies[0]).resolve()))
    import onnx

    model = onnx.load(source)
    prepare_remaster(model)
    onnx.checker.check_model(model)
    onnx.save(model, destination)
