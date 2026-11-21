"""Export and verify the original AIM 2025 Real_SAFMN++ model for Scalerina."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F


SOURCE_URL = (
    "https://raw.githubusercontent.com/sunny2109/SAFMN/"
    "1c983dad81b07b503481a57a4d7de308d920a28b/"
    "AIM2025_EPSR/Real-Time-4K-Perceptual-SR-Challenge-2025-main/"
)


def fetch_source(folder, relative_path, expected_blob):
    with urlopen(SOURCE_URL + relative_path, timeout=60) as response:
        data = response.read()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
    if blob != expected_blob:
        raise ValueError(f"Unexpected Git blob for {relative_path}: {blob}")
    local_path = folder / Path(relative_path).name
    local_path.write_bytes(data)
    return local_path


class AdaptiveMaxPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, factor):
        height, width = features.shape[-2:]
        return F.adaptive_max_pool2d(features, (height // factor, width // factor))

    @staticmethod
    def symbolic(graph, features, factor):
        # PyTorch's adaptive MaxPool does not export these dynamic output sizes.
        # The same rectangular maxima can be computed independently by axis.
        def int64(value):
            return graph.op("Constant", value_t=torch.tensor(value, dtype=torch.int64))

        def pool_axis(data, axis):
            length = graph.op("Gather", graph.op("Shape", data), int64(axis), axis_i=0)
            count = graph.op("Div", length, int64(factor))
            bins = graph.op("Range", int64(0), count, int64(1))
            starts = graph.op("Div", graph.op("Mul", bins, length), count)
            # Inclusive final index of each bin: ceil((i+1)*length/count) - 1.
            numerator = graph.op("Sub", graph.op("Mul", graph.op("Add", bins, int64(1)), length), int64(1))
            lasts = graph.op("Div", numerator, count)
            # Each bin is at most twice the factor wide. Repeat its last
            # value to make every gather row the same length.
            offsets = int64(list(range(2 * factor)))
            indices = graph.op("Min", graph.op("Add", graph.op("Unsqueeze", starts, int64([1])), offsets),
                               graph.op("Unsqueeze", lasts, int64([1])))
            gathered = graph.op("Gather", data, indices, axis_i=axis)
            return graph.op("ReduceMax", gathered, int64([axis + 1]), keepdims_i=0)

        result = pool_axis(pool_axis(features, 2), 3)
        return result.setType(features.type().with_sizes([None, None, None, None]))


class SpatialModulation(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.filters = original.mfr
        self.combine = original.aggr
        self.activation = original.act

    def forward(self, features):
        size = features.shape[-2:]
        branches = features.chunk(len(self.filters), dim=1)
        filtered = []
        for level, (branch, convolution) in enumerate(zip(branches, self.filters)):
            if level:
                branch = AdaptiveMaxPool.apply(branch, 2 ** level)
            branch = convolution(branch)
            if level:
                branch = F.interpolate(branch, size=size, mode="nearest")
            filtered.append(branch)
        return self.activation(self.combine(torch.cat(filtered, dim=1))) * features


class ClampRgb(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, rgb):
        return self.model(rgb).clamp(0.0, 1.0)


def load_reference(work):
    source = fetch_source(work, "models/safmn.py", "e1a05682498be7db08347452430bb10ab8ea4369")
    checkpoint = fetch_source(work, "model_zoo/SAFMN-L.pth", "b0fb98558b67f8d7e5782ad6cf2f28936f21e366")
    spec = importlib.util.spec_from_file_location("upstream_safmn", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    reference = upstream.SAFMN(dim=96, n_blocks=16, ffn_scale=2.0, upscaling_factor=4)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    reference.load_state_dict(weights.get("params_ema", weights), strict=True)
    return reference.eval()


@torch.no_grad()
def export(output, manifest, work):
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(2025)
    reference = load_reference(work)
    shapes = ((32, 48), (37, 53), (8, 11), (62, 94), (119, 177))
    inputs = [torch.rand(1, 3, height, width, generator=generator) for height, width in shapes]
    expected = [reference(rgb).clamp(0.0, 1.0).numpy() for rgb in inputs]

    for block in reference.feats:
        block.safm = SpatialModulation(block.safm)
    model = ClampRgb(reference).eval()
    for rgb, original in zip(inputs, expected):
        np.testing.assert_array_equal(model(rgb).numpy(), original)

    torch.onnx.export(
        model, (inputs[0],), str(output), opset_version=20, dynamo=False,
        input_names=["rgb"], output_names=["upscaled"],
        dynamic_axes={
            "rgb": {2: "height", 3: "width"},
            "upscaled": {2: "height_x4", 3: "width_x4"},
        },
    )
    onnx.checker.check_model(str(output), full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])
    for (height, width), rgb, original in zip(shapes, inputs, expected):
        actual, = session.run(None, {"rgb": rgb.numpy()})
        assert actual.shape == (1, 3, height * 4, width * 4), actual.shape
        np.testing.assert_allclose(actual, original, rtol=1e-4, atol=2e-4)
        print(f"Real_SAFMN++ original vs ONNX at {width}x{height}: "
              f"max RGB difference {np.max(np.abs(actual - original)):.7g}")

    with output.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    manifest.write_text(json.dumps({"size": output.stat().st_size, "sha256": digest}) + "\n",
                        encoding="utf-8")
    print(f"{output.name} | {output.stat().st_size} bytes | SHA-256 {digest}")


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
