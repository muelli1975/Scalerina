"""Export Loganavter's pinned Compact checkpoint to a dynamic FP32 ONNX graph."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from spandrel import ModelLoader
import torch


SOURCE_SHA256 = "599fc3e28391a04b3cd5798f05429888580ef4c672e88c9b33b12b15b9244eed"


class CompactRestoration(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.layers = torch.nn.Sequential(*network.body)

    def forward(self, rgb):
        # Pixel shuffle and the nearest-neighbor branch are identities at 1×.
        return (self.layers(rgb) + rgb).clamp(0, 1)


def export(source, destination):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("The RGB max Denoise checkpoint does not match the original release.")
    torch.set_num_threads(2)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    original = ModelLoader().load_from_state_dict(checkpoint["params_ema"])
    if original.architecture.id != "Compact" or (original.scale, original.input_channels, original.output_channels) != (1, 3, 3):
        raise ValueError("Expected a 1× RGB Compact model.")
    model = CompactRestoration(original.model).eval()
    generator = torch.Generator().manual_seed(42)
    example = torch.rand(1, 3, 32, 48, generator=generator)
    with torch.inference_mode():
        torch.onnx.export(model, example, destination, opset_version=17, dynamo=False,
                          input_names=["input"], output_names=["output"],
                          dynamic_axes={name: {2: "height", 3: "width"} for name in ("input", "output")})
        onnx.checker.check_model(destination, full_check=True)
        session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
        for height, width in ((32, 48), (57, 81)):
            sample = torch.rand(1, 3, height, width, generator=generator)
            expected = original(sample).numpy()
            actual, = session.run(["output"], {"input": sample.numpy()})
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-6)


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
