"""Export Helaman's verified SPAN checkpoint to standalone FP32 ONNX graphs."""
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import onnx
import onnxruntime as ort
from spandrel import ModelLoader
import torch
from torch import nn


class TwoPass(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, rgb):
        return self.model(self.model(rgb).clamp(0, 1))


def fuse_branches(parent):
    for name, child in parent.named_children():
        if hasattr(child, "update_params") and hasattr(child, "eval_conv"):
            child.update_params()
            assert not child.has_relu
            setattr(parent, name, child.eval_conv)
        else:
            fuse_branches(child)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    checkpoint = Path("multijpg.pth")
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == (
        "6951fda486a7e571391c61796ea4b8aac42a8381a53ffb66d8325223d7be4a0c")
    descriptor = ModelLoader().load_from_file(checkpoint)
    assert descriptor.scale == 4 and descriptor.architecture.id == "SPAN"
    original = descriptor.model.eval()
    model = ModelLoader().load_from_file(checkpoint).model.eval()
    fuse_branches(model)
    torch.manual_seed(17)
    samples = [torch.rand(1, 3, 11, 17), torch.rand(2, 3, 9, 13)]
    refs = [original(x) for x in samples]
    with ZipFile("multijpg-models.zip", "w", ZIP_DEFLATED) as archive:
        for network, suffix in [(model, ""), (TwoPass(model).eval(), "_2pass")]:
            path = Path("4xNomosUni_span_multijpg_fp32_opset17" + suffix + ".onnx")
            torch.onnx.export(network, samples[0], path, dynamo=False, opset_version=17,
                              input_names=["input"], output_names=["output"],
                              dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"},
                                            "output": {0: "batch", 2: "out_height", 3: "out_width"}})
            onnx.checker.check_model(str(path))
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            for x, ref in zip(samples, refs):
                expected = original(ref.clamp(0, 1)) if suffix else ref
                actual, = session.run(None, {"input": x.numpy()})
                delta = np.abs(actual.clip(0, 1) - expected.numpy().clip(0, 1))
                print(path.name, tuple(x.shape), "max pixel error", delta.max(), flush=True)
                assert actual.shape == tuple(expected.shape)
                assert float(delta.max()) < 0.005 and float(delta.mean()) < 0.0001
            print("VERIFIED", path.name, path.stat().st_size,
                  hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
            archive.write(path, path.name)


if __name__ == "__main__":
    main()
