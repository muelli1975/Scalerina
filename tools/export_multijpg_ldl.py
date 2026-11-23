"""Export the pinned Helaman NomosUni SPAN MultiJPG LDL 2x checkpoint."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import onnx
import onnxruntime as ort
from spandrel import ModelLoader
import torch

from export_multijpg import TwoPass, fuse_branches


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    ort.disable_telemetry_events()
    checkpoint = Path("original.safetensors")
    digest = "a3d35e01b8b71b4b3041ad1686f8ebd7bc4e1f3a10378319c2ac61c78b67012a"
    if sha256(checkpoint.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected SHA-256 for the NomosUni MultiJPG LDL checkpoint")
    descriptor = ModelLoader().load_from_file(checkpoint)
    if descriptor.scale != 2 or descriptor.architecture.id != "SPAN":
        raise ValueError("Expected the SPAN 2x checkpoint")
    original = descriptor.model.eval()
    model = ModelLoader().load_from_file(checkpoint).model.eval()
    fuse_branches(model)
    torch.manual_seed(17)
    samples = [torch.rand(1, 3, 11, 17), torch.rand(2, 3, 9, 13)]
    refs = [original(x) for x in samples]
    with ZipFile("multijpg-ldl-models.zip", "w", ZIP_DEFLATED) as archive:
        for network, suffix in ((model, ""), (TwoPass(model).eval(), "_2pass")):
            path = Path(f"2xNomosUni_span_multijpg_ldl_fp32_opset17{suffix}.onnx")
            torch.onnx.export(network, samples[0], path, dynamo=False, opset_version=17,
                              input_names=["input"], output_names=["output"],
                              dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"},
                                            "output": {0: "batch", 2: "out_height", 3: "out_width"}})
            onnx.checker.check_model(path, full_check=True)
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            for x, reference in zip(samples, refs):
                expected = original(reference.clamp(0, 1)) if suffix else reference
                actual, = session.run(None, {"input": x.numpy()})
                assert actual.shape == tuple(expected.shape)
                delta = np.abs(actual - expected.numpy())
                assert float(delta.max()) < 0.005 and float(delta.mean()) < 0.0001
                print(path.name, tuple(x.shape), "max pixel error", delta.max())
            print("VERIFIED", path.name, path.stat().st_size, sha256(path.read_bytes()).hexdigest())
            archive.write(path, path.name)


if __name__ == "__main__":
    main()
