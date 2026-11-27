"""Export NanoVSR v1.0 (revision 6b9ec0159f533eb07d03bddaf3130136b932aae1).

Pass the author's source directory, nanovsr_644k.pth, and output path.
The bundled model was generated with PyTorch 2.10.0 and ONNX 1.19.1.
"""

from hashlib import sha256
from pathlib import Path
import sys

import onnx
import torch


def main(source, checkpoint, output):
    if sha256(Path(checkpoint).read_bytes()).hexdigest() != (
        "515eec20ff589986fc0e0da18b363962b931008ebd848d0c8fb7e256ce200cf7"
    ):
        raise ValueError("Unexpected NanoVSR-644k checkpoint")
    sys.path.insert(0, str(Path(source).resolve()))
    from models.nanovsr import NanoVSR

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key in ("params_ema", "params", "model_state_dict"):
        if key in state:
            state = state[key]
            break
    model = NanoVSR(num_feat=48, num_blocks=12).eval()
    model.load_state_dict(state, strict=True)
    model.switch_to_deploy()
    torch.manual_seed(0)
    video = torch.rand(1, 15, 3, 12, 16)
    torch.onnx.export(
        model.half(), video.half(), output, dynamo=False, opset_version=17,
        input_names=["lr"], output_names=["sr"],
        dynamic_axes={"lr": {3: "height", 4: "width"}, "sr": {3: "height_x4", 4: "width_x4"}},
    )
    onnx.checker.check_model(output)


if __name__ == "__main__":
    main(*sys.argv[1:])
