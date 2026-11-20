"""Convert the official RealBasicVSR inference weights to spatially dynamic ONNX stages.

Network operations adapted from OpenMMLab's BasicVSRNet / RealBasicVSRNet
(Apache-2.0). Only the build machine needs PyTorch.
"""
import hashlib
from pathlib import Path
import sys
from urllib.request import urlretrieve

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS = ("https://download.openmmlab.com/mmediting/restorers/real_basicvsr/"
           "realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth")


def conv(in_channels, out_channels, size=3):
    return nn.Conv2d(in_channels, out_channels, size, padding=size // 2)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = conv(64, 64)
        self.conv2 = conv(64, 64)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x)))


class Blocks(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.main = nn.Sequential(conv(channels, 64), nn.LeakyReLU(0.1),
                                  nn.Sequential(*(Residual() for _ in range(20))))

    def forward(self, x):
        return self.main(x)


def warp(image, flow, padding):
    height, width = image.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    x = (x.to(flow) + flow[:, 0]) * 2 / (torch._shape_as_tensor(image)[3] - 1).clamp(min=1) - 1
    y = (y.to(flow) + flow[:, 1]) * 2 / (torch._shape_as_tensor(image)[2] - 1).clamp(min=1) - 1
    return F.grid_sample(image, torch.stack((x, y), dim=-1), padding_mode=padding,
                         mode="bilinear", align_corners=True)


class SpyLevel(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in ((8, 32), (32, 64), (64, 32), (32, 16), (16, 2)):
            block = nn.Sequential()
            block.add_module("conv", conv(a, b, 7))
            if b != 2:
                block.add_module("relu", nn.ReLU())
            layers.append(block)
        self.basic_module = nn.Sequential(*layers)

    def forward(self, x):
        return self.basic_module(x)


class Align(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.ModuleList(SpyLevel() for _ in range(6))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def pyramid(self, image, size):
        image = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
        levels = [(image - self.mean) / self.std]
        for _ in range(5):
            levels.append(F.avg_pool2d(levels[-1], 2))
        return levels[::-1]

    def forward(self, frame, neighbor, state):
        h, w = frame.shape[-2:]
        size = ((h + 31) // 32 * 32, (w + 31) // 32 * 32)
        refs = self.pyramid(frame, size)
        supps = self.pyramid(neighbor, size)
        flow = torch.zeros_like(refs[0][:, :2])
        for i, level in enumerate(self.basic_module):
            if i:
                flow = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2
            shifted = warp(supps[i], flow, "border")
            flow = flow + level(torch.cat([refs[i], shifted, flow], dim=1))
        flow = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
        flow = torch.cat((flow[:, :1] * (w / size[1]), flow[:, 1:] * (h / size[0])), 1)
        return warp(state, flow, "zeros")


class Propagate(Blocks):
    def __init__(self):
        super().__init__(67)

    def forward(self, frame, state):
        return self.main(torch.cat((frame, state), dim=1))


class Shuffle(nn.Module):
    def __init__(self):
        super().__init__()
        self.upsample_conv = conv(64, 256)

    def forward(self, x):
        return F.pixel_shuffle(self.upsample_conv(x), 2)


class Reconstruct(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = conv(128, 64, 1)
        self.upsample1 = Shuffle()
        self.upsample2 = Shuffle()
        self.conv_hr = conv(64, 64)
        self.conv_last = conv(64, 3)

    def forward(self, frame, backward, forward):
        x = torch.cat((backward, forward), 1)
        for layer in (self.fusion, self.upsample1, self.upsample2, self.conv_hr):
            x = F.leaky_relu(layer(x), 0.1)
        return self.conv_last(x) + F.interpolate(frame, scale_factor=4, mode="bilinear",
                                                  align_corners=False)


def convert(folder):
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder.parent / WEIGHTS.rsplit("/", 1)[1]
    if not weights.exists():
        urlretrieve(WEIGHTS, weights)
    with weights.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    if checksum != "52f77c2c835aaa3fe675b3959b2f85010a6c6f63f77f7e279394646e55a4e376":
        raise ValueError(f"Wrong RealBasicVSR checkpoint: {checksum}")
    print(f"Official RealBasicVSR checkpoint SHA-256: {checksum}", flush=True)
    tensors = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
    prefix = next(p for p in ("generator_ema.", "generator.", "")
                  if p + "basicvsr.fusion.weight" in tensors)
    state = {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}
    stages = (
        ("clean", nn.Sequential(Blocks(3), conv(64, 3)), "image_cleaning.", ["frame"]),
        ("align", Align(), "basicvsr.spynet.", ["frame", "neighbor", "state"]),
        ("backward", Propagate(), "basicvsr.backward_resblocks.", ["frame", "state"]),
        ("forward", Propagate(), "basicvsr.forward_resblocks.", ["frame", "state"]),
        ("reconstruct", Reconstruct(), "basicvsr.", ["frame", "backward", "forward"]),
    )
    torch.set_num_threads(1)
    torch.manual_seed(1811)
    for name, model, base, inputs in stages:
        model.load_state_dict({k: state.pop(base + k) for k in model.state_dict()}, strict=True)
        model.eval()
        def sample(h, w):
            return tuple(torch.rand(1, 3 if k in ("frame", "neighbor") else 64, h, w) for k in inputs)
        axes = {k: {2: "height", 3: "width"} for k in inputs}
        axes["result"] = {2: "out_height", 3: "out_width"}
        path = folder / (name + ".onnx")
        torch.onnx.export(model, sample(64, 96), str(path), opset_version=17, input_names=inputs,
                          output_names=["result"], dynamic_axes=axes, do_constant_folding=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for h, w in ((37, 51), (64, 96)):
            tensors_in = sample(h, w)
            expected = model(*tensors_in).detach().numpy()
            actual, = session.run(None, dict(zip(inputs, [t.numpy() for t in tensors_in])))
            np.testing.assert_allclose(actual, expected, rtol=0.002, atol=0.0004)
        print(f"Verified {name} at two different resolutions", flush=True)
    if state:
        raise ValueError(f"Unused inference weights: {list(state)[:10]}")


if __name__ == "__main__":
    with torch.inference_mode():
        convert(Path(sys.argv[1]))
