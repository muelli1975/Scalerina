"""Streaming RealBasicVSR 4x inference using the packaged ONNX stages."""
from itertools import islice
from pathlib import Path
import os
import sys
import time

import numpy as np


def nvidia_adapter():
    """Return NVIDIA's DXGI adapter index, including on hybrid-GPU systems."""
    import ctypes as ct
    from uuid import UUID

    class AdapterDesc(ct.Structure):
        _fields_ = [("description", ct.c_wchar * 128), ("vendor", ct.c_uint32),
                    ("device", ct.c_uint32), ("subsystem", ct.c_uint32), ("revision", ct.c_uint32),
                    ("dedicated", ct.c_size_t), ("system", ct.c_size_t), ("shared", ct.c_size_t),
                    ("luid", ct.c_ubyte * 8)]

    def call(obj, slot, result, *args):
        vtable = ct.cast(obj, ct.POINTER(ct.POINTER(ct.c_void_p)))[0]
        fn = ct.WINFUNCTYPE(result, ct.c_void_p, *(t for t, _ in args))(vtable[slot])
        return fn(obj, *(v for _, v in args))

    pointer = ct.c_void_p
    factory = pointer()
    iid = (ct.c_ubyte * 16).from_buffer_copy(UUID("7b7166ec-21c7-44ae-b21a-c9ae321ae369").bytes_le)
    create = ct.WinDLL("dxgi").CreateDXGIFactory
    create.argtypes = [pointer, ct.POINTER(pointer)]
    create.restype = ct.c_long
    if create(ct.byref(iid), ct.byref(factory)) < 0:
        raise RuntimeError("DirectX konnte die Grafikkarten nicht ermitteln.")
    try:
        index = 0
        while True:
            adapter = pointer()
            hr = call(factory, 7, ct.c_long, (ct.c_uint, index), (ct.POINTER(pointer), ct.byref(adapter)))
            if hr < 0:
                break
            try:
                desc = AdapterDesc()
                if call(adapter, 8, ct.c_long, (ct.POINTER(AdapterDesc), ct.byref(desc))) == 0 and desc.vendor == 0x10DE:
                    print(f"DirectML: {desc.description}", file=sys.stderr, flush=True)
                    return index
            finally:
                call(adapter, 2, ct.c_ulong)
            index += 1
    finally:
        call(factory, 2, ct.c_ulong)
    raise RuntimeError("RealBasicVSR hat keine NVIDIA-Grafikkarte für DirectML gefunden.")


class Network:
    def __init__(self, folder, device):
        if device == "NVIDIA":
            sys.path.insert(0, str(Path(__file__).resolve().parent / "realbasic_dml"))
        import onnxruntime as ort
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        if device == "NVIDIA":
            if "DmlExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("Die mitgelieferte DirectML-Laufzeit konnte nicht geladen werden.")
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = [("DmlExecutionProvider", {"device_id": nvidia_adapter()})]
        self.stages = {}
        for name in ("clean", "align", "backward", "forward", "reconstruct"):
            session = ort.InferenceSession(str(folder / (name + ".onnx")), options, providers=providers)
            if device == "NVIDIA" and session.get_providers()[0] != "DmlExecutionProvider":
                raise RuntimeError(f"DirectML konnte die Modellstufe {name} nicht laden.")
            session.disable_fallback()
            self.stages[name] = session

    def run(self, stage, **inputs):
        return self.stages[stage].run(None, inputs)[0]


def restore_window(network, frames, first, stop):
    # The reference test setting stops cleaning below 5/255 average residual.
    for _ in range(3):
        cleaned = []
        residual_mean = 0.0
        for frame in frames:
            residue = network.run("clean", frame=frame)
            residual_mean += float(np.abs(residue).mean())
            cleaned.append(frame + residue)
        frames = cleaned
        if residual_mean < len(frames) * 5 / 255:
            break

    h, w = frames[0].shape[-2:]
    zero = np.zeros((1, 64, h, w), dtype=np.float32)
    state = zero
    backward = {}
    for i in range(len(frames) - 1, first - 1, -1):
        frame = frames[i]
        if i + 1 < len(frames):
            state = network.run("align", frame=frame, neighbor=frames[i + 1], state=state)
        state = network.run("backward", frame=frame, state=state)
        if i < stop:
            backward[i] = state
    state = zero
    for i in range(stop):
        frame = frames[i]
        if i:
            state = network.run("align", frame=frame, neighbor=frames[i - 1], state=state)
        state = network.run("forward", frame=frame, state=state)
        if i >= first:
            image = network.run("reconstruct", frame=frame, backward=backward.pop(i), forward=state)
            if not np.isfinite(image).all():
                raise RuntimeError("RealBasicVSR hat ungültige Bildwerte ausgegeben.")
            yield np.clip(image, 0, 1, out=image)


def upscale(network, source, width, height):
    # Bound the stored 64-channel features; overlap preserves context at joins.
    window = min(30, max(3, (384 << 20) // (width * height * 64 * 4)))
    overlap = min(4, (window - 1) // 2)
    frames = []
    first = 0
    while True:
        frames.extend(islice(source, window - len(frames)))
        if len(frames) <= first:
            return
        last_window = len(frames) < window
        stop = len(frames) if last_window else len(frames) - overlap
        yield from restore_window(network, frames, first, stop)
        if last_window:
            return
        frames = frames[stop - overlap:]
        first = overlap


def read_frames(width, height):
    size = width * height * 6
    while data := sys.stdin.buffer.read(size):
        if len(data) != size:
            raise RuntimeError("FFmpeg hat ein unvollständiges Bild geliefert.")
        rgb = np.frombuffer(data, dtype="<u2").reshape(height, width, 3)
        yield np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(65535)


def main(folder, device, width, height, passes):
    network = Network(folder, device)
    frames = read_frames(width, height)
    for _ in range(passes):
        frames = upscale(network, frames, width, height)
        width, height = width * 4, height * 4
    print("model_ready=1", file=sys.stderr, flush=True)
    count = 0
    last_report = 0
    for count, frame in enumerate(frames, 1):
        if frame.shape != (1, 3, height, width):
            raise RuntimeError("Unerwartete RealBasicVSR-Ausgabegröße.")
        packed = np.ascontiguousarray(np.rint(frame[0].transpose(1, 2, 0) * 65535), dtype="<u2")
        sys.stdout.buffer.write(memoryview(packed).cast("B"))
        now = time.monotonic()
        if now - last_report >= 0.25:
            print(f"frame={count}", file=sys.stderr, flush=True)
            last_report = now
    sys.stdout.buffer.flush()
    print(f"frame={count}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]), sys.argv[2], *map(int, sys.argv[3:]))
    except BrokenPipeError:
        os._exit(2)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
