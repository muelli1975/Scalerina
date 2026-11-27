"""Apply NanoVSR to consecutive 15-frame windows between Scalerina's FFmpeg processes."""

import os
from pathlib import Path
import sys


WINDOW = 15
SCALE = 4
EP_PACKAGE = "onnxruntime_ep_nv_tensorrt_rtx"


def upscale_frames(session, source, destination, width, height, report):
    import numpy as np

    rgb_bytes = bytearray(width * height * 6)
    rgb = np.frombuffer(rgb_bytes, dtype="<u2").reshape(height, width, 3)
    window = np.empty((1, WINDOW, 3, height, width), dtype=np.float16)
    output_shape = (1, WINDOW, 3, height * SCALE, width * SCALE)
    count = 0
    valid = 0
    while True:
        read = source.readinto(rgb_bytes)
        if read:
            if read != len(rgb_bytes):
                raise RuntimeError("FFmpeg hat ein unvollständiges Bild geliefert.")
            np.multiply(rgb.transpose(2, 0, 1), np.float32(1 / 65535), out=window[0, valid], dtype=np.float32)
            valid += 1
        if valid and (valid == WINDOW or not read):
            if valid < WINDOW:
                window[0, valid:] = window[0, valid - 1]
            output, = session.run(["sr"], {"lr": window})
            if output.shape != output_shape or not np.isfinite(output[0, :valid]).all():
                raise RuntimeError("NanoVSR hat ungültige Ausgabebilder geliefert.")
            for frame in output[0, :valid]:
                rgb32 = frame.transpose(1, 2, 0).astype(np.float32)
                np.clip(rgb32, 0, 1, out=rgb32)
                rgb32 *= 65535
                np.rint(rgb32, out=rgb32)
                packed = np.ascontiguousarray(rgb32, dtype="<u2")
                destination.write(memoryview(packed).cast("B"))
            count += valid
            report(count)
            valid = 0
        if not read:
            break
    destination.flush()
    return count


def session_options(ort, width, height):
    options = ort.SessionOptions()
    options.add_free_dimension_override_by_name("height", height)
    options.add_free_dimension_override_by_name("width", width)
    return options


def main(model, runtime, width, height):
    runtime = Path(runtime)
    sys.path.insert(0, str(runtime))
    with os.add_dll_directory(str(runtime / EP_PACKAGE)):
        import onnxruntime as ort
        import onnxruntime_ep_nv_tensorrt_rtx as ep

        ort.disable_telemetry_events()
        name = ep.get_ep_name()
        ort.register_execution_provider_library(name, ep.get_library_path())
        devices = [device for device in ort.get_ep_devices() if device.ep_name == name]
        if not devices:
            raise RuntimeError("NanoVSR benötigt eine RTX-GPU ab der 30-Serie und einen aktuellen NVIDIA-Treiber.")
        cache = runtime / "cache" / f"{width}x{height}"
        cache.mkdir(parents=True, exist_ok=True)
        options = session_options(ort, width, height)
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.add_provider_for_devices(devices[:1], {"nv_runtime_cache_path": str(cache)})
        session = ort.InferenceSession(model, sess_options=options)
        session.disable_fallback()
        print("model_ready=1", file=sys.stderr, flush=True)
        upscale_frames(session, sys.stdin.buffer, sys.stdout.buffer, width, height,
                       lambda count: print(f"frame={count}", file=sys.stderr, flush=True))


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
    except BrokenPipeError:
        os._exit(2)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
