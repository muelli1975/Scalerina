"""Run a bundled single-frame ONNX model between two FFmpeg processes."""
import os
import sys
import time


def main(model_path, width, height, output_width, output_height):
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Die mitgelieferte CPU-Laufzeit konnte nicht geladen werden.") from exc

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(model_path, sess_options=options, providers=["CPUExecutionProvider"])
    model_input, = session.get_inputs()
    model_output, = session.get_outputs()
    if model_input.type != "tensor(float)" or model_output.type != "tensor(float)":
        raise RuntimeError("Das Modell muss RGB-Daten als FP32 verarbeiten.")
    print("model_ready=1", file=sys.stderr, flush=True)

    source = sys.stdin.buffer
    dest = sys.stdout.buffer
    frame = bytearray(width * height * 6)
    rgb = np.frombuffer(frame, dtype="<u2").reshape(height, width, 3)
    tensor = np.empty((1, 3, height, width), dtype=np.float32)
    output_shape = (1, 3, output_height, output_width)
    count = 0
    last_report = 0.0
    while (size := source.readinto(frame)):
        if size != len(frame):
            raise RuntimeError("FFmpeg hat ein unvollständiges Bild geliefert.")
        np.multiply(rgb.transpose(2, 0, 1), np.float32(1 / 65535), out=tensor[0], dtype=np.float32)
        result, = session.run([model_output.name], {model_input.name: tensor})
        if result.shape != output_shape or not np.isfinite(result).all():
            raise RuntimeError("Das CPU-Modell hat ein ungültiges Ausgabebild geliefert.")
        np.clip(result, 0, 1, out=result)
        result *= 65535
        np.rint(result, out=result)
        packed = np.ascontiguousarray(result[0].transpose(1, 2, 0), dtype="<u2")
        dest.write(memoryview(packed).cast("B"))
        count += 1
        now = time.monotonic()
        if now - last_report >= 0.25:
            print(f"frame={count}", file=sys.stderr, flush=True)
            last_report = now
    dest.flush()
    print(f"frame={count}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1], *map(int, sys.argv[2:]))
    except BrokenPipeError:
        # The parent surfaces the downstream FFmpeg error.
        os._exit(2)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
