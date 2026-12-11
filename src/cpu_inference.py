"""Run a bundled single-frame ONNX model between two FFmpeg processes."""
import json
import os
import sys
import time


def load_model(model_path, device="CPU"):
    from pathlib import Path
    from onnx_backends import PROVIDERS, WHEELS, runtime_path
    if device in WHEELS:
        sys.path.insert(0, str(runtime_path(Path(__file__).resolve().parent, device)))
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Die mitgelieferte CPU-Laufzeit konnte nicht geladen werden.") from exc

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    provider = PROVIDERS[device]
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{device}: {provider} is unavailable.")
    if device == "DirectML":
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if device != "CPU":
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    providers = [(provider, {"ModelFormat": "MLProgram"})] if device == "CoreML" else [provider]
    try:
        session = ort.InferenceSession(model_path, sess_options=options, providers=providers)
    except Exception as exc:
        # ORT can wrap the original adapter error with a CPU-fallback conflict.
        raise RuntimeError(f"{device}: {exc.__cause__ or exc}") from exc
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"{device}: ONNX Runtime could not activate {provider}.")
    model_input, = session.get_inputs()
    model_output, = session.get_outputs()
    if model_input.type != "tensor(float)" or model_output.type != "tensor(float)":
        raise RuntimeError("Das Modell muss RGB-Daten als FP32 verarbeiten.")
    print("model_ready=1", file=sys.stderr, flush=True)
    return session, model_input.name, model_output.name


def load_openvino(model_path, width, height):
    import openvino as ov

    core = ov.Core()
    graph = core.read_model(model_path)
    graph.reshape([1, 3, height, width])
    compiled = core.compile_model(graph, "CPU", {
        "INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY",
    })
    request = compiled.create_infer_request()

    class OpenVINOModel:
        def run(self, _outputs, inputs):
            request.infer(next(iter(inputs.values())), share_inputs=True, share_outputs=True)
            return (request.get_output_tensor().data,)

    print("model_ready=1", file=sys.stderr, flush=True)
    return OpenVINOModel(), "rgb", "upscaled"


def process_frames(model, width, height, output_width, output_height, source, dest, times):
    import numpy as np
    session, input_name, output_name = model
    frame = bytearray(width * height * 6)
    rgb = np.frombuffer(frame, dtype="<u2").reshape(height, width, 3)
    tensor = np.empty((1, 3, height, width), dtype=np.float32)
    output_shape = (1, 3, output_height, output_width)
    from worker_session import save_requested
    count = 0
    last_report = 0.0
    while True:
        t = time.perf_counter()
        size = source.readinto(frame)
        t1 = time.perf_counter()
        times["input_pipe"] += t1 - t
        if not size:
            break
        if size != len(frame):
            raise RuntimeError("FFmpeg hat ein unvollständiges Bild geliefert.")
        np.multiply(rgb.transpose(2, 0, 1), np.float32(1 / 65535), out=tensor[0], dtype=np.float32)
        t2 = time.perf_counter()
        times["normalize"] += t2 - t1
        result, = session.run([output_name], {input_name: tensor})
        t3 = time.perf_counter()
        times["inference"] += t3 - t2
        if not count:
            times["first_inference"] = t3 - t2
        if result.shape != output_shape or not np.isfinite(result).all():
            raise RuntimeError("Das CPU-Modell hat ein ungültiges Ausgabebild geliefert.")
        np.clip(result, 0, 1, out=result)
        result *= 65535
        np.rint(result, out=result)
        packed = np.ascontiguousarray(result[0].transpose(1, 2, 0), dtype="<u2")
        t4 = time.perf_counter()
        times["pack"] += t4 - t3
        dest.write(memoryview(packed).cast("B"))
        times["output_pipe"] += time.perf_counter() - t4
        count += 1
        if save_requested():
            break
        now = time.monotonic()
        if now - last_report >= 0.25:
            print(f"frame={count}", file=sys.stderr, flush=True)
            last_report = now
    t = time.perf_counter()
    dest.flush()
    times["output_pipe"] += time.perf_counter() - t
    print(f"frame={count}", file=sys.stderr, flush=True)
    return count



def serve(model_path, device, width, height, output_width, output_height):
    import subprocess
    import re
    import tempfile
    from contextlib import ExitStack
    from worker_session import save_requested, serve_requests

    start = time.perf_counter()
    if os.environ["SCALERINA_BENCH_BACKEND"] == "openvino":
        model = load_openvino(model_path, width, height)
    else:
        model = load_model(model_path, device)
    setup = time.perf_counter() - start
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def stop(process):
        if process.poll() is None:
            process.kill()
        process.wait()

    def handle(payload):
        with ExitStack() as stack:
            decode_log = stack.enter_context(tempfile.TemporaryFile())
            encode_log = stack.enter_context(tempfile.TemporaryFile())
            decoder = stack.enter_context(subprocess.Popen(payload["decode"], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=decode_log, creationflags=flags))
            stack.callback(stop, decoder)
            encoder = stack.enter_context(subprocess.Popen(payload["encode"], stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=encode_log, creationflags=flags))
            stack.callback(stop, encoder)
            print("scalerina_stage=processing", flush=True)
            times = dict.fromkeys(("input_pipe", "normalize", "inference", "pack", "output_pipe"), 0.0)
            count = process_frames(model, width, height, output_width, output_height, decoder.stdout, encoder.stdin, times)
            drain = time.perf_counter()
            encoder.stdin.close()
            print("scalerina_stage=encoding", flush=True)
            saving = save_requested()
            if saving:
                stop(decoder)
            decode_code = decoder.wait()
            encode_code = encoder.wait()
            times["drain"] = time.perf_counter() - drain
            times["setup"] = setup
            times["frames"] = count
            with open(os.environ["SCALERINA_BENCH_TIMES"], "a", encoding="utf-8") as log:
                print(json.dumps(times), file=log)
            decode_log.seek(0)
            encode_log.seek(0)
            decoded = decode_log.read()
            encoded = encode_log.read()
            frames = re.findall(rb"^frame=\s*(\d+)\r?$", decoded, re.MULTILINE)
            complete_input = not decode_code and frames and int(frames[-1]) == count
            if (not saving and not complete_input) or encode_code or not count:
                raise RuntimeError("CPU section failed: " + (decoded + b"\n" + encoded).decode("utf-8", "replace")[-2000:])
            return count

    serve_requests(handle)


if __name__ == "__main__":
    try:
        serve(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
    except BrokenPipeError:
        # The parent surfaces the downstream FFmpeg error.
        os._exit(2)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
