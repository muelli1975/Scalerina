"""Compare FP32 CPU inference on the same ONNX graph and normalized RGB frames."""
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import onnxruntime as ort
import openvino as ov

model = Path(sys.argv[1])
frames = np.random.default_rng(42).random((8, 1, 3, 96, 128), dtype=np.float32)
options = ort.SessionOptions()
options.intra_op_num_threads = 2
session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
name = session.get_inputs()[0].name
compiled = ov.Core().compile_model(str(model), "CPU", {"INFERENCE_NUM_THREADS": 2,
                                  "INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY"})


def measure(infer):
    infer(frames[0])
    timings = []
    for _ in range(3):
        start = perf_counter()
        outputs = [infer(frame).copy() for frame in frames]
        timings.append(perf_counter() - start)
    return outputs, len(frames) / median(timings)


reference, ort_fps = measure(lambda frame: session.run(None, {name: frame})[0])
candidate, ov_fps = measure(lambda frame: compiled(frame)[0])
for expected, actual in zip(reference, candidate):
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
print(f"{model.name} 128x96, FP32, 2 threads: ORT {ort_fps:.2f} FPS, OpenVINO {ov_fps:.2f} FPS, "
      f"ratio {ov_fps / ort_fps:.2f}x; max absolute error "
      f"{max(np.abs(a-b).max() for a, b in zip(reference, candidate)):.6f}")
