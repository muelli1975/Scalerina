"""One-off end-to-end Windows CPU benchmark using Scalerina's normal export and worker."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
from build_portable_preview import bundle_archive_model, bundle_ffmpeg, bundle_upstream_model
from workflows import CPU_DEVICE
from engine import ffmpeg, probe, run_job, tool
from setup_backend import provision

method = sys.argv[1]
frames = 50
target_height = 1080
bundle_ffmpeg(ROOT / "src")
models = ROOT / "src/models/onnx"
if method == "pulse_fast":
    bundle_upstream_model(method, models, None)
else:
    with ZipFile(ROOT / "build/model-assets/scalerina-models.zip") as archive:
        bundle_archive_model(method, archive, models)
cancel = Event()


def export(source, folder, backend, index):
    work = folder / f"{index}-{backend}"
    work.mkdir()
    stats = work / "times.jsonl"
    os.environ.update(SCALERINA_BENCH_BACKEND=backend, SCALERINA_BENCH_TIMES=str(stats))
    results = []
    start = perf_counter()
    provision((method,), cancel, lambda *_: None, approve_downloads=lambda *_: False, device=CPU_DEVICE)
    run_job(source, work, (method,), target_height, 0, None, cancel, lambda *_: None,
            lambda *_: None, results.append, device=CPU_DEVICE, quality=18, checkpoint=work / "checkpoint")
    elapsed = perf_counter() - start
    result, = results
    if not result.output:
        raise RuntimeError(result.error)
    info, count = probe(result.output, cancel, count=True)
    assert (info.width, info.height, count, info.fps, info.audio) == (1350, 1080, frames, 25, True)
    row, = [json.loads(line) for line in stats.read_text().splitlines()]
    assert row.pop("frames") == frames
    row["other"] = elapsed - sum(t for k, t in row.items() if k != "first_inference")
    row["total"] = elapsed
    row["fps"] = frames / elapsed
    print("RUN", method, backend, index, json.dumps(row), flush=True)
    return row, result.output


def check_outputs(first, second):
    def audio(path):
        return sha256(subprocess.check_output(ffmpeg("-i", path, "-map", "0:a", "-f", "s16le", "-"))).hexdigest()
    assert audio(first) == audio(second)
    for metric in ("psnr", "ssim"):
        cmd = [tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(first), "-i", str(second),
               "-lavfi", f"[0:v][1:v]{metric}", "-an", "-f", "null", "-"]
        logs = subprocess.run(cmd, capture_output=True, check=True).stderr.decode("utf-8", "replace")
        line, = [line for line in logs.splitlines() if re.search(r" (PSNR y:|SSIM Y:)", line)]
        print("QUALITY", method, line, flush=True)


with TemporaryDirectory() as tmp:
    folder = Path(tmp)
    source = folder / "source.mp4"
    subprocess.run(ffmpeg("-f", "lavfi", "-i", "testsrc2=s=600x480:r=25:d=2",
                          "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=2",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac", source), check=True)
    samples = {"ort": [], "openvino": []}
    outputs = {}
    for index, backend in enumerate(("ort", "openvino", "openvino", "ort", "ort", "openvino"), start=1):
        times, outputs[backend] = export(source, folder, backend, index)
        samples[backend].append(times)
    check_outputs(outputs["ort"], outputs["openvino"])
    for backend, rows in samples.items():
        print("MEDIAN", method, backend, json.dumps({k: median(r[k] for r in rows) for k in rows[0]}), flush=True)
