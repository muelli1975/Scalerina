"""Compare a PULSE export across process restarts with an uninterrupted export."""
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

sys.path.insert(0, sys.argv[1])
import engine
from export_job import ExportJob, load_paused_job, save_paused_job
from framing import Framing
from workflows import CPU_DEVICE


def run_phase(root, phase):
    source = root / "source.mp4"
    saved = root / "paused-export.json"
    cancel = Event()
    if phase == "resume":
        job, _ = load_paused_job(saved)
    else:
        output = root / ("reference" if phase == "reference" else "resumed")
        job = ExportJob(source, (source,), False, output, "2×", 0, None, "pulse_fast",
                        CPU_DEVICE, 20, False, Framing(), str(output))
    checkpoint = job.checkpoint_dir / "1"
    engine.PART_FRAMES = 7
    first_frames = []
    render = engine.render_video

    def render_part(source, video, start, duration, size, target, work, cancel, update, *options):
        first_frames.append(video.window.first)
        if phase == "pause" and video.window.first == 7:
            save_paused_job(saved, job, {})
            cancel.set()
            raise engine.Cancelled()
        update(0, video.window.stop - video.window.first, "", 1234, "CPU-Modell wird geladen …")
        return render(source, video, start, duration, size, target, work, cancel, update, *options)

    results = []
    updates = []
    with patch.object(engine, "render_video", side_effect=render_part):
        try:
            engine.run_job(source, job.output, (job.method,), job.height, job.start, job.duration,
                           cancel, lambda *args: updates.append(args), lambda method: None, results.append,
                           quality=job.quality, device=job.device, checkpoint=checkpoint)
        except engine.Cancelled:
            assert phase == "pause" and saved.exists()
            assert len(json.loads((checkpoint / "parts.json").read_text())["parts"]) == 1
            return
    assert results and results[0].output, results
    assert results[0].fps > 0
    progress = [(done, label) for done, total, label, *_ in updates if total == 15]
    assert all("Abschnitt" not in label for _, label in progress)
    assert [done for done, _ in progress] == sorted(done for done, _ in progress)
    assert any(done == 7 and "/ 15 Frames" in label and "FPS" in label for done, label in progress)
    assert any(done == 15 and "/ 15 Frames" in label and "FPS" in label for done, label in progress)
    estimates = {done: remaining for done, _, _, remaining, stage in updates if stage == "Wird verarbeitet …"}
    assert estimates[7] > 0 and estimates[14] > 0 and estimates[15] is None
    for done, _, _, remaining, stage in updates:
        if stage == "CPU-Modell wird geladen …":
            assert remaining == estimates.get(done), (done, remaining, estimates)
    assert all(remaining is None for done, _, _, remaining, _ in updates if done == 15)
    assert first_frames == ([7, 14] if phase == "resume" else [0, 7, 14]), first_frames


def decoded(path, *options):
    return engine.capture(engine.ffmpeg("-i", path, *options, "pipe:1"), Event())


def verify_export_edges(root):
    cancel = Event()
    source = root / "partial-audio.mp4"
    engine.capture(engine.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x48:r=10:d=4",
                                 "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "libx264",
                                 "-c:a", "aac", source), cancel)
    results = []
    engine.run_job(source, root / "silent", ("lanczos",), "2×", 2, 1, cancel, Mock(), Mock(),
                   results.append, device=CPU_DEVICE, checkpoint=root / "silent-parts")
    assert results[0].output, results[0].error
    info, count = engine.probe(results[0].output, cancel, count=True)
    assert count == 10 and not info.audio

    video = engine.probe(source, cancel)
    assert video.native_frames
    with (patch.object(engine, "run_nvenc", return_value=video.native_frames) as nvenc,
          patch.object(engine, "finish_export", side_effect=engine.JobError("mux failed"))):
        try:
            engine.export_nvenc(source, video, 0, None, (128, 96), root / "target.mp4", root,
                                cancel, Mock(), method="liveaction")
        except engine.JobError as exc:
            assert str(exc) == "mux failed"
        else:
            raise AssertionError("Muxing failure must reach the caller")
        nvenc.assert_called_once()

    source = root / "late-vfr.mp4"
    engine.capture(engine.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x48:r=30:d=12",
                                 "-vf", "select='lt(n,240)+gte(n,240)*not(mod(n,2))'",
                                 "-fps_mode", "vfr", "-c:v", "libx264", source), cancel)
    assert engine.probe(source, cancel, check_timing=True).variable_fps


def main():
    with TemporaryDirectory(prefix="scalerina restart ") as directory:
        root = Path(directory)
        verify_export_edges(root)
        source = root / "source.mp4"
        engine.capture(engine.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x40:r=30000/1001",
                                     "-f", "lavfi", "-i", "sine=frequency=660:duration=1",
                                     "-frames:v", "15", "-c:v", "libx264", "-c:a", "aac", "-shortest", source), Event())
        for phase in ("pause", "resume", "reference"):
            subprocess.run([sys.executable, __file__, sys.argv[1], str(root), phase], check=True)
        actual, = (root / "resumed").glob("*.mp4")
        reference, = (root / "reference").glob("*.mp4")
        for options in (("-map", "0:v:0", "-f", "framemd5"), ("-map", "0:a:0", "-f", "s16le")):
            assert decoded(actual, *options) == decoded(reference, *options)
        video, frames = engine.probe(actual, Event(), count=True)
        assert frames == 15 and video.audio and video.fps_arg == "30000/1001"
        print("Verified PULSE checkpoint across independent processes, matching pictures, timing and audio.")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        run_phase(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
