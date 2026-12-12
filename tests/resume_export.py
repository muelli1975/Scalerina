"""Compare a PULSE export across process restarts with an uninterrupted export."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

sys.path.insert(0, sys.argv[1])
import engine
from export_control import ExportControl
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


def early_close(root, phase):
    source = root / "source.mp4"
    parts = root / "early-checkpoint"
    output = root / "early-output"
    manifest = parts / "parts.json"
    assert engine.PART_FRAMES == 240
    events = []
    def notify(name):
        events.append(name)
        if name == "paused":
            token.save_and_close()

    token = ExportControl(notify)
    def progress(done, *_args):
        if phase == "early-save" and done == 3 and not token.saving.is_set():
            token.pause()

    # Synchronize at a known frame inside the real inference loop. Both the
    # encoder and PULSE run normally; only their speed relative to the UI varies.
    original_start = engine.WorkerSession.start
    def synchronized_start(session, command, options):
        wrapper = """import sys, time, runpy
sys.path.insert(0, sys.argv[1])
del sys.argv[:2]
import worker_session
check = worker_session.save_requested
calls = 0
def synchronize():
    global calls
    calls += 1
    if calls == 3:
        print("frame=3", flush=True)
        deadline = time.monotonic() + 20
        while not check():
            if time.monotonic() > deadline:
                raise RuntimeError("Save request did not reach the model worker")
            time.sleep(.02)
    return check()
worker_session.save_requested = synchronize
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        modified = [command[0], "-u", "-c", wrapper, sys.argv[1], *command[2:]]
        original_start(session, modified, options)
        session.command = tuple(map(str, command))

    results = []
    with patch.object(engine.WorkerSession, "start", synchronized_start if phase == "early-save" else original_start):
        try:
            engine.run_job(source, output, ("pulse_fast",), "2×", 0, None, token, progress,
                           lambda _method: None, results.append, quality=20, device=CPU_DEVICE, checkpoint=parts)
        except engine.Cancelled:
            assert phase == "early-save" and events == ["paused"]
            records = json.loads(manifest.read_text())["parts"]
            assert [r["frames"] for r in records] == [3]
            assert engine.probe(parts / "part-00000000.mp4", Event(), count=True)[1] == 3
            return
    assert phase == "early-resume" and results[0].output, results
    records = json.loads(manifest.read_text())["parts"]
    assert [r["frames"] for r in records] == [3, 12]
    info, frames = engine.probe(results[0].output, Event(), count=True)
    assert frames == 15 and info.audio and info.fps_arg == "30000/1001"
    assert decoded(results[0].output, "-map", "0:a:0", "-f", "s16le") == decoded(
        next((root / "reference").glob("*.mp4")), "-map", "0:a:0", "-f", "s16le")


def decoded(path, *options):
    return engine.capture(engine.ffmpeg("-i", path, *options, "pipe:1"), Event())


def verify_phone_mux(root):
    fps = Fraction(290189, 11050)
    frames = 2655
    duration = f"{frames / fps:.9f}"
    source = root / "VFR phone.mp4"
    cancel = Event()
    engine.capture(engine.ffmpeg(
        "-f", "lavfi", "-i", f"color=size=128x72:rate={fps}",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
        "-vf", "select='not(eq(mod(n,30),12))'", "-fps_mode", "vfr", "-t", duration,
        "-c:v", "libx264", "-c:a", "aac", source), cancel)
    original = engine.probe(source, cancel, check_timing=True)
    assert original.variable_fps and original.copy_audio
    video = replace(original, fps=fps)
    parts = root / "phone-checkpoint"
    output = root / "phone-output"
    updates = []

    def encode(_source, _video, _start, _duration, _size, encoded, *_args, **_kwargs):
        engine.capture(engine.ffmpeg(
            "-f", "lavfi", "-i", f"color=size=1920x1080:rate={fps}", "-frames:v", frames,
            "-c:v", "libx264", "-preset", "ultrafast", "-bf", 3, "-g", 32,
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof+negative_cts_offsets",
            "-video_track_timescale", fps.numerator, encoded), cancel)
        return frames

    def export():
        results = []
        engine.run_job(source, output, ("nomos_strong",), 1080, 0, None, cancel,
                       lambda *event: updates.append(event), Mock(), results.append,
                       media=(video, (1920, 1080)), checkpoint=parts)
        return results[0]

    # A stalled muxer must leave the complete recording usable across retries.
    run_logged = engine.run_logged_process

    def stall(args, *other, **options):
        assert args[args.index("-c:a") + 1] == "copy"
        return run_logged([sys.executable, "-c", "import time; time.sleep(10)"], *other, **options)

    with patch.object(engine, "run_nvenc", side_effect=encode) as encoder:
        with (patch.object(engine, "run_logged_process", side_effect=stall),
              patch.object(engine, "MUX_IDLE_SECONDS", 0.3)):
            failed = export()
            assert failed.error and "keinen Fortschritt" in failed.error, failed
        assert (parts / "nvenc-00000000.mp4").is_file()
        result = export()
        encoder.assert_called_once()
    assert result.output, result.error
    info, count = engine.probe(result.output, cancel, count=True)
    assert (count, info.fps, info.audio) == (frames, fps, True)
    assert any(event[4] == "MP4-Index wird geschrieben …" for event in updates)
    audio = ("-map", "0:a", "-c:a", "copy", "-f", "hash")
    assert decoded(result.output, *audio) == decoded(source, *audio)
    print("Verified 2655-frame phone export, AAC passthrough and stalled mux recovery without re-encoding video.")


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


def verify_nvenc_layout(root, source):
    invalid = root / "legacy.mp4"
    raw = bytes.fromhex("0000000866726565000000006d646174") + b"unfinished"
    invalid.write_bytes(raw)
    try:
        engine.has_recorded_fragment(invalid, Event())
    except engine.RecordingFormatError:
        pass
    else:
        raise AssertionError("A data-first recording must be rejected during export")
    assert not engine.recover_recording(invalid, Event())
    backup, = root.glob("legacy.*.incomplete")
    assert backup.read_bytes() == raw
    # A growing MP4 with a front-loaded index can still be an ordinary MP4.
    front_index = root / "front-index.mp4"
    engine.capture(engine.ffmpeg("-i", source, "-c", "copy", "-movflags", "+faststart", front_index), Event())
    try:
        engine.has_recorded_fragment(front_index, Event())
    except engine.RecordingFormatError:
        pass
    else:
        raise AssertionError("A front-loaded index alone must not qualify as a checkpoint")
    assert engine.recover_recording(front_index, Event())

    recording = root / "fragmented.mp4"
    engine.capture(engine.ffmpeg("-i", source, "-map", "0:v:0", "-c", "copy", "-movflags",
                                 "+frag_keyframe+empty_moov+default_base_moof", recording), Event())
    contents = recording.read_bytes()
    boxes = dict(engine.mp4_boxes(recording, Event()))
    for length in (boxes[b"moov"], boxes[b"moof"], boxes[b"mdat"] - 1):
        recording.write_bytes(contents[:length])
        assert not engine.has_recorded_fragment(recording, Event())
    recording.write_bytes(contents[:boxes[b"mdat"]])
    assert engine.has_recorded_fragment(recording, Event())
    completed = root / "complete-old.mp4"
    completed.write_bytes(source.read_bytes())
    assert engine.recover_recording(completed, Event())
    assert completed.read_bytes() == source.read_bytes()


def verify_nvenc_recording_resume(root, source, *, start=0, duration=None):
    launches = []
    cancel = Event()
    output = root / "nvidia"
    video = engine.probe(source, cancel)
    total = engine.count_export_frames(source, video, start, duration, cancel)
    direct = start == 0 and duration is None

    def encode(path, video, start, duration, size, encoded, _work, token, _update, _started, native,
               *, fragmented, **_options):
        assert fragmented
        first = video.window.first if video.window else 0
        launches.append((first, encoded.name, native))
        inputs = ["-i", path] if native else engine.source_args(path, video, start)
        filters = f"trim=start_frame={first},setpts=PTS-STARTPTS" if native else engine.decode_filters(video)
        limit = ["-t", f"{duration:.9f}"] if duration is not None else []
        engine.capture(engine.ffmpeg(*inputs, *limit, "-an", "-vf", f"{filters},scale={size[0]}:{size[1]}", "-c:v", "libx264",
                                     "-r", video.fps_arg, "-fps_mode", "cfr", "-g", "7", "-sc_threshold", "0",
                                     "-movflags", "+frag_keyframe+empty_moov+default_base_moof+negative_cts_offsets",
                                     "-video_track_timescale", video.fps.numerator, encoded), token)
        if interrupt:
            content = encoded.read_bytes()
            first_fragment = content.index(b"moof")
            last_fragment = content.index(b"moof", first_fragment + 4)
            incomplete_data = content.index(b"mdat", last_fragment)
            encoded.write_bytes(content[:incomplete_data + 32])
            token.pause()
            engine.check_cancel(token)
            raise AssertionError("Saving must stop NVEncC before it produces another fragment")
        return total - first

    def export(name):
        results = []
        engine.run_job(source, output / name, ("liveaction",), "2×", start, duration, cancel,
                       Mock(), Mock(), results.append, checkpoint=root / (name + "-checkpoint"))
        result, = results
        assert result.output, result.error
        return result.output

    with patch.object(engine, "run_nvenc", side_effect=encode):
        interrupt = False
        reference = export("continuous")
        assert launches == [(0, "nvenc-00000000.mp4", direct)], launches
        assert len(list((root / "continuous-checkpoint").glob("*.mp4"))) == 1
        interrupt = True
        cancel = ExportControl(lambda state: cancel.save_and_close() if state == "paused" else None)
        try:
            export("resumed")
        except engine.Cancelled:
            pass
        else:
            raise AssertionError("The simulated encoder was expected to stop")
        interrupt = False
        cancel = Event()
        resumed = export("resumed")
        assert launches == [(0, "nvenc-00000000.mp4", direct), (0, "nvenc-00000000.mp4", direct),
                            (7, "nvenc-00000001.mp4", direct)], launches

    for path in (reference, resumed):
        video, frames = engine.probe(path, Event(), count=True)
        assert frames == total and video.audio and video.fps_arg == "30000/1001"
        timing = json.loads(engine.capture([engine.tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
                                           "-show_frames", "-show_entries", "frame=best_effort_timestamp",
                                           "-of", "json", str(path)], Event()))
        assert [frame["best_effort_timestamp"] for frame in timing["frames"]] == [1001 * i for i in range(total)]
    assert decoded(reference, "-map", "0:a:0", "-f", "s16le") == decoded(resumed, "-map", "0:a:0", "-f", "s16le")
    print("Verified one NVEncC launch per session and recovery of complete frames from an interrupted MP4.")


def main():
    with TemporaryDirectory(prefix="scalerina restart ") as directory:
        root = Path(directory)
        verify_export_edges(root)
        verify_phone_mux(root)
        source = root / "source.mp4"
        engine.capture(engine.ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x40:r=30000/1001",
                                     "-f", "lavfi", "-i", "sine=frequency=660:duration=1",
                                     "-frames:v", "15", "-c:v", "libx264", "-c:a", "aac", "-shortest", source), Event())
        verify_nvenc_layout(root, source)
        verify_nvenc_recording_resume(root / "native", source)
        verify_nvenc_recording_resume(root / "clip", source, start=0.05, duration=0.37)
        for phase in ("pause", "resume", "reference", "early-save", "early-resume"):
            subprocess.run([sys.executable, __file__, sys.argv[1], str(root), phase], check=True)
        actual, = (root / "resumed").glob("*.mp4")
        reference, = (root / "reference").glob("*.mp4")
        for options in (("-map", "0:v:0", "-f", "framemd5"), ("-map", "0:a:0", "-f", "s16le")):
            assert decoded(actual, *options) == decoded(reference, *options)
        video, frames = engine.probe(actual, Event(), count=True)
        assert frames == 15 and video.audio and video.fps_arg == "30000/1001"
        print("Verified PULSE checkpoint across independent processes, matching pictures, timing and audio.")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[3].startswith("early-"):
        early_close(Path(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) > 2:
        run_phase(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
