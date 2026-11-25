"""Run the SparkVSR export from an extracted Scalerina Windows installation."""
import argparse
from datetime import datetime
import logging
from pathlib import Path
import sys
from threading import Event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0, metavar="SECONDS")
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--height", choices=("1x", "2x", "4x", "720", "1080", "1440", "2160"), default="2x")
    args = parser.parse_args()
    source = args.video.resolve()
    folder = Path(__file__).resolve().parent
    app_dir = folder.parent
    if not (app_dir / "Scalerina.exe").is_file() or not source.is_file():
        parser.error("Extract SparkVSR_Test next to Scalerina.exe and specify an existing video.")

    sys.path.insert(0, str(folder / "src"))
    import engine
    import setup_backend
    from video_diffusion_config import SPARKVSR
    from workflows import GPU_DEVICE

    engine.APP_DIR = setup_backend.APP_DIR = app_dir
    engine.MODELS = setup_backend.MODELS = folder / "models"
    log_dir = app_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    log = log_dir / datetime.now().strftime("SparkVSR-%Y%m%d-%H%M%S.log")
    logging.basicConfig(filename=log, level=logging.DEBUG, encoding="utf-8")
    print(f"Log: {log}", flush=True)
    cancel = Event()
    height = args.height.replace("x", "×") if args.height.endswith("x") else int(args.height)

    def confirm(downloads):
        for name, size in downloads:
            amount = f" ({size / 1e9:.2f} GB)" if size else ""
            print(f"{name}{amount}", flush=True)
        return input("Download now / Jetzt laden? [y/N] ").strip().lower() in {"y", "j", "yes", "ja"}

    try:
        media = engine.inspect_export(source, height, args.start, args.seconds, cancel)
        setup_backend.provision((SPARKVSR,), cancel, lambda _, __, message: print(message, flush=True),
                                device=GPU_DEVICE, approve_downloads=confirm)
        results = []
        engine.run_job(source, folder / "output", (SPARKVSR,), height, args.start, args.seconds, cancel,
                       lambda _, __, message, *rest: print(message, flush=True), lambda _: None,
                       results.append, device=GPU_DEVICE, media=media)
        result, = results
        if not result.output:
            raise engine.JobError(result.error)
        print(result.output, flush=True)
    except (engine.Cancelled, KeyboardInterrupt):
        cancel.set()
        print("Test stopped / Test beendet.", flush=True)
    except (engine.JobError, OSError, ValueError) as error:
        logging.exception("SparkVSR test")
        parser.exit(1, f"{error}\nLog: {log}\n")


if __name__ == "__main__":
    main()
