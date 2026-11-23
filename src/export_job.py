"""Settings and completed files of an explicitly saved, paused export."""
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from engine import ModelResult
from framing import Framing


@dataclass(frozen=True)
class ExportJob:
    source: Path
    sources: tuple[Path, ...]
    batch: bool
    output: Path
    height: int | str
    start: float
    duration: float | None
    method: str
    device: str
    quality: int
    second_pass: bool
    framing: Framing
    output_setting: str


def save_paused_job(path, job, results):
    options = asdict(job)
    options.update(source=str(job.source), sources=[str(source) for source in job.sources],
                   output=str(job.output))
    options["framing"]["ratio"] = str(job.framing.ratio) if job.framing.ratio else None
    entries = {}
    for index, result in results.items():
        entries[index] = dict(asdict(result), output=str(result.output) if result.output else None,
                              log=str(result.log) if result.log else None)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=".paused-export-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump({"job": options, "results": entries}, file, ensure_ascii=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_paused_job(path):
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    options = data["job"]
    framing = options["framing"]
    ratio = Fraction(framing["ratio"]) if framing["ratio"] else None
    crop = tuple(framing["crop"]) if framing["crop"] is not None else None
    options.update(source=Path(options["source"]), sources=tuple(map(Path, options["sources"])),
                   output=Path(options["output"]),
                   framing=Framing(ratio, framing["mode"], tuple(framing["position"]), crop))
    job = ExportJob(**options)
    if (not job.sources or not math.isfinite(job.start) or job.start < 0
            or (job.duration is not None and (not math.isfinite(job.duration) or job.duration <= 0))):
        raise ValueError("The saved export has invalid input settings.")
    results = {}
    for index, value in data["results"].items():
        if not 1 <= int(index) <= len(job.sources) or str(int(index)) != index:
            raise ValueError("The saved export contains an invalid file index.")
        output = Path(value["output"]) if value["output"] else None
        if output is not None and not output.is_file():
            continue
        log = Path(value["log"]) if value["log"] else None
        results[index] = ModelResult(value["method"], output, value["seconds"], value["error"], log)
    return job, results
