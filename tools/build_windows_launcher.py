"""Build the Windows GUI launcher with the same icon used by Tk."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def build_launcher(output):
    src = Path(__file__).resolve().parents[1] / "src"
    # GitHub runners also provide MinGW in MSYS2 outside the default PATH.
    windres = shutil.which("windres") or next(
        (str(p) for p in (Path(r"C:\msys64\mingw64\bin\windres.exe"),
                          Path(r"C:\mingw64\bin\windres.exe")) if p.is_file()), None)
    if not windres:
        raise RuntimeError("Building Scalerina.exe requires MinGW windres.")
    env = dict(os.environ, GO111MODULE="off", PATH=str(Path(windres).parent) + os.pathsep + os.environ["PATH"])
    with TemporaryDirectory() as folder:
        stage = Path(folder)
        shutil.copy2(src / "launcher_windows.go", stage)
        shutil.copy2(src / "assets" / "scalerina.ico", stage)
        (stage / "icon.rc").write_text('1 ICON "scalerina.ico"\n', encoding="ascii")
        subprocess.run([windres, "-F", "pe-x86-64", "-O", "coff", "-i", "icon.rc", "-o", "icon_windows_amd64.syso"],
                       cwd=stage, env=env, check=True)
        subprocess.run(["go", "build", "-trimpath", "-ldflags", "-H=windowsgui", "-o", str(output.resolve()), "."],
                       cwd=stage, env=env, check=True)


if __name__ == "__main__":
    build_launcher(Path(sys.argv[1]))
