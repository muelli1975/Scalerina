"""Compile the Windows GUI starter and embed the application icon."""
import os
from pathlib import Path
import subprocess
import sys


def build_launcher(output):
    src = Path(__file__).resolve().parents[1] / "src"
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
    subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                    "/codepage:65001", "/reference:System.Windows.Forms.dll",
                    f"/win32icon:{src / 'assets' / 'scalerina.ico'}", f"/out:{output.resolve()}",
                    str(src / "ScalerinaLauncher.cs")], check=True)


if __name__ == "__main__":
    build_launcher(Path(sys.argv[1]))
