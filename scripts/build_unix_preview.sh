#!/usr/bin/env bash
set -euo pipefail
version=$(PYTHONPATH="$PWD/src/scalerina" python3 -Bc 'from version import VERSION; print(VERSION)')
root="$PWD/dist/Scalerina"
case "$(uname -s):$(uname -m)" in
    Linux:x86_64) platform=x86_64-unknown-linux-gnu; checksum=6a9e62dad033790aef722dbd370e0ce76ce17b73627ba3ae679f537049350b39 ;;
    Darwin:arm64) platform=aarch64-apple-darwin; checksum=2f11b8aa3726bdbd87dd9eb76568412faddf4f47e26913fa45d6a2e424972acd ;;
    *) exit 1 ;;
esac
internal="$root/_internal"
mkdir -p "$internal/runtime" "$root/tools" "$root/licenses"
# FlashVSR and its weight manifest are Windows-only.
cp src/scalerina/*.py "$internal/"
cp -R assets "$internal/"
cp -R licenses/. "$root/licenses/"
printf '{"version":"%s","revision":"%s","flashvsr_turbo":false}\n' "$version" "${GITHUB_SHA:-}" > "$internal/portable_preview.json"
curl --fail --location --retry 3 "https://github.com/astral-sh/python-build-standalone/releases/download/20261110/cpython-3.12.16%2B20261110-${platform}-install_only_stripped.tar.gz" -o build/python.tar.gz
printf '%s  %s\n' "$checksum" build/python.tar.gz | shasum -a 256 -c -
tar -xzf build/python.tar.gz -C "$internal/runtime"
py="$internal/runtime/python/bin/python3.12"
"$py" -I -m pip --isolated install --only-binary=:all: --no-cache-dir --no-deps -r requirements-unix.txt
"$py" -I -B -m pip --isolated check
PYTHONPATH="$PWD/src/scalerina:$PWD/scripts" "$py" -B -c 'from pathlib import Path; import sys; from build_portable_preview import bundle_models; bundle_models(Path(sys.argv[1]))' "$root"
cp build/native-media/bin/ffmpeg build/native-media/bin/ffprobe "$root/tools/"
cp build/native-media/sources.tar.gz "$root/licenses/FFmpeg-x264-sources.tar.gz"
cp scripts/build_native_media.sh "$root/licenses/"
cat > "$root/Start.sh" <<'START'
#!/bin/bash
set -e
cd -- "$(dirname -- "$0")"
exec "$PWD/_internal/runtime/python/bin/python3.12" -E -s -B "$PWD/_internal/app.py"
START
chmod +x "$root/Start.sh"

# Check the finished bundle, including the macOS entry point.
if [[ $(uname -s) == Darwin ]]; then
    bundle="$root/Scalerina.app/Contents"
    mkdir -p "$bundle/MacOS" "$bundle/Resources"
    printf '%s\n' '#!/bin/bash' 'exec "$(dirname -- "$0")/../../../Start.sh"' > "$bundle/MacOS/Scalerina"
    chmod +x "$bundle/MacOS/Scalerina"
    "$py" -I -c 'import plistlib,sys; from pathlib import Path; from PIL import Image; p=Path(sys.argv[1]); (p/"Info.plist").write_bytes(plistlib.dumps(dict(CFBundleExecutable="Scalerina",CFBundleName="Scalerina",CFBundleIdentifier="com.github.muelli1975.scalerina",CFBundlePackageType="APPL",CFBundleIconFile="Scalerina.icns",CFBundleShortVersionString=sys.argv[2],LSMinimumSystemVersion="15.0"))); Image.open("scripts/macos/scalerina.png").save(p/"Resources/Scalerina.icns")' "$bundle" "$version"
    codesign --force --sign - "$root/Scalerina.app"
    python3 scripts/portable_layout.py "$root" --install
    archive="dist/Scalerina_${version}_macOS_AppleSilicon.zip"
    ditto -c -k --keepParent "$root" "$archive"
else
    python3 scripts/portable_layout.py "$root" --install
    archive="dist/Scalerina_${version}_Linux_x64.tar.gz"
    tar -czf "$archive" -C dist Scalerina
fi
python3 scripts/package_guard.py "$archive"
