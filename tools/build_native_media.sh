#!/usr/bin/env bash
# Build local-file FFmpeg and FFprobe with libx264 and no external codec libraries at runtime.
set -euo pipefail
prefix="$PWD/build/native-media"
mkdir -p "$prefix"
sources="$PWD/build"
jobs=$(getconf _NPROCESSORS_ONLN)
(cd "$sources/x264" && ./configure --prefix="$prefix" --enable-static --enable-pic --disable-opencl --disable-cli && make -j"$jobs" && make install)
(cd "$sources/ffmpeg" && PKG_CONFIG_PATH="$prefix/lib/pkgconfig" ./configure --prefix="$prefix" --enable-gpl --enable-libx264 --enable-static --disable-shared --disable-doc --disable-debug --disable-ffplay --disable-network --disable-autodetect --enable-zlib --pkg-config-flags=--static --extra-cflags="-I$prefix/include" --extra-ldflags="-L$prefix/lib" && make -j"$jobs" ffmpeg ffprobe && make install-progs)
"$prefix/bin/ffmpeg" -version
"$prefix/bin/ffprobe" -version
git -C "$sources/x264" archive --prefix=x264/ HEAD > "$sources/x264-source.tar"
git -C "$sources/ffmpeg" archive --prefix=ffmpeg/ HEAD > "$sources/ffmpeg-source.tar"
tar -czf "$prefix/sources.tar.gz" -C "$sources" x264-source.tar ffmpeg-source.tar
