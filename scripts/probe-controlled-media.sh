#!/bin/bash
# Isolated multimedia proof only; never builds or publishes NixScribe.
set -euo pipefail
if [[ $# != 2 || "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "Usage on Apple silicon: bash scripts/probe-controlled-media.sh SOURCE_DIR WHEELHOUSE" >&2
    exit 2
fi
sources="$(cd "$1" && pwd -P)"
wheels="$(cd "$2" && pwd -P)"
python="$(command -v python3.13)"
pkg="$(command -v pkg-config)"
[[ "$python" = /* && "$pkg" = /* ]]
work="$(mktemp -d /tmp/nixscribe-media.XXXXXX)"
work="$(cd "$work" && pwd -P)"
prefix="$work/prefix"
mkdir -p "$prefix" "$work/tmp"
echo "Private evidence and build files: $work"
exec > >(tee "$work/build.log") 2>&1

# No network retrieval, package manager changes or inherited compiler flags.
clean() {
    env -i HOME="$HOME" PATH="/usr/bin:/bin:/usr/sbin:/sbin" TMPDIR="$work/tmp" \
        LC_ALL=C PKG_CONFIG="$pkg" PKG_CONFIG_LIBDIR="$prefix/lib/pkgconfig" \
        PIP_CONFIG_FILE=/dev/null PIP_NO_INDEX=1 \
        DEVELOPER_DIR="$DEVELOPER_DIR" MACOSX_DEPLOYMENT_TARGET=15.0 "$@"
}
verify() {
    local file="$1" digest="$2"
    printf '%s  %s\n' "$digest" "$sources/$file" | shasum -a 256 -c -
}
verify ffmpeg-9.0.2.tar.xz 8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e
verify lame-4.0.tar.gz 3df5124d5ad3a98312ffd7ba6a9b36230e4f8a3e66d3ce0f425e336c32d216eb
verify av-19.0.2.tar.gz bebbc52598886480f4d861c575dc2b020785d6c04e1308680ddcc545e1b94c66
jobs="$(sysctl -n hw.ncpu)"
cd "$work"
tar -xf "$sources/lame-4.0.tar.gz"
tar -xf "$sources/ffmpeg-9.0.2.tar.xz"
(
    cd lame-4.0
    clean ./configure --prefix="$prefix" --enable-shared --disable-static --disable-decoder --disable-frontend
    clean make -j"$jobs"
    clean make install
)
(
    cd ffmpeg-9.0.2
    clean ./configure --prefix="$prefix" --enable-shared --disable-static \
        --disable-autodetect --disable-gpl --disable-nonfree --disable-version3 \
        --disable-ffplay --disable-doc --enable-libmp3lame --pkg-config="$pkg" \
        --extra-cflags="-I$prefix/include" --extra-ldflags="-L$prefix/lib"
    clean make -j"$jobs"
    clean make install
)
for lib in avformat avcodec avdevice avutil avfilter swscale swresample; do
    test "$(clean "$pkg" --variable=prefix "lib$lib")" = "$prefix"
done
clean "$prefix/bin/ffmpeg" -buildconf
clean "$prefix/bin/ffprobe" -version
clean "$python" -m venv "$work/venv"
py="$work/venv/bin/python"
# A reviewed local wheelhouse is required; retain exact input hashes and installed versions.
find "$wheels" -maxdepth 1 -type f -name '*.whl' -exec shasum -a 256 {} + > "$work/wheelhouse.sha256"
clean "$py" -m pip install --no-index --only-binary=:all: --find-links "$wheels" \
    'setuptools>=78' 'cython>=3.3,<4' wheel numpy
mkdir -p "$work/built-wheels"
clean "$py" -m pip wheel --no-index --no-deps --no-build-isolation --no-cache-dir \
    --wheel-dir "$work/built-wheels" "$sources/av-19.0.2.tar.gz"
clean "$py" -m pip install --no-index --no-deps "$work/built-wheels"/av-*.whl
clean "$py" -m pip freeze --all > "$work/python-packages.txt"
# Check the actual loaded libraries, not only the CLI's build flags.
clean "$py" - "$prefix" "$work" <<'PY'
import ctypes
import pathlib
import re
import shlex
import subprocess
import sys
import wave

import av

prefix, work = map(pathlib.Path, sys.argv[1:])
assert av.__version__ == "19.0.2"
expected = {"avformat", "avcodec", "avdevice", "avutil", "avfilter", "swscale", "swresample"}
forbidden = {"--enable-gpl", "--enable-nonfree", "--enable-libx264", "--enable-libx265"}
dyld = ctypes.CDLL(None)
dyld._dyld_image_count.restype = ctypes.c_uint32
dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
dyld._dyld_get_image_name.restype = ctypes.c_char_p
def images():
    return [pathlib.Path(dyld._dyld_get_image_name(i).decode()).resolve()
            for i in range(dyld._dyld_image_count())]
wav = work / "synthetic.wav"
mp3 = work / "synthetic.mp3"
with wave.open(str(wav), "wb") as f:
    f.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
    f.writeframes(bytes(48000 * 2))
subprocess.run([str(prefix / "bin/ffmpeg"), "-nostdin", "-v", "error",
                "-i", str(wav), "-map", "0:a:0", "-vn", "-map_metadata", "-1",
                "-map_chapters", "-1", "-c:a", "libmp3lame", "-b:a", "128k",
                str(mp3)], check=True)
duration = subprocess.check_output([str(prefix / "bin/ffprobe"), "-v", "error",
    "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(mp3)], text=True)
assert 0.9 < float(duration) < 1.2
with av.open(str(mp3)) as container:
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    frames = [out for frame in container.decode(audio=0) for out in resampler.resample(frame)]
    frames += resampler.resample(None)
    assert 15000 <= sum(frame.samples for frame in frames) <= 17000
loaded = images()
found = set()
for path in loaded:
    match = re.match(r"lib(avformat|avcodec|avdevice|avutil|avfilter|swscale|swresample)(?:\.|$)", path.name)
    assert not re.match(r"libx26[45](?:\.|$)", path.name), path
    if match:
        assert path.is_relative_to(prefix), path
        name = match.group(1)
        found.add(name)
        lib = ctypes.CDLL(str(path))
        config = getattr(lib, name + "_configuration")
        config.restype = ctypes.c_char_p
        flags = set(shlex.split(config().decode()))
        assert not flags & forbidden, (path, flags & forbidden)
        licence = getattr(lib, name + "_license")
        licence.restype = ctypes.c_char_p
        assert licence().decode().startswith("LGPL"), path
assert found == expected, (found, expected)
lame = [p for p in loaded if p.name.startswith("libmp3lame.")]
assert lame and all(p.is_relative_to(prefix) for p in lame), lame
(work / "loaded-images.txt").write_text("\n".join(map(str, loaded)) + "\n")
print("Controlled multimedia probe passed: shared-library origins, LGPL labels, MP3 and PyAV resampling.")
PY
echo "Development probe only. No NixScribe app or release archive created."

if [[ -n "${NIXSCRIBE_PROBE_RESULT:-}" ]]; then
    printf '%s\n' "$work" > "$NIXSCRIBE_PROBE_RESULT"
fi
