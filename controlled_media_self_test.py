"""Offline acceptance check for the frozen controlled-media test bundle."""
import ctypes
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile


def check(resource_root, export_mp3):
    import av
    bundle = next(p for p in resource_root.resolve().parents if p.suffix == ".app")
    ffmpeg = resource_root / "bin" / "ffmpeg"
    ffprobe = resource_root / "bin" / "ffprobe"
    assert ffmpeg.resolve().is_relative_to(bundle)
    assert ffprobe.resolve().is_relative_to(bundle)
    assert Path(shutil.which("ffmpeg") or "/").resolve() == ffmpeg.resolve()
    assert av.__version__ == "19.0.2"
    forbidden = {"--enable-gpl", "--enable-nonfree", "--enable-version3",
                 "--enable-libx264", "--enable-libx265"}
    for exe in (ffmpeg, ffprobe):
        flags = subprocess.check_output([exe, "-buildconf"], text=True, stderr=subprocess.STDOUT)
        assert not forbidden.intersection(flags.split()), flags
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for kind, extra in (("wav", []), ("mp4", ["-f", "lavfi", "-i",
                              "color=size=96x96:rate=24", "-c:v", "mpeg4", "-c:a", "aac"])):
            media = root / f"input.{kind}"
            subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi",
                            "-i", "sine=frequency=440:sample_rate=48000", *extra,
                            "-t", "1", media], check=True)
            with av.open(str(media)) as container:
                assert bool(container.streams.video) == (kind == "mp4")
                resample = av.AudioResampler(format="s16", layout="mono", rate=16000)
                samples = sum(o.samples for frame in container.decode(audio=0)
                              for o in resample.resample(frame))
                samples += sum(o.samples for o in resample.resample(None))
                assert 15000 <= samples <= 17000, (kind, samples)
            output = export_mp3(media, root / f"export-{kind}.mp3")
            data = json.loads(subprocess.check_output([ffprobe, "-v", "error",
                              "-show_streams", "-of", "json", output], text=True))
            audio, = data["streams"]
            assert audio["codec_name"] == "mp3" and int(audio["bit_rate"]) == 128000
    dyld = ctypes.CDLL(None)
    dyld._dyld_image_count.restype = ctypes.c_uint32
    dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
    dyld._dyld_get_image_name.restype = ctypes.c_char_p
    groups = {}
    for i in range(dyld._dyld_image_count()):
        path = Path(dyld._dyld_get_image_name(i).decode()).resolve()
        assert not re.match(r"libx26[45](?:\.|$)", path.name), path
        match = re.match(r"lib(avformat|avcodec|avdevice|avutil|avfilter|swscale|swresample|mp3lame)(?:\.|$)", path.name)
        if not match:
            continue
        assert path.is_relative_to(bundle), path
        name = match.group(1)
        groups.setdefault(name, set()).add(path)
        if name != "mp3lame":
            lib = ctypes.CDLL(str(path))
            config = getattr(lib, name + "_configuration")
            config.restype = ctypes.c_char_p
            assert not forbidden.intersection(shlex.split(config().decode())), path
    assert set(groups) == {"avformat", "avcodec", "avdevice", "avutil", "avfilter",
                           "swscale", "swresample", "mp3lame"}, groups
    assert all(len(paths) == 1 for paths in groups.values()), groups
    print("Frozen multimedia PASS: WAV/MP4 import and resampling, 128 kbps MP3 exports, bundle-local libraries.")
