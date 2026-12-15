# Controlled multimedia development probe

This isolated Apple silicon proof is part of issue #27. It does not build, sign, upload or publish a NixScribe application. The existing build, source licence, releases and workflows are unchanged.

## Inputs

Use the existing verified FFmpeg source archive if available. Obtain the other two exact archives from their upstream release locations and verify the script's SHA-256 pins before extraction.

| Source | Upstream |
| --- | --- |
| FFmpeg 9.0.2 | https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz |
| LAME 4.0 | https://sourceforge.net/projects/lame/files/lame/4.0/ |
| PyAV 19.0.2 source distribution | https://pypi.org/project/av/19.0.2/ |

LAME 4.0 is a prospective source build, not recovered historical bottle evidence. PyAV is built from source without the upstream vendor patch or bundled binary wheel. The PyPI sdist digest is a registry pin, not proof of exact historical wheel provenance. Review licence texts and security status before any production use.

Requirements: Apple silicon macOS, Xcode command-line tools, Python 3.13, pkg-config and a reviewed offline wheelhouse containing compatible setuptools, Cython, wheel and NumPy wheels (and their build dependencies). Wheelhouse versions are not yet a reproducible lock; record and review hashes before a final build.

Run only in a disposable development environment:
```sh
bash scripts/probe-controlled-media.sh /path/to/source-archives /path/to/reviewed-wheelhouse
```

The script creates a fresh temporary directory, retains inputs and logs, does not modify existing venvs or builds, and uses no package downloads. It builds shared LAME and unmodified FFmpeg with GPL/nonfree and automatic external dependency detection disabled, then compiles PyAV against the isolated prefix. A synthetic WAV-to-MP3-to-PyAV test verifies decoding/resampling and the loaded FFmpeg/LAME paths, configuration and runtime licence labels. Failure stops the probe; no fallback wheel or public artifact. This is a development smoke test, not a complete licence, security, input-format or dependency audit.

## Before application integration

- Resolve actual TorchCodec, torchaudio, Pillow and other native linkage; reject uncontrolled or duplicate multimedia libraries. Retain reviewed built-in input formats and MP3 export; test the existing application's cancellation, output protection and first-stream behaviour.
- Pin the full build dependency wheelhouse and source inputs; preserve source, build/install instructions, applicable notices and practical shared-library replacement/re-signing instructions.
- Integrate explicitly selected tools and source-built PyAV in a separate packaging path, then inspect all final Mach-O images and runtime loading. Test CPU/MLX, alignment, diarisation, relocated app and input-format acceptance using existing fixtures. Do not assume the probe establishes app parity.
- No PR or workflow run for this branch yet: the existing PR workflow uploads a publicly accessible binary artifact. Do not merge, tag, upload or distribute a binary until issue #27 is addressed and owner approval obtained. Historical remediation remains separate.
