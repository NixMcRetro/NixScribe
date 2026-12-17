# Licensing and redistribution

NixScribe's original project code is licensed under the [MIT License](LICENSE).
This does not relicense third-party code, libraries, executable tools, models
or other material. Their own copyright notices and licence terms still apply.

## Third-party components

The packaged macOS application includes Python dependencies and a native
FluidAudio helper. The build also includes FFmpeg and, when available, FFprobe.
NixScribe invokes FFmpeg as a separate executable. Some Python dependencies may
also contain or link to their own multimedia libraries.

- [FluidAudio](https://github.com/FluidInference/FluidAudio) v0.18.5:
  Apache-2.0; the build includes its licence. This is the current source pin, not a revision to older release records. Verify its transitive dependencies
  against the actual resolved Swift package graph.
- [FFmpeg and FFprobe](https://ffmpeg.org/legal.html): LGPL or GPL depending on
  build options and linked components. The current Homebrew
  [ffmpeg formula](https://formulae.brew.sh/formula/ffmpeg) declares GPL-3.0-or-later.
  Verify the exact shipped version, configuration, linked libraries, notices and
  complete corresponding source; the current formula is not evidence of the
  contents of an older release.
- [PyInstaller](https://pyinstaller.org/en/stable/license.html): its distribution
  exception allows applications under other licences; that exception does not
  alter the licences of bundled dependencies.
- Python and Swift packages and their native libraries retain their own terms.
  The dependency manifest and build logs are starting evidence, not an exhaustive
  list of the contents of a frozen application.
- Downloaded speech and diarization model weights retain their respective
  publishers' licences and access terms. They are not covered by NixScribe's
  MIT licence. See the model repository links in the
  [technical guide](docs/technical-guide.md).

## Release Review

Before distributing a new binary package (including public development
artifacts), review the actual archive and:

1. Record the exact source commit, package versions, Swift resolution, native
   binaries and libraries, including FFmpeg build flags and linked libraries.
2. Include applicable full licence texts, copyright and NOTICE files.
3. For GPL/LGPL components, provide the exact corresponding source, build
   information and any other required materials and permissions under the
   applicable terms. Verify any required relinking/replacement provisions.
4. Review separately downloaded models and any assets for their specific terms.
5. Record the review with the version and SHA-256 of the actual release archive.

**Outstanding release gate:** the v0.4.0 candidate builds have passed automated packaging checks, but those checks only verify selected bundled licence files and record build provenance. They do not establish complete third-party redistribution compliance. Do not publish a new release or promote a development archive for public distribution until the actual binary review above is complete, including FFmpeg and its linked libraries.

The existing v0.3.0 and v0.3.1 binary releases have not been fully audited against
these requirements. This document is an inventory and review checklist, not a
claim that those archives or a future binary are already compliant. Do not
treat the addition of the MIT licence as completing binary redistribution
compliance. Preserve existing release history; review and remedy any missing
materials before further public binary distribution.
