# NixScribe v0.3.2 Third-Party Notices

The original NixScribe code is licensed under MIT. The bundled components
below retain their own licences and attribution. Their licence texts and
copyright notices are included alongside this file and in the applicable
package metadata inside the app.

## Media Tools And Libraries

- **FFmpeg and FFprobe 9.0.2** use shared FFmpeg libraries under LGPL 2.1 or
  later. The supplied build controls disable GPL and non-free components,
  version 3 components, and automatic library detection. Preserve the
  individual grants and copyright notices in the corresponding source.
- **PyAV 19.0.2** uses the same FFmpeg libraries and retains its BSD 3-Clause
  licence and upstream authorship.
- **LAME 4.0** is the shared MP3 encoder used by this FFmpeg build. It retains
  the GNU Library General Public License version 2 or later. The accompanying
  source and build controls cover LAME and the FFmpeg tools and libraries that
  use it, so recipients can rebuild them with a modified copy of LAME.

**This software is based in part on the work of the Independent JPEG Group.**
See the accompanying FFmpeg source and original Thomas G. Lane notices.

When sharing this app, provide the matching media source and build materials
with it. The applicable library terms permit modification for the recipient's
own use and reverse engineering for debugging those modifications.

## Other Included Software

- **CPython 3.13.17** carries the Python Software Foundation licence and
  the earlier Python notices preserved in the upstream distribution.
- **OpenSSL 3.5.9** carries its Apache 2.0 licence and upstream authorship.
- **ncurses 6.5** carries its upstream copyright and permission notice.
- **FluidAudio 0.18.5**, commit `84f3724aa6fd7b53cb90360270acdf0276665fb4`,
  retains its Apache 2.0 licence and separate fastcluster attribution.
- **ONNX Runtime 1.32.0** carries the exact license and third-party notices from
  its distribution wheel. The separate notices for the other packaged Python
  dependencies and PyInstaller apply to those components.
- **Certifi 2026.11.20** supplies the bundled TLS trust store and retains its
  Mozilla Public License 2.0. The matching source is in the source materials
  and remains available from the upstream release.

  https://pypi.org/project/certifi/2026.11.20/#files

## Separately Downloaded Models

The app fetches models from their publishers for local use. Publisher terms
and any access requirements apply to each model. The app ZIP excludes model
weights.
