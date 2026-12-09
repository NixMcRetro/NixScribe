# v0.3.1 diarization validation

Frozen independent VoxConverse test cohort: 30 recordings, 10 each with two,
three and four reference speakers, 90.84 minutes, 13,432 evaluated aligned
recognised words (1,327 excluded). Speaker attribution is not transcription
word accuracy. Annotation commit: `24bf60be297701cd7e4ef18550c6d390c1b87365`.

| Method | Development accuracy (15 clips) | Held-out accuracy (30 clips) | Held-out raw DER | Count correct |
| --- | ---: | ---: | ---: | ---: |
| Pyannote automatic | 98.198% | 96.091% | 13.979% | 23/30 |
| Intelligent Auto v4 | 98.812% | 96.158% | 13.969% | 22/30 |
| Intelligent Auto v5 | 98.915% | 96.166% | 13.969% | 22/30 |

v5 gained ten net correct words, but lost one correct speaker count.
The paired recording-level 95% bootstrap interval for improvement was
-0.015 to +0.183 percentage points. This does not establish a reliable
improvement; keep original Pyannote as default. Both methods scored 99.717%
on the two-speaker subset. The existing Combined experimental mode is a
different algorithm, not v5.

The private research archive preserves frozen source, manifests and numerical
reports. No audio, transcripts, embeddings or personal paths are committed.
Do not tune on this now-unblinded cohort and describe it as independent.

## Experimental v5 integration gate

The released v0.3.1 app integrates the frozen reference-free selector and acoustic-short
adjustment as **Intelligent Auto v5 (Experimental)**. It is available only
with automatic speaker count on Apple silicon. Its isolated worker captures
Pyannote segmentation and embeddings once, then moves to CPU for five cached
candidate reconstructions. The separately computed FluidAudio intervals are
used only for acoustic-short refinement. If the experimental replay fails,
the captured standard Pyannote intervals are returned and the normal word
assignment path is used; if the worker fails outright, CPU Pyannote is the
fallback. A missing Core ML result uses original Pyannote.

The worker checks the exact research dependency versions and Community-1
snapshot/configuration before enabling the experimental path. Different
versions safely fall back; the original v0.3.1 research dependency set is unchanged. The existing
Combined mode remains distinct and experimental. No private inference cache
is persisted by the production worker. The source algorithm functions were
extracted from the verified archive (SHA-256
`b7ab64c45ed4c0e26344490bec190ea9c2ea656b3b073df5051425202a5bb029`).

For the v0.4.0 modernised candidate, the Pyannote Audio 4.2.0 and WhisperX 3.8.7rc1 pins differ from the frozen research guard (4.0.7 and 3.8.6 respectively). Standard Pyannote fallback is therefore expected; the stable candidate must still pass every version, model, and configuration check. Do not change the frozen guard or attribute the historical validation results to the modernised stack without independent revalidation.

**Validation status (26th November 2026):** the production cache-only algorithm
matched all 15 development clips and 30 frozen independent predictions exactly,
including candidate labels, intervals, selection and final word labels. The
macOS automated release build passed. The owner approved direct publication;
physical Apple silicon checks of the packaged worker, fallback, cancellation,
single/manual speaker count and exports remain outstanding. Cache parity is
not end-to-end native inference validation. Do not claim a generalised accuracy
improvement.
