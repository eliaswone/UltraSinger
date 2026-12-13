# Studio: live conversion report and song export
Branch: codex/ultrasinger-studio from eda916b plus verified in-progress activity UI. Delivery: ask-on-risk, one integrated local job report (~610 authored lines).
Checks: pytest (Studio and lyrics), node --test and isolated Chromium. Risk: item 2 (export destination), item 3 (shared automatic lyrics resolution).

## Specs
- S1 “Añade también el tiempo que lleva cada fase” Show advancing and final phase durations from the actual job. Check live, terminal, repeated stages and history.
- S2 “si es posible, el tiempo estimado que queda para terminar la conversión” Show an approximate remaining duration only with relevant history; check missing data and overrun.
- S3 “además añade para configurar la carpeta de salida” Allow a local output folder in settings. Check the exported song, no overwrites and the existing download on copy failure.
- S4 “Añade más lugares para encontrar letras” Extend the automatic lookup beyond LRCLIB; test fallback offline.
- S5 “debe mencionar si la letra ha sido por wisper o cogida del proveedor” Show the actual origin rather than the selected option or first lookup. Test aligned, corrected and transcribed text.
- S6 “Debe hacer ambas cosas para sincronizar, pero priorizaar para la letra del karaoke la letra descargada” In automatic mode use both the transcription and the lyrics. Prefer downloaded text on confirmed sung lines, including a failed forced alignment; preserve explicit Whisper mode and reject unrelated lines.

## Tasks
- [x] T1 S1,S2,S4,S5,S6 inline checked: engine evidence to job report, stage history and view. Shared runner, persistence, Studio UI, fixtures and docs. Commit: `feat(studio): time conversion phases and export karaoke with matched lyrics` (first unit after eda916b).
- [x] T2 S3 inline checked: extend the same report and terminal update with local export, settings and outcome. Depends on T1. Commit: `feat(studio): time conversion phases and export karaoke with matched lyrics` (first unit after eda916b).

## Log
- L1 Añade también el tiempo que lleva cada fase y, si es posible, el tiempo estimado que queda para terminar la conversión. además añade para configurar la carpeta de salida
- L2 2026-12-13 Añade más lugares para encontrar letras y debe mencionar si la letra ha sido por wisper o cogida del proveedor
- L3 Read-only handoff reused the existing Studio agent (named explorer unavailable). One integrated delivery: shared per-job evidence and terminal reporting. No disjoint writer surfaces. Preserve the previous local animation work. Assumptions: estimate from matching past runs, copy finished song without moving private data, automatic fallback to embedded lyrics and Lyrics.ovh. No live calls to providers in tests.
- L4 T1 RED: missing timer module, report and source (7 Python failures). GREEN: 50 Studio + lyrics tests, 6 Node tests. Store phase starts and outcome in a separate table joined at read time. No rewrites of existing jobs. ETA uses matching phase samples; no synthetic percentages. T2 starting with this same terminal snapshot.
- L5 T2 RED: two failing export tests (missing root). GREEN: 52 Studio + lyrics tests, 6 Node tests, clean diff. FFprobe read a real embedded sample from a synthetic MP3. CLI -h changed only its source list; invalid source stdout/stderr/status match eda916b. Isolated Chromium on 320/390/810/1290 px passed settings validation and persistence, advancing clocks, estimate, refresh, result path, attribution and frozen history with a fixture CLI. No external provider calls. Both tasks ready for independent checks.
- L6 2026-12-13 Debe hacer ambas cosas para sincronizar, pero priorizaar para la letra del karaoke la letra descargada
- L7 Independent checks S1–S5: 9 Python and 3 Node probes passed. S6 reopens only T1: avoid substituting ASR wording on a matching line when the aligner misses words. T2 is checked.
- L8 S6 RED: the fallback kept “que bonita tarde de verano” instead of “Qué bonita noche de verano” and the aligner lost “a” in “Hoy voy a cantar”. GREEN: matched lyrics on Whisper timestamps, preserving anchors and line IDs; reject unrelated lyrics; invalidate stale repaired alignments. 59 Python checks and 6 Node checks passed. Included independent repeat/freeze probe.
- L9 Independent S6 check caught early words cropped from a slow line. Reuse exact matched ASR ranges instead of truncated forced-alignment windows. Adopted and passed both regression probes; independent recheck 2/2. Final: 61 Python and 6 Node passing (two deprecation warnings), four browser widths passed. Server 14876 updated while idle; all three older entries available. No live lookup, full music conversion or external publishing.
- L10 Rollback boundary: this local unit, including its activity presentation, CLI origin message, runner, report table, UI, tests and docs. These share the job snapshot; a split would separate the engine evidence from its consumer. Existing job rows are not migrated. Risk: item 2 (local folder selection), item 3 (shared automatic alignment). RDD assessment and any consent follow separately.
