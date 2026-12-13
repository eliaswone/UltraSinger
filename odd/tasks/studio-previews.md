# UltraSinger Studio: follow a conversion and preview the result
Branch: codex/ultrasinger-studio from 6f7411a. Delivery: ask-on-risk, one integrated local feature (~1000 authored lines plus existing Studio sources).
Checks: isolated Python tests, Node tests and local browser. Risk: item 4 (queue events and media lifecycle), item 5 (reuse Studio runtime dependencies).

## Specs
- S1 “crear un programa que nos permita utilziar esta herramienta y las modificaciones que hemos hecho” Use the existing local Studio and improved engine; check the engine arguments and real job lifecycle.
- S2 “que tenga una interfaz moderna estilo openui y que nos permita ver de forma fluida ordenada y visual las diferentes fases de transformacion y creacion” Check the existing Spanish Studio workflow at wide and narrow widths, including live stages and failures.
- S3 “pudiento incluso mostrar vistas previas si es factible” Check playback and lyric timing against actual files when available.

## Tasks
- [x] T1 S1-S3 inline, checked. One interdependent workflow: progress and previews depend on the imported local application, its job contract and its engine output. No independent writers. Commit: `feat(studio): follow live conversions and preview synchronized karaoke` (first unit after 6f7411a).

## Log
- L1 Quiero crear un programa que nos permita utilziar esta herramienta y las modificaciones que hemos hecho, que tenga una interfaz moderna estilo openui y que nos permita ver de forma fluida ordenada y visual las diferentes fases de transformacion y creacion pudiento incluso mostrar vistas previas si es factible
- L2 2026-12-13: “1” (apply antislop during development).
- L3 Prior work is split between a local branch and untracked Studio source in the medaka worktree. Bring over the real app only, never its job data, mock server or library. Leave that worktree untouched. Preserve the existing dark, blue-accented Studio and Spanish UI. Energy 2 / rhythm 2 / motion 1: the source and current stage lead; audio and timed lyrics serve review.
- L4 RED: unsupported lyrics flags, missing chart parser, timed LRC saved as TXT, same media URL across the WAV to final encode boundary (HTTP 416 on seek). GREEN: keep the extension and switch sources on finalization, preserving playback time. Four Studio Python tests and two Node tests passed.
- L5 Chromium: real offline CPU conversions with synthetic speech, TXT and LRC. Observed all six stages, stem playback, timed lines, ZIP integrity, cancellation and retry. Checked 320 to 1360 px. No console errors on final run. Remote providers, GPU and musical quality not evaluated.
- L6 Independent verifier met S1-S3, including isolated same-name uploads. Adopted its regression probe. Offline suite before adding that probe: 82 passed, 16 skipped, one existing failure in test_hypenation requiring a dictionary download. Engine unchanged. No differential CLI check applies.
- L7 One unit over the guideline: the Studio server was not tracked at the baseline and its client needs the corresponding routes. Rollback boundary: ultrasinger_webapp/, this record and the Studio link in README.md. No push or PR.
