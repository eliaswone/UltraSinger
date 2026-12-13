# UltraSinger Studio

Studio is a Spanish-language browser interface to this checkout's
`src/UltraSinger.py`. It runs locally on Linux or macOS and requires the
[engine environment](../README.md) and FFmpeg/FFprobe. There is no frontend build.

## Run

From the repository root, install the web packages once in the **same virtual
environment** as UltraSinger. For a standard checkout:

```bash
uv pip install --python .venv/bin/python -r ultrasinger_webapp/requirements.txt
./ultrasinger_webapp/run.sh
```

Open [localhost:8000](http://127.0.0.1:8000). If using another engine environment,
activate it first or set `US_PYTHON` to the absolute path of its Python executable.
Set `US_PORT` to change the port. Run a single server on loopback; there is no login
or user isolation. Stop with Ctrl+C.

## Convert a song

1. Choose **Archivos** and drop audio or video files. Check the original with
   the player. Artist and title come from file tags or the file name.
   **Enlaces y RSS** also accepts HTTPS video links or RSS/Atom audio enclosures.
   Use **Consultar RSS** or import an XML file and select the episodes.
2. Select the language and lyric source. **Automático** looks up the song on
   LRCLIB and falls back to transcription. **Transcribir con Whisper** skips
   that lookup. **Mi archivo de letra** takes one song and one UTF-8 TXT or
   timed LRC up to 1 MiB. Choose the language when known.
3. **Ajustes** controls Whisper, Demucs, CPU, metadata lookup, the lyric prompt
   and the soft line-length limit. Click **Crear karaoke**. The first run may
   download models. Links, feeds and online metadata/lyrics providers need a
   network connection. For offline use, cache the models first, use a local
   song, file tags and either Whisper or a local lyric file.
4. Choose a conversion in the list. Stages follow engine log messages, not
   elapsed time. The original upload is available immediately. After separation
   and tempo detection, select **Voz** or **Instrumental** when available.
   The cache can disappear briefly as the engine finalizes tracks.
5. On completion, click a line to seek in the generated song. Highlighting uses
   the exported BPM, GAP and syllable timings. Playback depends on browser codec
   support. Download the ZIP for UltraStar. On failure check **Registro** and
   retry; retrying creates a new job with the same input and options.

## Storage and settings

Uploads, logs, the SQLite job list and outputs stay in `ultrasinger_webapp/data/`
by default. Use a dedicated `US_DATA_DIR` per instance. Files are not automatically
deleted. Keep an eye on available disk space. Interrupted jobs become failed on
restart; queued jobs resume. The default `US_WORKERS=1` avoids overlapping model
runs. `US_MAX_UPLOAD_MB=500` limits each media upload, `US_JOB_TIMEOUT_MIN=120`
limits engine runtime and `US_MIN_FREE_GB=2` sets the disk check for uploads.

## Tests

Run from the repository root with the Studio environment activated and pytest
installed. The API tests use temporary files and a small CLI fixture; they
do not download models. The chart tests require Node 18 or newer.

```bash
python -m pytest -q ultrasinger_webapp/tests
node --test ultrasinger_webapp/tests/*.mjs
```
