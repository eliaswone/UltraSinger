import json
import time
from zipfile import ZipFile

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
pytest.importorskip("feedparser")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app import config
from app.main import app


@pytest.fixture
def studio(tmp_path, monkeypatch):
    for name, value in {
        "DATA_DIR": tmp_path,
        "DB_PATH": tmp_path / "test.db",
        "JOBS_DIR": tmp_path / "jobs",
        "MIN_FREE_GB": 0,
        "ENGINE_PATH": tmp_path / "engine.py",
        "ENGINE_DIR": tmp_path,
        "WORKERS": 1,
    }.items():
        monkeypatch.setattr(config, name, value)
    with TestClient(app) as client:
        yield client


def submit(client, **options):
    files = {"files": ("Track #1.wav", b"original")}
    if options.get("lyrics_source") == "file":
        files["lyrics"] = ("words.lrc", b"[00:01.00]Test")
    reply = client.post("/api/jobs", files=files, data={"options": json.dumps(options)})
    assert reply.status_code == 201, reply.text
    return "/api/jobs/" + reply.json()["jobs"][0]["id"]


def wait_for(client, url, key, value):
    for _ in range(150):
        job = client.get(url).json()
        if job[key] == value:
            return job
        if job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.03)
    pytest.fail(str(job))


def test_tracks_progress_and_preview(studio, tmp_path):
    config.ENGINE_PATH.write_text("""
import sys, time
from pathlib import Path
def arg(flag):
    return sys.argv[sys.argv.index(flag)+1]
assert arg('--lyrics_source') == 'file'
assert Path(arg('--lyrics_file')).suffix == '.lrc'
assert Path(arg('--lyrics_file')).read_text() == '[00:01.00]Test'
assert arg('--max_line_chars') == '42' and '--lyrics_prompt' in sys.argv
assert Path(arg('-i')).name == 'Track #1.wav'
song = Path(arg('-o')) / 'Track #1'
cache = song / 'cache' / 'separated' / 'htdemucs' / 'song'
cache.mkdir(parents=True)
print('Separating vocals from audio with demucs')
(cache / 'vocals.wav').write_bytes(b'voice')
(cache / 'no_vocals.wav').write_bytes(b'music')
print('BPM is 90')
print('Aligning original lyrics to the vocals')
print('Lyrics origin: file')
for _ in range(200):
    if Path('continue').exists(): break
    time.sleep(.025)
print('Creating midi file')
print('Creating UltraStar file')
(song / 'Track #1.wav').write_bytes(b'original')
(song / 'Track #1 [Vocals].wav').write_bytes(b'final')
(song / 'Track #1 [Instrumental].wav').write_bytes(b'base')
(song / 'Track #1.txt').write_text('#BPM:120\\n#GAP:0\\n: 0 1 4 Test\\nE')
""")
    url = submit(studio, lyrics_source="file", max_line_chars=42, lyrics_prompt=True)
    job = wait_for(studio, url, "stage", "transcribing")
    assert job["status"] == "processing"
    first = job["report"]["starts"]
    assert list(first) == ["preparing", "separating", "analyzing", "transcribing"]
    clips = studio.get(url + "/preview").json()
    assert set(clips) == {"original", "vocals", "instrumental"}
    for kind, body in [("original", b"original"), ("vocals", b"voice"), ("instrumental", b"music")]:
        assert studio.get(clips[kind]).content == body
    (tmp_path / "continue").touch()
    job = wait_for(studio, url, "status", "completed")
    assert job["progress"] == 100
    report = job["report"]
    assert report["lyrics_origin"] == "file"
    assert report["starts"] == {**first, "writing": report["starts"]["writing"]}
    assert report["ended"] >= report["starts"]["writing"]
    assert studio.get("/api/jobs").json()[0]["report"] == report
    with ZipFile(job["result_path"]) as zipped:
        assert len(zipped.namelist()) == 4
    temporary = clips
    clips = studio.get(url + "/preview").json()
    assert clips["vocals"] != temporary["vocals"]
    assert clips["instrumental"] != temporary["instrumental"]
    assert studio.get(clips["chart"]).text.endswith("Test\nE")
    assert studio.get(clips["vocals"]).content == b"final"
    audio = studio.get(clips["instrumental"], headers={"Range": "bytes=1-2"})
    assert audio.status_code == 206 and audio.content == b"as"
    assert studio.get(url + "/preview/other").status_code == 404
    for item in studio.get(url + "/files").json()["files"]:
        assert studio.get(item["url"]).status_code == 200


def test_reject_invalid_lyrics_before_submission(studio):
    for options in ({"lyrics_source": "file"}, {"lyrics_source": "bad"}, {"lyrics_file": "/x"}):
        res = studio.post(
            "/api/jobs", files={"files": ("a.wav", b"a")}, data={"options": json.dumps(options)}
        )
        assert res.status_code == 422
    assert studio.get("/api/jobs").json() == []


def test_engine_failure_and_retry(studio):
    config.ENGINE_PATH.write_text("print('Separating vocals from audio')\nraise SystemExit(2)")
    url = submit(studio, lyrics_source="whisper", midi=True)
    job = wait_for(studio, url, "status", "failed")
    assert "code 2" in job["error"]
    assert job["stage"] == "separating"
    assert job["report"]["ended"] >= job["report"]["starts"]["separating"]
    assert "--lyrics_source whisper" in studio.get(url + "/log").text
    assert "--midi" in studio.get(url + "/log").text
    retry = studio.post(url + "/retry").json()
    assert retry["id"] != job["id"]
    wait_for(studio, "/api/jobs/" + retry["id"], "status", "failed")
    assert studio.get("/api/jobs/" + retry["id"] + "/preview/original").content == b"original"


def test_duplicate_names_stay_isolated_after_cancel_and_retry(studio):
    config.ENGINE_PATH.write_text("""
import sys, time
from pathlib import Path
source = Path(sys.argv[sys.argv.index('-i') + 1])
print('Separating vocals from audio', flush=True)
time.sleep(0.5)
song = Path(sys.argv[sys.argv.index('-o') + 1]) / 'Song'
song.mkdir(parents=True)
(song / 'Song.txt').write_text('#BPM:120\\n#GAP:0\\n: 0 4 0 test\\nE')
(song / 'Song.wav').write_bytes(source.read_bytes())
print('Creating UltraStar file', flush=True)
""")
    response = studio.post(
        "/api/jobs",
        files=[("files", ("same.wav", b"one")), ("files", ("same.wav", b"two"))],
        data={"options": json.dumps({"lyrics_source": "whisper"})},
    )
    assert response.status_code == 201
    first, second = ["/api/jobs/" + job["id"] for job in response.json()["jobs"]]
    wait_for(studio, first, "stage", "separating")
    assert studio.get(first + "/preview/original").content == b"one"
    assert studio.get(second + "/preview/original").content == b"two"
    assert studio.post(first + "/cancel").status_code == 200
    cancelled = wait_for(studio, first, "status", "cancelled")
    assert cancelled["report"]["ended"] >= cancelled["report"]["starts"]["separating"]
    wait_for(studio, second, "status", "completed")
    assert studio.get(second + "/preview/original").content == b"two"
    retry = studio.post(first + "/retry")
    assert retry.status_code == 201
    third = "/api/jobs/" + retry.json()["id"]
    assert third not in {first, second}
    wait_for(studio, third, "status", "completed")
    assert studio.get(third + "/preview/original").content == b"one"
    assert studio.get(first).json()["status"] == "cancelled"
    assert studio.get(second).json()["status"] == "completed"


def test_output_folder_export(studio, tmp_path, monkeypatch):
    root = tmp_path / "music"
    root.mkdir()
    monkeypatch.setattr(config, "EXPORT_ROOT", root)
    config.ENGINE_PATH.write_text("""
import sys
from pathlib import Path
assert '--output_folder' not in sys.argv
song = Path(sys.argv[sys.argv.index('-o') + 1]) / 'Artist - Track'
(song / 'cache').mkdir(parents=True)
(song / 'cache' / 'large.wav').write_bytes(b'temporary')
(song / 'Track.txt').write_text('#BPM:120')
(song / 'Track.ogg').write_bytes(b'song')
print('Creating UltraStar file')
""")
    assert studio.get("/api/system").json()["export_root"] == str(root)
    folder = root / "Karaoke"
    for idx, path in enumerate(["Karaoke", str(folder)]):
        job = wait_for(studio, submit(studio, output_folder=path), "status", "completed")
        target = folder / ("Artist - Track" if not idx else "Artist - Track (1)")
        assert job["report"]["output_path"] == str(target)
        assert sorted(p.name for p in target.iterdir()) == ["Track.ogg", "Track.txt"]
        assert (target / "Track.ogg").read_bytes() == b"song"
        if not idx:
            (target / "Track.ogg").write_bytes(b"edited")
    assert (folder / "Artist - Track" / "Track.ogg").read_bytes() == b"edited"
    (root / "occupied").write_text("unchanged")
    url = submit(studio, output_folder="occupied")
    failed = wait_for(studio, url, "status", "completed")
    assert failed["report"]["export_error"]
    assert studio.get(url + "/download").status_code == 200
    assert (root / "occupied").read_text() == "unchanged"


def test_reject_outside_export_root(studio, tmp_path, monkeypatch):
    root = tmp_path / "music"
    root.mkdir()
    monkeypatch.setattr(config, "EXPORT_ROOT", root)
    (root / "outside").symlink_to(tmp_path, target_is_directory=True)
    for folder in ("../escape", str(tmp_path / "escape"), ".hidden", "outside/escape"):
        reply = studio.post("/api/jobs", files={"files": ("song.wav", b"x")},
                            data={"options": json.dumps({"output_folder": folder})})
        assert reply.status_code == 422
    assert studio.get("/api/jobs").json() == []
    assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_phase_starts_survive_duplicate_events_and_reopen(tmp_path, monkeypatch, status):
    from app import store

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "jobs.db")
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / "songs")
    db = store.JobStore()
    job = db.create(source_type="file", source="test.wav", title="test")
    for stamp, stage in [(100, "starting"), (110, "preparing"), (120, "separating"),
                         (150, "writing"), (160, "writing")]:
        monkeypatch.setattr(store.time, "time", lambda: stamp)
        db.update(job["id"], status="processing", stage=stage)
    monkeypatch.setattr(store.time, "time", lambda: 180)
    db.update(job["id"], status=status)
    assert store.JobStore().get(job["id"])["report"] == {
        "starts": {"preparing": 100, "separating": 120, "writing": 150}, "ended": 180
    }
