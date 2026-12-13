"""Offline checks for automatic lookup and final lyric attribution."""

import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from modules.Lyrics import lyrics


def test_additional_sources(monkeypatch):
    tags = {"lyrics-eng": "[00:01.00]First line\n[00:03.00]Second line"}
    embedded = lyrics.lyrics_from_tags(tags)
    assert embedded.source == "embedded" and embedded.lines[0].start == 1
    assert lyrics.lyrics_from_tags({"unsyncedlyrics": "Hello"}).lines[0].text == "Hello"
    assert lyrics.lyrics_from_tags({"title": "Not lyrics"}) is None
    get = Mock(return_value=io.BytesIO(json.dumps({"lyrics": "First line\nSecond line"}).encode()))
    monkeypatch.setattr(lyrics.urllib.request, "urlopen", get)
    text = lyrics.lyrics_ovh("A/B", "A song?")
    assert get.call_args.args[0].full_url == "https://api.lyrics.ovh/v1/A%2FB/A%20song%3F"
    assert text.source == "lyrics.ovh"
    assert [line.text for line in text.lines] == ["First line", "Second line"]
    get.side_effect = TimeoutError
    assert lyrics.lyrics_ovh("A", "B") is None


@pytest.mark.parametrize("provider,aligned,corrected,origin", [
    ("lyrics.ovh", True, False, "lyrics.ovh"),
    ("file", True, False, "file"),
    ("lrclib", False, True, "whisper+lrclib"),
    ("embedded", False, False, "whisper"),
    (None, False, False, "whisper"),
])
def test_actual_origin(monkeypatch, capsys, provider, aligned, corrected, origin):
    import UltraSinger as engine

    def words(word):
        return [SimpleNamespace(word=word)]

    data = SimpleNamespace(media_info=SimpleNamespace(language="en"),
                           process_data_paths=SimpleNamespace(cache_folder_path="", processing_audio_path=""))
    song = lyrics.Lyrics([lyrics.LyricLine("Word")], source=provider)
    lookup = Mock(return_value=song)
    monkeypatch.setattr(engine.settings, "lyrics_source", "auto" if provider else "whisper")
    monkeypatch.setattr(engine, "GetLyrics", lookup)
    monkeypatch.setattr(engine, "transcribe_audio", lambda *a, **k: SimpleNamespace(transcribed_data=words("heard")))
    monkeypatch.setattr(engine, "segments_from_transcribed_data", lambda data: [])
    monkeypatch.setattr(engine, "AlignLyrics", lambda *a, **k: words("Word") if aligned else None)
    monkeypatch.setattr(engine, "correct_transcription_with_lyrics", lambda *a: words("Word" if corrected else "heard"))
    monkeypatch.setattr(engine, "PostProcessTranscription", lambda *a, **k: None)
    engine.TranscribeAudio(data)
    assert lookup.called == bool(provider)
    assert data.transcribed_data[0].word == ("Word" if corrected or aligned else "heard")
    assert f"Lyrics origin: {origin}" in capsys.readouterr().out.splitlines()


def test_auto_search_order_and_explicit_file(monkeypatch, tmp_path):
    import UltraSinger as engine

    source = tmp_path / "song.wav"
    source.touch()
    data = SimpleNamespace(media_info=SimpleNamespace(artist="A", title="B", language="en"),
                           process_data_paths=SimpleNamespace(processing_audio_path=str(source)))
    monkeypatch.setattr(engine.settings, "input_file_path", str(source))
    monkeypatch.setattr(engine.settings, "lyrics_source", "auto")
    monkeypatch.setattr(engine, "get_audio_duration", lambda _: 15)
    lrclib = Mock(side_effect=[lyrics.Lyrics([lyrics.LyricLine("LRCLIB")]), None, None])
    fallback = Mock(return_value=lyrics.Lyrics([lyrics.LyricLine("Fallback")], source="lyrics.ovh"))
    monkeypatch.setattr(engine, "fetch_lyrics", lrclib)
    monkeypatch.setattr(engine, "get_media_tags", Mock(side_effect=[{"lyrics": "Embedded"}, {}]))
    monkeypatch.setattr(engine, "lyrics_ovh", fallback)
    assert engine.GetLyrics(data).source == "lrclib"
    assert engine.GetLyrics(data).source == "embedded"
    assert engine.GetLyrics(data).source == "lyrics.ovh"
    words = tmp_path / "manual.txt"
    words.write_text("Manual lyrics")
    monkeypatch.setattr(engine.settings, "lyrics_file", str(words))
    assert engine.GetLyrics(data).source == "file"
    fallback.assert_called_once_with("A", "B")


@pytest.mark.parametrize("timed", [True, False])
@pytest.mark.parametrize("text,heard_text,language", [
    ("Qué bonita noche de verano", "que bonita tarde de verano", "es"),
    ("We will dance under the moon", "We will dance under the sun", "en"),
])
def test_downloaded_text_with_whisper_timing_when_forced_alignment_fails(
        monkeypatch, capsys, timed, text, heard_text, language):
    import UltraSinger as engine
    from modules.Speech_Recognition.TranscribedData import TranscribedData

    source = lyrics.Lyrics([lyrics.LyricLine(text, start=1 if timed else None)],
                           source="lrclib" if timed else "lyrics.ovh", language=language)
    data = SimpleNamespace(media_info=SimpleNamespace(language=language),
                           process_data_paths=SimpleNamespace(cache_folder_path="", processing_audio_path=""))
    heard = [TranscribedData(word=word + " ", start=10 + i, end=10.7 + i, confidence=.9)
             for i, word in enumerate(heard_text.split())]
    transcribe = Mock(return_value=SimpleNamespace(transcribed_data=heard))
    monkeypatch.setattr(engine.settings, "lyrics_source", "auto")
    monkeypatch.setattr(engine, "GetLyrics", lambda data: source)
    monkeypatch.setattr(engine, "transcribe_audio", transcribe)
    monkeypatch.setattr(engine, "AlignLyrics", lambda *a, **k: None)
    monkeypatch.setattr(engine, "PostProcessTranscription", lambda *a, **k: None)
    engine.TranscribeAudio(data)
    transcribe.assert_called_once()
    assert "".join(w.word for w in data.transcribed_data).strip() == text
    assert [(w.start, w.end, w.line_id) for w in data.transcribed_data] == [(w.start, w.end, 0) for w in heard]
    assert f"Lyrics origin: {source.source}" in capsys.readouterr().out.splitlines()


def test_preserve_missing_lyric_word_and_timing_anchors():
    from modules.Lyrics.lyrics_aligner import _verify_and_repair_lines
    from modules.Speech_Recognition.TranscribedData import TranscribedData

    song = lyrics.Lyrics([lyrics.LyricLine("Hoy voy a cantar")])
    aligned = [TranscribedData(word=text + " ", start=i, end=i + .9, confidence=.9, line_id=0)
               for i, text in enumerate(["Hoy", "voy", "cantar"])]
    result = _verify_and_repair_lines(aligned, song, [(0, 3)], [])
    assert [w.word for w in result] == ["Hoy ", "voy ", "a ", "cantar "]
    assert result[0].start == 0 and result[-1].start == 2 and result[-1].end == 2.9
    assert all(w.start < w.end for w in result)
    assert all(a.end <= b.start for a, b in zip(result, result[1:]))


def test_unrelated_download_does_not_replace_the_recording():
    from modules.Lyrics.lyrics_aligner import lyrics_on_whisper_times

    song = lyrics.Lyrics([lyrics.LyricLine("Una brisa de verano")])
    segments = [{"words": [{"word": word, "start": i, "end": i + .8}
                           for i, word in enumerate("Rain falls all night".split())]}]
    assert lyrics_on_whisper_times(song, segments) is None
