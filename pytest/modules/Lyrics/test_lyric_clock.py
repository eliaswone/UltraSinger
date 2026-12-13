"""Check the word clock used to place untimed lyrics, without model downloads."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from modules.Lyrics.lyrics import LyricLine, Lyrics
from modules.Lyrics import lyrics_aligner as aligner
from modules.Speech_Recognition import Whisper
from modules.Speech_Recognition.TranscribedData import TranscribedData


def test_last_decoder_match_does_not_pull_the_rest_of_the_song_into_a_pause():
    audio = np.zeros(31 * Whisper.SAMPLE_RATE, dtype=np.float32)
    audio[5 * Whisper.SAMPLE_RATE:8 * Whisper.SAMPLE_RATE] = .5
    audio[10 * Whisper.SAMPLE_RATE:30 * Whisper.SAMPLE_RATE] = .5
    heard = [SimpleNamespace(word=word, start=t, end=t + 1)
             for word, t in zip("Here we go".split(), [5, 6, 7])]
    pipeline = Mock()
    pipeline.model.transcribe.return_value = ([SimpleNamespace(words=heard)], None)
    original = [TranscribedData(word=w.word, start=w.start - .5, end=w.end - .5) for w in heard]
    original.append(TranscribedData(word="now", start=7.9, end=8.2))
    original.extend(TranscribedData(word=str(i), start=10 + i * 2, end=12 + i * 2) for i in range(10))

    revised = aligner.refine_lyric_clock(original, pipeline, audio, "en")

    assert revised[2].end == revised[3].start == 8
    assert revised[3].end == 8.2
    assert revised[4:] == original[4:]
    assert [w.word for w in revised] == [w.word for w in original]


@pytest.mark.parametrize("mode", ["plain", "timed", "whisper", "unavailable", "unrelated"])
def test_voice_clock_only_recovers_confirmed_untimed_phrases(monkeypatch, tmp_path, mode):
    import UltraSinger as engine

    vocal = tmp_path / "vocals.wav"
    vocal.touch()
    paths = SimpleNamespace(cache_folder_path=str(tmp_path), processing_audio_path="muted.wav",
                            vocals_audio_file_path=str(vocal))
    data = SimpleNamespace(media_info=SimpleNamespace(language="es"), process_data_paths=paths)
    timed = mode == "timed"
    lyrics = Lyrics([LyricLine("Aquí viene el sol", start=1 if timed else None),
                     LyricLine("Otra vez juntos", start=6 if timed else None)], source="lyrics.ovh")
    monkeypatch.setattr(engine, "GetLyrics", lambda _: lyrics)
    monkeypatch.setattr(engine, "PostProcessTranscription", lambda *a, **k: None)
    monkeypatch.setattr(engine, "AlignLyrics", lambda *a, **k: None)
    monkeypatch.setattr(engine.settings, "lyrics_source", "whisper" if mode == "whisper" else "auto")
    monkeypatch.setattr(engine.settings, "language", "es")
    monkeypatch.setattr(engine.settings, "use_separated_vocal", True)
    monkeypatch.setattr(engine.settings, "force_whisper_cpu", True)
    monkeypatch.setattr(engine.settings, "skip_cache_transcription", False)
    audio = np.zeros(9 * Whisper.SAMPLE_RATE, dtype=np.float32)
    for start, end in [(1, 3), (6, 8)]:
        audio[start * Whisper.SAMPLE_RATE:end * Whisper.SAMPLE_RATE] = .5
    load_audio = Mock(return_value=audio)
    monkeypatch.setattr(Whisper.whisperx, "load_audio", load_audio)
    pipeline = Mock()
    monkeypatch.setattr(Whisper.whisperx, "load_model", Mock(return_value=pipeline))
    monkeypatch.setattr(Whisper.whisperx, "load_align_model", lambda **_: (None, {}))
    text = "aqui viene el sol otra vez juntos"
    pipeline.transcribe.return_value = {"language": "es", "segments": [{"text": text}]}
    # Forced alignment squeezed the first phrase into the next vocal entry.
    late = [6, 6.05, 6.10, 6.15, 6.2, 6.7, 7.2]
    forced = [dict(word=w, start=t, end=t + .05, score=.9) for w, t in zip(text.split(), late)]
    monkeypatch.setattr(Whisper.whisperx, "align", Mock(return_value={"segments": [{"words": forced}]}))
    tokens = "uno dos tres cuatro cinco seis siete" if mode == "unrelated" else text
    # The decoder includes a long pause in the first word of the second phrase.
    direct = [SimpleNamespace(word=w, start=t, end=e, probability=.95)
              for w, t, e in zip(tokens.split(), [1, 1.5, 2, 2.5, 3, 6.7, 7.2],
                                 [1.5, 2, 2.5, 3, 6.65, 7.2, 8])]
    pipeline.model.transcribe.return_value = ([SimpleNamespace(words=direct)], None)
    if mode == "unavailable":
        pipeline.model.transcribe.side_effect = RuntimeError("no word clock")

    engine.TranscribeAudio(data)
    expected = [1, 1.5, 2, 2.5, 6, 6.7, 7.2] if mode == "plain" else late
    assert [w.start for w in data.transcribed_data] == pytest.approx(expected)
    if mode != "whisper":
        assert "".join(w.word for w in data.transcribed_data).strip() == "Aquí viene el sol Otra vez juntos"
    if timed or mode == "whisper":
        pipeline.model.transcribe.assert_not_called()
        load_audio.assert_called_once_with("muted.wav")
    else:
        assert pipeline.model.transcribe.call_args.kwargs["word_timestamps"]
        assert any(c.args[0] == str(vocal) for c in load_audio.call_args_list)

    if mode == "plain":
        engine.TranscribeAudio(data)
        assert [w.start for w in data.transcribed_data] == pytest.approx(expected)
        pipeline.model.transcribe.assert_called_once()
        monkeypatch.setattr(engine.settings, "lyrics_source", "whisper")
        engine.TranscribeAudio(data)
        assert [w.start for w in data.transcribed_data] == pytest.approx(late)
        pipeline.model.transcribe.assert_called_once()


def test_untimed_window_begins_at_the_matched_phrase_not_a_stray_word():
    line = Lyrics([LyricLine("Hoy voy al mar")])
    words = [dict(word=w, start=t, end=t + .25)
             for w, t in zip("hoy ruido hoy voy al mar".split(), [1, 1.3, 2.7, 3, 3.3, 3.6])]
    windows = aligner.build_line_windows(line, [{"words": words}])
    assert windows[0][0] == pytest.approx(2.7)


def test_final_word_spanning_silence_cannot_take_the_next_vocal_entry():
    lyrics = Lyrics([LyricLine("Una luz"), LyricLine("Otra vez")])
    words = [dict(word=w, start=a, end=b) for w, a, b in
             [("Una", 1, 1.45), ("luz", 1.45, 5.18), ("Otra", 5.2, 5.5), ("vez", 5.5, 6)]]
    mask = np.zeros(150, dtype=bool)
    mask[20:40] = mask[80:120] = True
    windows = aligner.build_line_windows(lyrics, [{"words": words}], voiced_mask=mask)
    assert windows == [(1, 2), (4, 6)]


def test_repeated_verse_requires_matching_neighbours_words_and_singing():
    part = ["Cada noche", "Salgo solo para verte otra vez", "Desde aquí"]
    heard = part + ["Cada noche", "algo solo ruido", "Desde aquí"]
    words = [dict(word=w, start=3 * i + j * .4, end=3 * i + j * .4 + .35)
             for i, text in enumerate(heard) for j, w in enumerate(text.split())]
    for sung in [True, False]:
        lyrics = Lyrics([LyricLine(t) for t in part * 2])
        mask = np.zeros(400, dtype=bool)
        for i in range(6):
            if i != 4 or sung:
                mask[60 * i:60 * i + 35] = True
        windows = aligner.build_line_windows(lyrics, [{"words": words}], voiced_mask=mask)
        assert [l.text for l in lyrics.lines] == (part * 2 if sung else part + part[::2])
        if sung:
            assert windows[4][0] == pytest.approx(12)
            assert windows[3][1] <= windows[4][0] < windows[4][1] <= windows[5][0]


def test_borrowed_timing_does_not_cover_end_of_previous_verse(monkeypatch):
    lyrics = Lyrics([LyricLine("Todo bien", start=1), LyricLine("Una vez más", start=3)])
    heard = [{"word": w, "start": s, "end": e} for w, s, e in
             [("Todo", 1, 1.8), ("bien", 1.8, 2.7), ("Una", 2.75, 3.3), ("vez", 3.3, 3.6), ("más", 3.6, 4)]]
    audio = np.zeros(6 * aligner.SAMPLE_RATE)
    audio[aligner.SAMPLE_RATE:] = .5
    monkeypatch.setattr(aligner.whisperx, "load_audio", lambda _: audio)
    monkeypatch.setattr(aligner.whisperx, "load_align_model", lambda **_: (None, {}))
    result = {"segments": [{"words": [heard[0], dict(heard[1], end=2.95)]}, {"words": []}]}
    monkeypatch.setattr(aligner.whisperx, "align", lambda *a, **k: result)
    words = aligner.align_lyrics_to_audio(lyrics, "voice.wav", "es", "cpu", fallback_segments=[{"words": heard}])
    assert "".join(w.word for w in words).strip() == "Todo bien Una vez más"
    assert words[1].end <= words[2].start < words[2].end
