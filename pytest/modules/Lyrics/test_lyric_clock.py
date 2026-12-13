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
