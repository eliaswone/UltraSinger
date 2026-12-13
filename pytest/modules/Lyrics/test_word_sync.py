"""Word-level timing checks using local, deterministic decoder and alignment results."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from modules.Lyrics import lyrics_aligner as aligner
from modules.Lyrics.lyrics import LyricLine, Lyrics
from modules.Speech_Recognition.TranscribedData import TranscribedData


def words(text, times):
    return [TranscribedData(word=token, start=t, end=t + .3) for token, t in zip(text.split(), times)]


def refine(original, heard):
    pipeline = Mock()
    pipeline.model.transcribe.return_value = ([SimpleNamespace(words=heard)], None)
    audio = np.full(15 * aligner.SAMPLE_RATE, .5, dtype=np.float32)
    return aligner.refine_lyric_clock(original, pipeline, audio, "es")


def test_near_imperfect_repeat_beats_distant_exact_repeat():
    original = words("Quiero volver contigo", [7.6, 8.1, 8.6])
    distant = words("Quiero volver contigo", [1, 1.5, 2])
    nearby = words("Kiero bolver contigu", [7.1, 7.5, 8.2])
    result = refine(original, distant + nearby)
    assert [w.word for w in result] == [w.word for w in original]
    assert [w.start for w in result] == pytest.approx([7.1, 7.5, 8.2])
    assert [w.end for w in result] == pytest.approx([7.4, 7.8, 8.5])


def test_silent_decoder_repetition_cannot_pull_words_off_the_voice():
    original = words("Todo vuelve hoy", [5, 5.5, 6])
    pipeline = Mock()
    heard = words("Todo vuelve hoy", [2, 2.5, 3])
    pipeline.model.transcribe.return_value = ([SimpleNamespace(words=heard)], None)
    audio = np.zeros(8 * aligner.SAMPLE_RATE, dtype=np.float32)
    audio[5 * aligner.SAMPLE_RATE:] = .5
    assert aligner.refine_lyric_clock(original, pipeline, audio, "es") == original


def test_one_missing_decoder_word_cannot_cancel_an_earlier_correction():
    original = words("Todo vuelve hoy otra vez aquí sin perder el paso", [2, 2.5, 3, 6, 6.5, 7, 7.4, 8, 8.5, 9])
    heard = words("Todo vuelve hoy otra vez aquí perder el paso", [1, 1.5, 2, 6, 6.5, 7, 7.3, 8.5, 9])
    result = refine(original, heard)
    assert [w.start for w in result[:3]] == [1, 1.5, 2]
    assert [w.word for w in result] == [w.word for w in original]
    assert all(a.start < a.end <= b.start for a, b in zip(result, result[1:]))
    assert result[-1] == original[-1]


def test_unheard_word_overtaken_by_anchor_stays_between_its_neighbours():
    original = words("Todo vuelve hoy aquí despacio", [1, 1.5, 2, 2.4, 7])
    result = refine(original, words("Todo vuelve hoy", [2, 2.5, 3]))
    assert [w.start for w in result[:3]] == [2, 2.5, 3]
    assert result[2].end <= result[3].start < result[3].end <= result[4].start
    assert result[3].end - result[3].start == pytest.approx(.3)
    assert result[-1] == original[-1]


def test_untimed_lyrics_keep_a_misheard_line_after_a_repeated_opening():
    texts = ["Quiero volver ahora", "Quiero volver caminando contigo", "Vuelve pronto"]
    heard = words("Quiero volver ahora Kiero bolver kaminando contigu Vuelve pronto",
                  [1, 1.5, 2, 4, 4.5, 5, 5.5, 7, 7.5])
    segments = [{"words": [vars(w) for w in heard]}]
    lyrics = Lyrics([LyricLine(text) for text in texts])
    windows = aligner.build_line_windows(lyrics, segments)
    assert [line.text for line in lyrics.lines] == texts
    assert [start for start, _ in windows] == [1, 4, 7]
    fallback = aligner.lyrics_on_whisper_times(lyrics, segments)
    assert "".join(w.word for w in fallback).strip() == " ".join(texts)
    assert [w.start for w in fallback] == [w.start for w in heard]


@pytest.mark.parametrize("timed", [True, False])
def test_word_timing_uses_nearby_sounds_without_rewriting_provider_text(monkeypatch, timed):
    text = "Hoy camino contigo hasta mi casa"
    lyrics = Lyrics([LyricLine(text, start=1 if timed else None)])
    forced = words(text, [1, 1.4, 2.4, 3.3, 3.9, 4.7])
    heard = words("Hoy kamino eh contigo asta casa", [1, 1.7, 2, 2.7, 3.1, 4.5])
    audio = np.full(6 * aligner.SAMPLE_RATE, .5, dtype=np.float32)
    audio[:aligner.SAMPLE_RATE] = 0
    audio[int(2.3 * aligner.SAMPLE_RATE):int(2.7 * aligner.SAMPLE_RATE)] = 0
    monkeypatch.setattr(aligner.whisperx, "load_audio", lambda _: audio)
    monkeypatch.setattr(aligner.whisperx, "load_align_model", lambda **_: (None, {}))
    result = {"segments": [{"words": [vars(w) for w in forced]}]}
    monkeypatch.setattr(aligner.whisperx, "align", lambda *a, **k: result)
    aligned = aligner.align_lyrics_to_audio(lyrics, "voice.wav", "es", "cpu",
                                            fallback_segments=[{"words": [vars(w) for w in heard]}])

    assert "".join(w.word for w in aligned).strip() == text
    assert [w.line_id for w in aligned] == [0] * len(forced)
    assert [w.start for w in aligned] == pytest.approx([1, 1.7, 2.7, 3.1, 3.9, 4.5])
    assert aligned[1].end <= 2.3
    assert aligned[-1].end == forced[-1].end
    assert all(a.start < a.end <= b.start for a, b in zip(aligned, aligned[1:]))
