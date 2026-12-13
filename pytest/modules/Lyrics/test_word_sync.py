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
