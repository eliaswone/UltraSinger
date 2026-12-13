"""Regression tests for bursts inside aligned lyrics, without model downloads."""

from unittest.mock import Mock

import numpy as np
import pytest

from modules.Lyrics import lyrics_aligner as aligner
from modules.Lyrics.lyrics import LyricLine, Lyrics


def segment(text, times):
    words = [{"word": token, "start": start, "end": end}
             for token, start, end in zip(text.split(), times, times[1:])]
    return {"text": text, "start": times[0], "end": times[-1], "words": words}


def test_untimed_lyrics_cannot_borrow_the_next_verse_to_meet_a_syllable_estimate():
    heard = [segment("Caminamos juntos hasta casa", [1, 1.6, 1.9, 2.2, 2.5]),
             segment("Otra mañana", [2.5, 3, 3.5])]
    lyrics = Lyrics([LyricLine(heard[0]["text"]), LyricLine("missing"), LyricLine(heard[1]["text"])])
    windows = aligner.build_line_windows(lyrics, heard)
    assert [line.text for line in lyrics.lines] == [s["text"] for s in heard]
    assert windows[0] == (1, 2.5)
    assert windows[1][0] == 2.5


def align(monkeypatch, line, heard=None, pause=None):
    audio = np.full(10 * aligner.SAMPLE_RATE, .5, dtype=np.float32)
    audio[:int(line["start"] * aligner.SAMPLE_RATE)] = 0
    if pause:
        audio[int(pause[0] * aligner.SAMPLE_RATE):int(pause[1] * aligner.SAMPLE_RATE)] = 0
    monkeypatch.setattr(aligner.whisperx, "load_audio", lambda _: audio)
    monkeypatch.setattr(aligner.whisperx, "load_align_model", lambda **_: (None, {}))
    model = Mock(return_value={"segments": [line]})
    monkeypatch.setattr(aligner.whisperx, "align", model)
    lyrics = Lyrics([LyricLine(line["text"], start=line["start"], end=line["end"])])
    result = aligner.align_lyrics_to_audio(lyrics, "voice.wav", "es", "cpu",
                                          fallback_segments=[heard] if heard else [])
    model.assert_called_once()
    assert "".join(w.word for w in result).strip() == line["text"]
    assert all(w.line_id == 0 and w.start < w.end for w in result)
    assert all(a.end <= b.start for a, b in zip(result, result[1:]))
    return result


def test_burst_inside_long_verse_follows_heard_words_without_moving_neighbours(monkeypatch):
    line = segment("Hoy canto Aquí se vive mejor con música otra vez",
                   [1, 1.35, 2, 2.04, 2.08, 2.12, 2.2, 2.24, 3.44, 4, 4.5])
    heard = segment("hoy canto aqui se vive mejor con musica otra vez",
                    [1, 1.4, 2, 2.23, 2.39, 2.67, 2.88, 3.04, 3.5, 4.1, 4.5])
    words = align(monkeypatch, line, heard)
    assert [w.start for w in words] == pytest.approx([1, 1.35, 2, 2.23, 2.39, 2.67, 2.88, 3.04, 3.44, 4])
    assert words[-1].end == 4.5


@pytest.mark.parametrize("times", [[1, 1.04, 1.08, 1.12, 1.2, 1.24, 2.44],
                                   [1, 2.2, 2.24, 2.32, 2.36, 2.4, 2.44]])
def test_without_matching_words_use_sung_time_not_the_pause_or_next_phrase(monkeypatch, times):
    line = segment("Vuelvo a casa antes de tiempo otra vez", times + [4, 4.5])
    line["words"][6]["start"] = 3.5
    words = align(monkeypatch, line)
    assert words[0].start == 1 and words[5].end == 2.44
    assert all(w.end - w.start >= .10 for w in words[:6])
    assert words[0].end - words[0].start > words[1].end - words[1].start
    assert [(w.start, w.end) for w in words[6:]] == [(3.5, 4), (4, 4.5)]


def test_rapid_delivery_confirmed_by_whisper_keeps_the_hold(monkeypatch):
    times = [1, 1.08, 1.16, 1.25, 1.33, 2.6]
    line = segment("Ya sé lo que soy", times)
    words = align(monkeypatch, line, line)
    assert [w.start for w in words] + [words[-1].end] == times


def test_short_burst_at_end_of_a_phrase_does_not_consume_the_following_gap(monkeypatch):
    line = segment("Canto por ti hoy otra vez", [1, 1.44, 1.63, 1.69, 1.73, 2.7, 3])
    line["words"][4]["start"] = 2.3
    words = align(monkeypatch, line)
    assert words[0].start == 1 and words[3].end == 1.73
    assert all(w.end - w.start >= .10 for w in words[:4])
    assert [w.start for w in words[4:]] == [2.3, 2.7]


@pytest.mark.parametrize("times, cut", [([1, 5.61, 5.75, 5.81, 5.87], 1),
                                        ([1, 1.06, 1.14, 1.22, 5.87], 3)])
def test_silence_inside_a_false_hold_separates_the_two_phrases(monkeypatch, times, cut):
    line = segment("Hoy voy a cantar", times)
    words = align(monkeypatch, line, pause=(3, 5.25))
    assert words[0].start == 1 and words[-1].end == 5.87
    assert words[cut - 1].end == pytest.approx(3)
    assert words[cut].start == pytest.approx(5.25)
    assert all(w.end - w.start >= .10 for w in words)
