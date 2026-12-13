"""Local timing repairs on isolated vocals, without a model or network access."""

import numpy as np
import pytest

from modules.Lyrics import lyrics_aligner as aligner
from modules.Lyrics.lyrics import LyricLine, Lyrics


def align(monkeypatch, text, spans, singing, heard=()):
    rate = aligner.SAMPLE_RATE
    audio = np.zeros(9 * rate, dtype=np.float32)
    for start, end in singing:
        t = np.arange(round(start * rate), round(end * rate)) / rate
        # A sustained note with pitch modulation and brief troughs in amplitude.
        audio[round(start * rate):round(end * rate)] = (
            (.28 + .24 * np.sin(2 * np.pi * 5 * t)) * np.sin(2 * np.pi * 220 * t + np.sin(2 * np.pi * 5 * t))
        )
    lyrics = Lyrics([LyricLine(text, start=spans[0][0], end=spans[-1][1])])
    words = [dict(word=w, start=a, end=b) for w, (a, b) in zip(text.split(), spans)]
    monkeypatch.setattr(aligner.whisperx, "load_audio", lambda _: audio)
    monkeypatch.setattr(aligner.whisperx, "load_align_model", lambda **_: (None, {}))
    monkeypatch.setattr(aligner.whisperx, "align", lambda *a, **k: {"segments": [{"words": words}]})
    reference = [dict(word=w, start=a, end=b) for w, a, b in heard]
    result = aligner.align_lyrics_to_audio(lyrics, "voice.wav", "es", "cpu",
                                          fallback_segments=[{"words": reference}])
    assert "".join(w.word for w in result).strip() == text
    assert all(w.line_id == 0 and w.start < w.end for w in result)
    assert all(a.end <= b.start for a, b in zip(result, result[1:]))
    return result


@pytest.mark.parametrize("end", [2.4, 5.5])
def test_sustained_ending_follows_the_release_not_vibrato_or_silence(monkeypatch, end):
    result = align(monkeypatch, "Vuelve a cantar", [(1, 1.5), (1.5, 2), (2, end)],
                   [(1, 2.45), (2.55, 3.5), (6, 6.7)])
    assert [w.start for w in result] == [1, 1.5, 2]
    assert result[-1].end == pytest.approx(3.5, abs=.05)


def test_long_line_reclaims_sung_gap_only_for_clipped_word(monkeypatch):
    spans = [(1, 1.3), (1.3, 1.6), (1.6, 2.9), (3.4, 3.7), (3.7, 4), (4, 4.3), (5.1, 5.15)]
    result = align(monkeypatch, "Esta vez cantamos todos al mismo son", spans, [(1, 2.9), (3.4, 5.15)])
    assert [(w.start, w.end) for w in result[:-1]] == spans[:-1]
    assert (result[-1].start, result[-1].end) == pytest.approx((4.3, 5.15))


def test_a_long_hold_cannot_push_the_last_words_into_the_next_attack(monkeypatch):
    heard = [("Canta", 1, 1.5), ("una", 1.5, 1.9), ("canción", 1.9, 3.5)]
    result = align(monkeypatch, "Canta una canción", [(1, 4.85), (4.85, 4.9), (4.9, 5.1)],
                   [(1, 3.5), (4.9, 6)], heard)
    assert [w.start for w in result] == pytest.approx([1, 1.5, 1.9])
    assert result[-1].end == pytest.approx(3.5, abs=.05)


def test_clipped_ending_after_an_empty_gap_returns_to_its_confirmed_phrase(monkeypatch):
    heard = [("Canta", 1, 1.5), ("una", 1.5, 1.9), ("canción", 1.9, 2.8)]
    result = align(monkeypatch, "Canta una canción", [(1, 1.5), (1.5, 1.9), (4.4, 4.45)],
                   [(1, 2.6), (3.8, 6)], heard)
    assert [w.start for w in result] == pytest.approx([1, 1.5, 1.9])
    assert result[-1].end == pytest.approx(2.6, abs=.05)


@pytest.mark.parametrize("ending", ["uh, uh-uh", "hum, hum-hum", "na, na-na"])
def test_vocables_recover_their_attacks_without_moving_the_verse(monkeypatch, ending):
    spans = [(1, 1.6), (1.6, 2.5), (4.3, 4.36), (4.36, 4.5)]
    result = align(monkeypatch, "Cantamos juntos " + ending, spans,
                   [(1, 2.5), (3, 3.3), (3.45, 3.8), (3.95, 4.5)])
    assert [(w.start, w.end) for w in result[:2]] == spans[:2]
    assert [w.start for w in result[2:]] == pytest.approx([3, 3.45], abs=.05)
    assert result[2].end == pytest.approx(3.3, abs=.05)
    assert result[-1].end == pytest.approx(4.5, abs=.05)


def test_a_real_breath_or_confirmed_fast_word_is_not_filled(monkeypatch):
    spans = [(1, 1.8), (1.8, 2.2), (2.9, 2.98), (2.98, 3.5)]
    text = "Todo vuelve a empezar"
    heard = [(word, a, b) for word, (a, b) in zip(text.split(), spans)]
    result = align(monkeypatch, text, spans, [(1, 2.2), (2.9, 3.5), (4, 5)], heard)
    assert [(w.start, w.end) for w in result] == spans


def test_vocables_in_a_long_line_stop_before_the_next_word(monkeypatch):
    spans = [(1, 1.6), (1.6, 2.5), (4.1, 4.2), (4.2, 4.3), (4.3, 4.5), (5, 6)]
    result = align(monkeypatch, "Cantamos juntos uh hum na otra", spans,
                   [(1, 2.5), (3, 3.3), (3.45, 3.8), (3.95, 4.5), (5, 6)])
    assert [w.start for w in result] == pytest.approx([1, 1.6, 3, 3.45, 3.95, 5], abs=.05)
    assert [w.end for w in result] == pytest.approx([1.6, 2.5, 3.3, 3.8, 4.5, 6], abs=.05)


def test_a_long_first_word_spanning_a_breath_starts_at_the_restart():
    lyrics = Lyrics([LyricLine("Una voz"), LyricLine("Entre las nubes")])
    words = [dict(word=w, start=a, end=b) for w, a, b in
             [("Una", 1, 1.4), ("voz", 1.4, 2), ("Entre", 2, 4.5), ("las", 4.5, 4.8), ("nubes", 4.8, 6)]]
    mask = np.zeros(140, dtype=bool)
    mask[20:50] = True
    mask[80:120] = True
    mask[81:84] = False  # A soft attack before the vowel.
    windows = aligner.build_line_windows(lyrics, [{"words": words}], voiced_mask=mask)
    assert windows == [(1, 2.5), (4, 6)]


def test_clipped_opening_after_a_breath_does_not_extend_the_previous_verse():
    lyrics = Lyrics([LyricLine("Una voz"), LyricLine("Entre las nubes")])
    words = [dict(word=w, start=a, end=b) for w, a, b in
             [("Una", 1, 1.4), ("voz", 1.4, 2.5), ("Entre", 5, 5.08), ("las", 5.1, 5.5), ("nubes", 5.5, 6)]]
    mask = np.zeros(140, dtype=bool)
    mask[20:50] = True
    mask[80:120] = True
    windows = aligner.build_line_windows(lyrics, [{"words": words}], voiced_mask=mask)
    assert windows == [(1, 2.5), (4, 6)]


def test_two_weak_hearings_of_the_same_long_line_confirm_each_other():
    stanza = ["Vuelvo aquí", "Cuando la montaña se ilumina", "Sale el sol"]
    lyrics = Lyrics([LyricLine(line) for line in stanza * 2])
    text = ["Vuelvo aquí", "ruido tal montaña ruido más", "Sale el sol"] * 2
    heard = [dict(word=w, start=i * 3 + j * .4, end=i * 3 + (j + 1) * .4)
             for i, line in enumerate(text) for j, w in enumerate(line.split())]
    mask = np.ones(360, dtype=bool)
    windows = aligner.build_line_windows(lyrics, [{"words": heard}], voiced_mask=mask)
    assert [line.text for line in lyrics.lines] == stanza * 2
    assert [a for a, _ in windows] == pytest.approx([0, 3, 6, 9, 12, 15])
