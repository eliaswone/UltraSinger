"""Regression tests for the final vocal-onset pass, without model downloads."""

from unittest.mock import Mock

import numpy as np
import pytest

from modules.Lyrics import lyrics_aligner as aligner
from modules.Lyrics.lyrics import LyricLine, Lyrics


def segment(text, start):
    words = [{"word": word, "start": start + i * .4, "end": start + i * .4 + .32, "score": .9}
             for i, word in enumerate(text.split())]
    return {"text": text, "start": start, "end": words[-1]["end"], "words": words}


def run_alignment(monkeypatch, lines, detected, retry, *, timed=True, transcript=True):
    audio = np.zeros(15 * aligner.SAMPLE_RATE, dtype=np.float32)
    for _, start in lines:
        audio[int(start * aligner.SAMPLE_RATE):int((start + .8) * aligner.SAMPLE_RATE)] = .5
    lyrics = Lyrics([LyricLine(text, start=start if timed else None) for text, start in lines])
    heard = [segment(text, start) for text, start in lines] if transcript else []
    model = Mock(return_value=(object(), {}))
    initial = [segment(text, start) for (text, _), start in zip(lines, detected)]
    realign = Mock(side_effect=[{"segments": initial}, retry])
    monkeypatch.setattr(aligner.whisperx, "load_audio", lambda _: audio)
    monkeypatch.setattr(aligner.whisperx, "load_align_model", model)
    monkeypatch.setattr(aligner.whisperx, "align", realign)
    result = aligner.align_lyrics_to_audio(lyrics, "voice.wav", "es", "cpu", fallback_segments=heard)
    model.assert_called_once()
    return result, realign


@pytest.mark.parametrize("offset", [.45, -.35])
@pytest.mark.parametrize("timed", [True, False])
def test_correct_only_displaced_line_preserving_lyrics_and_neighbours(monkeypatch, capsys, offset, timed):
    lines = [("Todo bien", 1), ("Qué alegría", 4), ("Vuelvo hoy", 7)]
    retry = {"segments": [segment("que alegria", 4.02)]}
    result, align = run_alignment(monkeypatch, lines, [1, 4 + offset, 7.15], retry, timed=timed)
    assert align.call_count == 2
    windows, model, _, audio, _ = align.call_args.args
    assert model is align.call_args_list[0].args[1] and audio is align.call_args_list[0].args[3]
    assert [w["text"] for w in windows] == ["Qué alegría"]
    assert result[1].end <= windows[0]["start"] < min(4, 4 + offset)
    assert max(4, 4 + offset) + .72 < windows[0]["end"] <= result[4].start
    assert [w.start for w in result] == pytest.approx([1, 1.4, 4.02, 4.42, 7.15, 7.55])
    assert [w.line_id for w in result] == [0, 0, 1, 1, 2, 2]
    assert "".join(w.word for w in result).strip() == "Todo bien Qué alegría Vuelvo hoy"
    assert "3 starts checked, 1 retried, 1 corrected" in capsys.readouterr().out


def test_vocal_entry_can_confirm_a_missed_start_without_a_whisper_match(monkeypatch):
    lines = [("Otra vez", 2)]
    result, align = run_alignment(monkeypatch, lines, [2.4], {"segments": [segment("Otra vez", 2.01)]},
                                  transcript=False)
    assert align.call_count == 2
    assert result[0].start == 2.01


@pytest.mark.parametrize("retry", [
    RuntimeError("unavailable"), {"segments": []}, {"segments": [segment("Otro texto", 4)]},
    {"segments": [segment("Una vez", 3.2)]}, {"segments": [segment("Una vez", 7)]},
])
def test_bad_retry_keeps_first_pass_intact(monkeypatch, retry):
    result, align = run_alignment(monkeypatch, [("Una vez", 4), ("Una vez", 7)], [4.5, 7], retry)
    assert align.call_count == 2
    assert [w.start for w in result] == pytest.approx([4.5, 4.9, 7, 7.4])
    assert "".join(w.word for w in result).strip() == "Una vez Una vez"


def test_no_second_pass_for_matching_or_threshold_starts(monkeypatch):
    _, align = run_alignment(monkeypatch, [("Ya ves", 1), ("Aquí voy", 4)], [1, 4.15], None)
    assert align.call_count == 1


def test_retry_clipped_to_window_uses_confirmed_attack_not_padded_silence(monkeypatch):
    # The Spanish model can assign the padding to its edge words, including
    # one extra 20 ms frame beyond the requested window.
    retry = segment("Buena noche", 3.65)
    retry["words"][0]["end"] = 4.35
    retry["words"][1].update(start=4.4, end=5.54)
    result, _ = run_alignment(monkeypatch, [("Buena noche", 4)], [4.45], {"segments": [retry]})
    assert result[0].start == pytest.approx(4)
    assert result[1].start == pytest.approx(4.4)
    assert result[1].end == pytest.approx(5.17)
    assert "".join(w.word for w in result) == "Buena noche "


def test_correct_entry_without_retiming_words_after_a_stable_anchor(monkeypatch):
    retry = segment("Hoy voy cantando", 4)
    retry["words"][1].update(start=4.83, end=5.04)
    retry["words"][2].update(start=5.05, end=5.55)
    result, _ = run_alignment(monkeypatch, [("Hoy voy cantando", 4)], [4.45], {"segments": [retry]})
    assert [w.start for w in result] == pytest.approx([4, 4.85, 5.25])
    assert [w.end for w in result] == pytest.approx([4.32, 5.17, 5.57])
