"""Reconcile both sides of a clipped lyric boundary without moving the whole song."""

from unittest.mock import Mock

import numpy as np
import pytest

from modules.Lyrics import lyrics_aligner as aligner
from modules.Lyrics.lyrics import LyricLine, Lyrics


def segment(text, spans, score=.8):
    return {"text": text, "start": spans[0][0], "end": spans[-1][1],
            "words": [dict(word=t, start=a, end=b, score=score) for t, (a, b) in zip(text.split(), spans)]}


def render(monkeypatch, *, repeat=None, retry=None):
    rate = aligner.SAMPLE_RATE
    random = np.random.default_rng(42)
    audio = np.zeros(13 * rate, dtype=np.float32)

    def phrase():
        return np.repeat(random.uniform(.25, .6, 200), rate // 50)

    audio[rate:5 * rate] = phrase()
    initial = [segment("Viene hoy", [(1, 1.6), (1.6, 1.7)], score=.2),
               segment("Canta sin miedo", [(1.8, 3.1), (3.2, 3.95), (4.2, 5)])]
    if repeat:
        audio[7 * rate:11 * rate] = phrase() if repeat == "different" else .8 * audio[rate:5 * rate]
        last_start = 10.26 if repeat == "jitter" else 10.2
        initial.extend([segment("Viene hoy", [(7, 7.6), (7.6, 8.44)]),
                        segment("CANTA sin miedo", [(8.6, 9.38), (9.7, 10), (last_start, 11)])])
    lyrics = Lyrics([LyricLine(line["text"], start=line["start"], end=line["end"]) for line in initial])
    model = Mock(side_effect=[{"segments": initial}, retry or {"segments": []}])
    monkeypatch.setattr(aligner.whisperx, "load_audio", lambda _: audio)
    monkeypatch.setattr(aligner.whisperx, "load_align_model", lambda **_: (None, {}))
    monkeypatch.setattr(aligner.whisperx, "align", model)
    result = aligner.align_lyrics_to_audio(lyrics, "voice.wav", "es", "cpu")

    assert "".join(w.word for w in result).strip() == " ".join(line["text"] for line in initial)
    assert [w.line_id for w in result] == [i for i, line in enumerate(initial) for _ in line["words"]]
    assert all(w.start < w.end for w in result)
    assert all(a.end <= b.start for a, b in zip(result, result[1:]))
    return result, model


@pytest.mark.parametrize("repeat, last_start", [("same", 10.2), ("jitter", 10.26)])
def test_same_vocal_pattern_repairs_clipped_boundary_up_to_stable_word(monkeypatch, repeat, last_start):
    words, model = render(monkeypatch, repeat=repeat)
    assert [w.start for w in words] == pytest.approx([1, 1.6, 2.6, 3.7, 4.2, 7, 7.6, 8.6, 9.7, last_start])
    assert [w.end for w in words] == pytest.approx([1.6, 2.44, 3.38, 4, 5, 7.6, 8.44, 9.38, 10, 11])
    model.assert_called_once()


def test_matching_text_without_matching_audio_cannot_move_a_boundary(monkeypatch):
    words, _ = render(monkeypatch, repeat="different")
    assert [w.start for w in words] == [1, 1.6, 1.8, 3.2, 4.2, 7, 7.6, 8.6, 9.7, 10.2]
    assert words[1].end == 1.7


@pytest.mark.parametrize("score", [.85, .1])
def test_unrepeated_verse_requires_joint_evidence_on_both_sides(monkeypatch, score):
    joint = segment("Viene hoy canta sin miedo",
                    [(1, 1.6), (1.6, 2.4), (2.55, 3.4), (3.65, 4), (4.23, 5)], score=score)
    words, model = render(monkeypatch, retry={"segments": [joint]})
    assert model.call_count == 2
    assert model.call_args.args[0][0]["text"] == "Viene hoy Canta sin miedo"
    if score > .5:
        assert [w.start for w in words] == [1, 1.6, 2.55, 3.65, 4.2]
        assert [w.end for w in words] == [1.6, 2.4, 3.4, 4, 5]
    else:
        assert [w.start for w in words] == [1, 1.6, 1.8, 3.2, 4.2]
        assert words[1].end == 1.7
