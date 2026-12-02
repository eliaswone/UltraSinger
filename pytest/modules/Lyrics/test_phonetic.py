"""Tests for the phonetic correction of a transcription with the original lyrics."""

import unittest

from modules.Lyrics.phonetic import (
    correct_transcription_with_lyrics,
    correct_words_with_line,
    phonetic_key,
    phonetic_similarity,
)
from modules.Speech_Recognition.TranscribedData import TranscribedData


def word(text, start, end, confidence=0.5):
    return TranscribedData(confidence=confidence, word=text, start=start, end=end)


class TestPhoneticKey(unittest.TestCase):
    def test_collapses_spanish_sounds(self):
        self.assertEqual(phonetic_key("vaca"), phonetic_key("baca"))
        self.assertEqual(phonetic_key("corazón"), phonetic_key("corason"))
        self.assertEqual(phonetic_key("llave"), phonetic_key("yave"))
        self.assertEqual(phonetic_key("hola"), phonetic_key("ola"))
        self.assertEqual(phonetic_key("gente"), phonetic_key("jente"))

    def test_similar_words_match(self):
        self.assertGreater(phonetic_similarity("garbenias", "gardenias"), 0.7)
        self.assertGreater(phonetic_similarity("despachada", "despecha"), 0.6)
        self.assertLess(phonetic_similarity("corazon", "ventana"), 0.4)


class TestCorrection(unittest.TestCase):
    def test_corrects_misheard_words_and_keeps_the_timings(self):
        transcribed = [
            word("garbenias ", 1.0, 2.0),
            word("para ", 2.1, 2.5),
            word("mi ", 2.6, 3.0),
        ]

        corrected = correct_transcription_with_lyrics(transcribed, ["gardenias para ti"])

        self.assertEqual([data.word for data in corrected], ["gardenias ", "para ", "ti "])
        self.assertEqual([(data.start, data.end) for data in corrected], [(1.0, 2.0), (2.1, 2.5), (2.6, 3.0)])

    def test_does_not_touch_an_unrelated_transcription(self):
        transcribed = [word("ventana ", 1.0, 2.0)]

        corrected = correct_transcription_with_lyrics(transcribed, ["corazón"])

        self.assertEqual([data.word for data in corrected], ["ventana "])

    def test_corrects_a_single_line(self):
        words = [word("garbenias ", 1.0, 2.0), word("para ", 2.1, 2.5)]

        corrected = correct_words_with_line(words, "gardenias para")

        self.assertEqual([data.word for data in corrected], ["gardenias ", "para "])


if __name__ == "__main__":
    unittest.main()
