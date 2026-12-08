"""Tests for the lyrics provider (LRCLIB parsing) and the line grouping of the writer."""

import unittest

from modules.Lyrics.lyrics import Lyrics, LyricLine, parse_lrc, parse_plain_lyrics
from modules.Midi.MidiSegment import MidiSegment
from modules.Ultrastar.ultrastar_writer import group_segments_into_lines
from modules.Lyrics.lyrics_aligner import build_line_windows
from modules.Speech_Recognition.TranscribedData import TranscribedData


class TestLrcParsing(unittest.TestCase):
    def test_parses_timestamps_and_skips_empty_lines(self):
        lrc = (
            "[00:10.50] First line\n"
            "[00:15.00]\n"
            "[00:20.25] Second line\n"
        )

        lines = parse_lrc(lrc)

        self.assertEqual([line.text for line in lines], ["First line", "Second line"])
        self.assertAlmostEqual(lines[0].start, 10.5)
        self.assertAlmostEqual(lines[0].end, 20.25)
        self.assertAlmostEqual(lines[1].start, 20.25)

    def test_parses_multiple_timestamps_for_the_same_text(self):
        lines = parse_lrc("[00:05.00][00:30.00] Chorus line\n")

        self.assertEqual(len(lines), 2)
        self.assertAlmostEqual(lines[0].start, 5.0)
        self.assertAlmostEqual(lines[1].start, 30.0)

    def test_plain_lyrics_drop_section_markers_and_annotations(self):
        plain = "[Verse 1]\nHello (x2)\n\n(♪)\nWorld\n"

        lines = parse_plain_lyrics(plain)

        self.assertEqual([line.text for line in lines], ["Hello", "World"])


    def test_a_repeat_that_is_not_sung_is_skipped(self):
        lyrics = Lyrics(lines=[
            LyricLine("chorus line one"),
            LyricLine("chorus line two"),
            LyricLine("chorus line one"),
            LyricLine("chorus line two"),
        ])
        # The recording contains the chorus only once
        segments = [
            {"text": "chorus line one", "start": 10.0, "end": 12.0,
             "words": [{"word": "chorus", "start": 10.0, "end": 10.8},
                       {"word": "line", "start": 10.9, "end": 11.3},
                       {"word": "one", "start": 11.4, "end": 12.0}]},
            {"text": "chorus line two", "start": 12.5, "end": 14.5,
             "words": [{"word": "chorus", "start": 12.5, "end": 13.3},
                       {"word": "line", "start": 13.4, "end": 13.8},
                       {"word": "two", "start": 13.9, "end": 14.5}]},
        ]

        windows = build_line_windows(lyrics, segments)

        assert windows is not None
        self.assertEqual(len(windows), 2)
        self.assertAlmostEqual(windows[0][0], 10.0)
        self.assertAlmostEqual(windows[1][0], 12.5)

    def test_keeps_the_transcription_when_the_alignment_is_bad(self):
        from modules.Lyrics.lyrics_aligner import _verify_and_repair_lines

        lyrics = Lyrics(lines=[LyricLine("gardenias para ti")])
        windows = [(10.0, 12.0)]
        transcribed = [
            TranscribedData(word="mal ", start=10.0, end=10.4, line_id=0, confidence=0.05),
        ]
        fallback = [{
            "text": "garbenias para mi",
            "start": 10.0,
            "end": 12.0,
            "words": [
                {"word": "garbenias", "start": 10.0, "end": 10.6, "score": 0.4},
                {"word": "para", "start": 10.7, "end": 11.2, "score": 0.6},
                {"word": "mi", "start": 11.3, "end": 12.0, "score": 0.5},
            ],
        }]

        repaired = _verify_and_repair_lines(transcribed, lyrics, windows, fallback)

        self.assertEqual([data.word for data in repaired], ["gardenias ", "para ", "ti "])
        self.assertEqual([data.start for data in repaired], [10.0, 10.7, 11.3])

    def test_keeps_a_well_aligned_line(self):
        from modules.Lyrics.lyrics_aligner import _verify_and_repair_lines

        lyrics = Lyrics(lines=[LyricLine("gardenias para ti")])
        windows = [(10.0, 12.0)]
        transcribed = [
            TranscribedData(word="gardenias ", start=10.0, end=10.6, line_id=0, confidence=0.8),
            TranscribedData(word="para ", start=10.7, end=11.2, line_id=0, confidence=0.8),
            TranscribedData(word="ti ", start=11.3, end=12.0, line_id=0, confidence=0.8),
        ]

        repaired = _verify_and_repair_lines(transcribed, lyrics, windows, [])

        self.assertEqual(repaired, transcribed)


class TestLineGrouping(unittest.TestCase):
    @staticmethod
    def segment(note, start, end, word, line_id=-1):
        return MidiSegment(note=note, start=start, end=end, word=word, line_id=line_id)

    def test_uses_original_lyric_lines(self):
        segments = [
            self.segment("C4", 0.0, 0.5, "Hello ", line_id=0),
            self.segment("D4", 0.5, 1.0, "beautiful ", line_id=0),
            self.segment("E4", 1.0, 1.5, "world ", line_id=0),
            self.segment("F4", 2.0, 2.5, "The ", line_id=1),
            self.segment("G4", 2.5, 3.0, "second ", line_id=1),
            self.segment("A4", 3.0, 3.5, "line ", line_id=1),
        ]

        lines = group_segments_into_lines(segments, max_line_chars=40)

        self.assertEqual(lines, [[0, 1, 2], [3, 4, 5]])

    def test_short_lyric_line_is_joined_to_the_previous_one(self):
        segments = [
            self.segment("C4", 0.0, 0.5, "A long enough ", line_id=0),
            self.segment("D4", 0.5, 1.0, "first line ", line_id=0),
            # "Mmm" alone would flash on screen for a fraction of a second
            self.segment("E4", 1.2, 1.4, "Mmm ", line_id=1),
        ]

        lines = group_segments_into_lines(segments, max_line_chars=40)

        self.assertEqual(lines, [[0, 1, 2]])

    def test_splits_long_lines_without_breaking_words(self):
        words = [f"word{i} " for i in range(20)]
        segments = [
            self.segment("C4", float(index), float(index) + 0.5, word, line_id=0)
            for index, word in enumerate(words)
        ]

        lines = group_segments_into_lines(segments, max_line_chars=30)

        self.assertGreater(len(lines), 1)
        # Every segment belongs to exactly one line, in order
        flat = [index for line in lines for index in line]
        self.assertEqual(flat, list(range(len(segments))))
        for line in lines:
            text = "".join(segments[index].word for index in line).strip()
            # An original lyric line may run up to 1.5 times the limit
            self.assertLessEqual(len(text), 45)

    def test_a_lyric_line_longer_than_the_limit_but_readable_is_not_cut(self):
        # A rap line of ~55 characters: cutting it at 40 started half a verse on a
        # new line of its own
        words = "Quiero un Phillipe Patek, Rolex, Cartier pa' no ver".split()
        segments = [self.segment("C4", 0.3 * i, 0.3 * i + 0.25, word + " ", line_id=0)
                    for i, word in enumerate(words)]

        lines = group_segments_into_lines(segments, max_line_chars=40)

        self.assertEqual(lines, [list(range(len(words)))])

    def test_a_very_long_lyric_line_is_cut_at_its_comma(self):
        words = ("Siempre sé lo que hay que hacer y duplico otra vez, "
                 "tengo el poder y nadie me lo va a quitar").split()
        segments = [self.segment("C4", 0.3 * i, 0.3 * i + 0.25, word + " ", line_id=0)
                    for i, word in enumerate(words)]

        lines = group_segments_into_lines(segments, max_line_chars=40)

        first = "".join(segments[index].word for index in lines[0]).strip()
        self.assertEqual(len(lines), 2)
        self.assertTrue(first.endswith("vez,"), first)

    def test_breaks_at_breaths_when_there_are_no_lyric_lines(self):
        segments = [
            self.segment("C4", 0.0, 0.5, "Oh "),
            self.segment("D4", 0.60, 1.0, "yeah "),
            self.segment("C4", 1.1, 1.5, "we "),
            self.segment("D4", 1.6, 2.0, "sing "),
            self.segment("C4", 2.1, 2.5, "along "),
            self.segment("D4", 2.6, 3.0, "now "),
            # A long silence after a phrase is a breath
            self.segment("E4", 5.0, 5.5, "Again "),
            self.segment("F4", 5.6, 6.0, "now "),
        ]

        lines = group_segments_into_lines(segments, max_line_chars=40)

        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], [0, 1, 2, 3, 4, 5])
        self.assertEqual(lines[1], [6, 7])


class TestLineWindows(unittest.TestCase):
    def test_uses_provider_timings(self):
        lyrics = Lyrics(lines=[
            LyricLine("One", start=1.0, end=2.0),
            LyricLine("Two", start=2.5, end=3.0),
        ])

        windows = build_line_windows(lyrics)

        assert windows is not None
        self.assertAlmostEqual(windows[0][0], 1.0)
        self.assertAlmostEqual(windows[1][0], 2.5)
        # A line keeps the screen until the next one starts, and is never shorter
        # than the time its syllables need
        self.assertGreaterEqual(windows[0][1], 2.0)
        self.assertGreaterEqual(windows[1][1], 3.0)

    def test_fast_provider_lines_do_not_overlap_the_next_line(self):
        # Rap: long lines sung faster than the syllable estimate. Stretching a window
        # into the next line made every line start where the next one is sung.
        lyrics = Lyrics(lines=[
            LyricLine("Quiero un Phillipe Patek, Rolex, Cartier pa' no ver la hora", start=20.58),
            LyricLine("Siempre sé lo que hay que hacer, duplico otra vez, tengo el poder", start=23.14),
            LyricLine("Viven pendiente' de mi name, mi plata, mi ex, shout out a mi team", start=26.59),
            LyricLine("No me gustaron sus reglas y fue", start=29.93),
        ])

        windows = build_line_windows(lyrics)

        assert windows is not None
        for (_, end), (next_start, _) in zip(windows, windows[1:]):
            self.assertLessEqual(end, next_start)
        self.assertAlmostEqual(windows[1][0], 23.14)
        self.assertAlmostEqual(windows[2][0], 26.59)

    @staticmethod
    def voice(words_with_starts):
        """Whisper-like segments of the vocals: one segment per (start, text) line"""
        segments = []
        for start, text in words_with_starts:
            words = [{"word": word, "start": start + 0.4 * index, "end": start + 0.4 * index + 0.3}
                     for index, word in enumerate(text.split())]
            segments.append({"text": text, "start": words[0]["start"], "end": words[-1]["end"],
                             "words": words})
        return segments

    def lines(self):
        return [
            LyricLine("quiero un reloj caro", start=10.0),
            LyricLine("siempre sé lo que hay", start=14.0),
            LyricLine("viven pendiente de mi", start=18.0),
            LyricLine("no me gustaron sus reglas", start=22.0),
        ]

    def test_provider_lines_follow_the_voice_when_the_whole_song_is_shifted(self):
        # LRCLIB timed a version with a shorter intro: every line is sung 1.5 s later
        lyrics = Lyrics(lines=self.lines())
        segments = self.voice([(line.start + 1.5, line.text) for line in lyrics.lines])

        windows = build_line_windows(lyrics, segments)

        assert windows is not None
        for window, expected in zip(windows, [11.5, 15.5, 19.5, 23.5]):
            self.assertAlmostEqual(window[0], expected, places=2)

    def test_a_single_provider_line_off_the_voice_is_moved(self):
        lyrics = Lyrics(lines=self.lines())
        sung = [10.0, 14.6, 18.0, 22.0]
        segments = self.voice([(start, line.text) for start, line in zip(sung, lyrics.lines)])

        windows = build_line_windows(lyrics, segments)

        assert windows is not None
        for window, expected in zip(windows, sung):
            self.assertAlmostEqual(window[0], expected, places=2)

    def test_a_chorus_sung_again_later_does_not_move_the_song(self):
        # The vocals repeat a chorus the provider lists fewer times: its later
        # repetitions must not be taken as where the earlier lines are sung
        chorus = LyricLine("me puse las gucci", start=10.0)
        lyrics = Lyrics(lines=[
            chorus,
            LyricLine("sigo volando de ciudad", start=14.0),
            LyricLine("me puse las gucci", start=18.0),
            LyricLine("con cara de que nada", start=22.0),
            LyricLine("falta calma por eso", start=26.0),
        ])
        # The transcription misheard the first time through; the repetition a
        # minute later is heard clearly
        sung = [(10.0, "me puse las gucci"), (14.0, "sigue bolando the city"),
                (18.0, "mi pusa la guchi"), (22.0, "con carro the cuenada"),
                (26.0, "falta calma por eso")]
        sung += [(60.0, "me puse las gucci"), (64.0, "sigo volando de ciudad"),
                 (68.0, "me puse las gucci"), (72.0, "con cara de que nada")]

        windows = build_line_windows(lyrics, self.voice(sung))

        assert windows is not None
        for window, expected in zip(windows, [10.0, 14.0, 18.0, 22.0, 26.0]):
            self.assertAlmostEqual(window[0], expected, places=2)

    def test_a_provider_line_the_voice_does_not_confirm_keeps_its_time(self):
        lyrics = Lyrics(lines=self.lines())
        # The second line is not in the transcription at all
        segments = self.voice([(10.0, lyrics.lines[0].text), (18.0, lyrics.lines[2].text),
                               (22.0, lyrics.lines[3].text)])

        windows = build_line_windows(lyrics, segments)

        assert windows is not None
        self.assertAlmostEqual(windows[1][0], 14.0)

    def test_matches_unsynced_lines_to_transcription(self):
        lyrics = Lyrics(lines=[
            LyricLine("hola mundo"),
            LyricLine("segunda frase"),
            LyricLine("esto no se canta"),
        ])
        segments = [
            {
                "text": "hola mundo",
                "start": 1.0,
                "end": 2.0,
                "words": [
                    {"word": "hola", "start": 1.0, "end": 1.4},
                    {"word": "mundo", "start": 1.5, "end": 2.0},
                ],
            },
            {
                "text": "segunda frase",
                "start": 3.0,
                "end": 4.0,
                "words": [
                    {"word": "segunda", "start": 3.0, "end": 3.5},
                    {"word": "frase", "start": 3.6, "end": 4.0},
                ],
            },
        ]

        windows = build_line_windows(lyrics, segments)

        assert windows is not None
        self.assertEqual(len(windows), 2)
        self.assertAlmostEqual(windows[0][0], 1.0)
        self.assertGreaterEqual(windows[1][1], 4.0)


if __name__ == "__main__":
    unittest.main()
