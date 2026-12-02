"""Tests for the whisper prompt built from the lyrics."""

import unittest
from unittest.mock import patch

from modules.Lyrics.lyrics import Lyrics, LyricLine


class TestLyricsPrompt(unittest.TestCase):
    def test_disabled_by_default(self):
        from UltraSinger import lyrics_prompt

        lyrics = Lyrics(lines=[LyricLine("first line"), LyricLine("second line")])

        self.assertIsNone(lyrics_prompt(lyrics))

    def test_uses_the_first_lines_when_enabled(self):
        import UltraSinger

        lyrics = Lyrics(lines=[LyricLine("first line"), LyricLine("second line")])

        with patch.object(UltraSinger.settings, "lyrics_prompt", True):
            prompt = UltraSinger.lyrics_prompt(lyrics)

        assert prompt is not None
        self.assertTrue(prompt.startswith("first line second line"))

    def test_returns_none_without_lyrics(self):
        import UltraSinger

        with patch.object(UltraSinger.settings, "lyrics_prompt", True):
            self.assertIsNone(UltraSinger.lyrics_prompt(None))


if __name__ == "__main__":
    unittest.main()
