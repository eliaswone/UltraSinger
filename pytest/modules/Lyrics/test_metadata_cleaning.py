"""Tests for cleaning the noisy metadata of downloaded files."""

import unittest

from modules.Lyrics.lyrics import clean_metadata_field, resolve_tag_metadata, strip_artist_prefix


class TestCleanMetadataField(unittest.TestCase):
    def test_removes_download_site(self):
        self.assertEqual(
            clean_metadata_field("X2Download.com - Morad - Pelele (Letra/Lyrics)"),
            "Morad - Pelele",
        )

    def test_removes_video_suffix(self):
        self.assertEqual(clean_metadata_field("Someone Like You (Official Music Video)"),
                         "Someone Like You")
        self.assertEqual(clean_metadata_field("Duki - Goteo (Video Oficial)"), "Duki - Goteo")

    def test_removes_trailing_quality(self):
        self.assertEqual(clean_metadata_field("Waka Waka [Official Video] HD"), "Waka Waka")

    def test_keeps_real_titles(self):
        self.assertEqual(clean_metadata_field("La Camisa Negra"), "La Camisa Negra")
        self.assertEqual(clean_metadata_field("Come Clean"), "Come Clean")
        self.assertEqual(clean_metadata_field("Video Games"), "Video Games")

    def test_empty(self):
        self.assertEqual(clean_metadata_field(""), "")


class TestStripArtistPrefix(unittest.TestCase):
    def test_strips_artist(self):
        self.assertEqual(strip_artist_prefix("Morad", "Morad - Pelele"), "Pelele")

    def test_strips_first_artist_of_a_list(self):
        self.assertEqual(strip_artist_prefix("EDITH PIAF, M. David", "EDITH PIAF - La Vie en Rose"),
                         "La Vie en Rose")

    def test_keeps_title_without_prefix(self):
        self.assertEqual(strip_artist_prefix("Morad", "Pelele"), "Pelele")
        self.assertEqual(strip_artist_prefix("", "Pelele"), "Pelele")


class TestResolveTagMetadata(unittest.TestCase):
    def test_title_only_tag_with_site_and_video_suffix(self):
        artist, title = resolve_tag_metadata(
            "", "X2Download.com - Morad - Pelele (Letra/Lyrics)", "Morad - Pelele")
        self.assertEqual((artist, title), ("Morad", "Pelele"))

    def test_artist_tag_and_clean_title(self):
        artist, title = resolve_tag_metadata("Morad", "Pelele (Audio Oficial)", "Morad - Pelele")
        self.assertEqual((artist, title), ("Morad", "Pelele"))

    def test_title_with_dash_is_not_split_without_artist_hint(self):
        artist, title = resolve_tag_metadata("", "Video Games - Remastered 2011", "Video Games")
        self.assertEqual((artist, title), ("", "Video Games - Remastered 2011"))

    def test_clean_tags_are_kept(self):
        artist, title = resolve_tag_metadata("Juanes", "La Camisa Negra", "Juanes - La Camisa Negra")
        self.assertEqual((artist, title), ("Juanes", "La Camisa Negra"))


if __name__ == "__main__":
    unittest.main()
