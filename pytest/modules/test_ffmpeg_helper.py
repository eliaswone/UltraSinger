"""Tests for ffmpeg_helper.py"""

import os
import shutil
import subprocess
import tempfile
import unittest

from modules.ffmpeg_helper import is_video_file, separate_audio_video

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@unittest.skipIf(not FFMPEG_AVAILABLE, "ffmpeg/ffprobe not available")
class IsVideoFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_audio_with_cover_art_is_not_video(self):
        cover = os.path.join(self.tmp, "cover.png")
        mp3 = os.path.join(self.tmp, "song.mp3")
        _ffmpeg("-f", "lavfi", "-i", "color=c=red:s=64x64:d=1", "-frames:v", "1", cover)
        _ffmpeg(
            "-f", "lavfi", "-i", "sine=d=1", "-i", cover,
            "-map", "0:a", "-map", "1:v", "-c:a", "libmp3lame", "-c:v", "png",
            "-disposition:v", "attached_pic",
            mp3,
        )
        self.assertFalse(is_video_file(mp3))

    def test_audio_without_video_stream_is_not_video(self):
        mp3 = os.path.join(self.tmp, "song.mp3")
        _ffmpeg("-f", "lavfi", "-i", "sine=d=1", "-c:a", "libmp3lame", mp3)
        self.assertFalse(is_video_file(mp3))

    def test_real_video_is_video(self):
        mp4 = os.path.join(self.tmp, "video.mp4")
        _ffmpeg("-f", "lavfi", "-i", "testsrc=d=1:s=64x64", "-f", "lavfi", "-i", "sine=d=1", "-shortest", mp4)
        self.assertTrue(is_video_file(mp4))


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(not FFMPEG_AVAILABLE, "ffmpeg/ffprobe not available")
class SeparateAudioVideoAacTest(unittest.TestCase):
    """AAC must not be copied into a bare .aac (ADTS) file: it has no index, so players
    read an estimated duration that can be seconds short and end the song early."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _probe(self, path, entries):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", entries,
                              "-of", "default=nw=1:nk=1", path],
                             capture_output=True, text=True, check=True).stdout
        return out.strip()

    def test_aac_audio_is_kept_in_m4a_with_real_duration(self):
        video = os.path.join(self.tmp, "clip.mp4")
        _ffmpeg("-f", "lavfi", "-i", "color=c=blue:s=64x64:d=12",
                "-f", "lavfi", "-i", "anoisesrc=d=12:a=0.5",
                "-c:v", "libx264", "-c:a", "aac", "-b:a", "128k", "-shortest", video)

        _, _, audio_ext, _ = separate_audio_video(video, "song", self.tmp)

        self.assertEqual(audio_ext, "m4a")
        audio = os.path.join(self.tmp, "song.m4a")
        self.assertIn("mp4", self._probe(audio, "format=format_name"))
        self.assertEqual(self._probe(audio, "stream=codec_name"), "aac")
        self.assertAlmostEqual(float(self._probe(audio, "format=duration")), 12.0, delta=0.1)
