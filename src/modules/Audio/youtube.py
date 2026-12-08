"""YouTube Downloader"""

import os
import re
import yt_dlp

from modules.os_helper import sanitize_filename, get_unused_song_output_dir
from modules import os_helper
from modules.ProcessData import MediaInfo
from modules.Audio.bpm import get_bpm_from_file
from modules.console_colors import ULTRASINGER_HEAD
from modules.Image.image_helper import save_image
from modules.musicbrainz_client import search_musicbrainz, SongInfo
from modules.ffmpeg_helper import separate_audio_video

# YouTube returns 403 on the media stream for the default (web) client on some
# videos; the android client still serves them, but it lists audio-only formats,
# so it is only an extra source next to the default clients. Retries cover 5xx.
YTDLP_OPTS = {
    "extractor_args": {"youtube": {"player_client": ["default", "android"]}},
    "retries": 5,
    "fragment_retries": 5,
    "socket_timeout": 30,
}

_TITLE_NOISE = re.compile(
    r"[\(\[]?\s*(official\s*(music\s*)?video|video\s*oficial|official\s*audio|"
    r"audio\s*oficial|lyric\s*video|video\s*lyric|visualizer|videoclip|"
    r"music\s*video|con\s*letra|letra|hd|4k)\s*[\)\]]?",
    re.IGNORECASE,
)


def clean_youtube_title(value: str) -> str:
    """Drop the usual YouTube suffixes: 'DUKI - GIVENCHY (Video Oficial)' -> 'GIVENCHY'."""
    if not value:
        return ""
    value = _TITLE_NOISE.sub(" ", value)
    value = re.sub(r"\s*[-–—]\s*$", "", value)
    return re.sub(r"\s+", " ", value).strip(" -–—[]()")


def get_youtube_title(url: str, cookiefile: str = None) -> tuple[str, str]:
    """Get the title of the YouTube video"""

    ydl_opts = {
        **YTDLP_OPTS,
        "cookiefile": cookiefile,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        result = ydl.extract_info(
            url, download=False  # We just want to extract the info
        )

    if result.get("artist") and result.get("track"):
        return clean_youtube_title(result["artist"] or ""), clean_youtube_title(result["track"] or "")
    video_title = result.get("title") or ""
    if "-" in video_title:
        artist, title = video_title.split("-", 1)
        return clean_youtube_title(artist), clean_youtube_title(title)
    return clean_youtube_title(result.get("channel") or ""), clean_youtube_title(video_title)


def __download_youtube_video_with_audio(url: str, clear_filename: str, output_path: str, cookiefile: str = None) -> str:
    """Download video with audio from YouTube and return the file extension"""

    print(f"{ULTRASINGER_HEAD} Downloading Video with Audio")
    ydl_opts = {
        **YTDLP_OPTS,
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best",
        "outtmpl": output_path + "/" + clear_filename + ".%(ext)s",
        "merge_output_format": "mp4",
        "cookiefile": cookiefile,
    }
    __start_download(ydl_opts, url)
    return "mp4"


def __download_youtube_thumbnail(url: str, clear_filename: str, output_path: str, cookiefile: str = None) -> str:
    """Download thumbnail from YouTube"""

    print(f"{ULTRASINGER_HEAD} Downloading thumbnail")
    ydl_opts = {
        **YTDLP_OPTS,
        "skip_download": True,
        "writethumbnail": True,
        "cookiefile": cookiefile,
    }

    thumbnail_url = download_and_convert_thumbnail(ydl_opts, url, clear_filename, output_path)
    return thumbnail_url


def download_and_convert_thumbnail(ydl_opts, url: str, clear_filename: str, output_path: str) -> str:
    """Download and convert thumbnail from YouTube"""

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info_dict = ydl.extract_info(url, download=False)
        thumbnail_url = info_dict.get("thumbnail")
        if thumbnail_url:
            response = ydl.urlopen(thumbnail_url)
            image_data = response.read()
            save_image(image_data, clear_filename, output_path)
            return thumbnail_url
        else:
            return ""




def __start_download(ydl_opts, url: str) -> None:
    """Start the download the ydl_opts"""

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        errors = ydl.download(url)
        if errors:
            raise Exception("Download failed with error: " + str(errors))


def download_from_youtube(input_url: str, output_folder_path: str, cookiefile: str = None,
                          use_musicbrainz: bool = True) -> tuple[str, str, str, MediaInfo]:
    """Download from YouTube"""
    (artist, title) = get_youtube_title(input_url, cookiefile)

    # Get additional data for song
    if use_musicbrainz:
        song_info = search_musicbrainz(title, artist)
    else:
        song_info = SongInfo(title=title, artist=artist or "Unknown Artist")

    basename_without_ext = sanitize_filename(f"{song_info.artist} - {song_info.title}")
    song_output = os.path.join(output_folder_path, basename_without_ext)
    song_output = get_unused_song_output_dir(song_output)
    os_helper.create_folder(song_output)

    print(f"{ULTRASINGER_HEAD} Downloading from YouTube")
    video_ext = __download_youtube_video_with_audio(
        input_url, basename_without_ext, song_output, cookiefile
    )
    video_with_audio_path = os.path.join(song_output, f"{basename_without_ext}.{video_ext}")

    # Separate audio and video
    audio_file_path, final_video_path, audio_ext, video_ext = separate_audio_video(
        video_with_audio_path, basename_without_ext, song_output
    )

    if song_info.cover_url is not None and song_info.cover_image_data is not None:
        cover_url = song_info.cover_url
        save_image(song_info.cover_image_data, basename_without_ext, song_output)
    else:
        cover_url = __download_youtube_thumbnail(
            input_url, basename_without_ext, song_output, cookiefile
        )

    return (
        basename_without_ext,
        song_output,
        audio_file_path,
        MediaInfo(
            artist=song_info.artist,
            title=song_info.title,
            year=song_info.year,
            genre=song_info.genres,
            cover_url=cover_url,
            video_url=input_url,
            audio_extension=audio_ext,
            video_extension=video_ext
        ),
    )
