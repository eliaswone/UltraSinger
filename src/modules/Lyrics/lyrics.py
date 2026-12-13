"""Read original lyrics from LRCLIB, media tags or Lyrics.ovh.

The pipeline historically used the Whisper transcription as the lyric text, which
produces misheard words. Fetching the real lyrics and aligning them to the vocal
track removes that class of errors. This module only resolves *what* is sung and,
when the provider has them, coarse line/word timings; the alignment to the audio
happens in ``lyrics_aligner``.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

import Levenshtein

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, red_highlighted

LRCLIB_BASE = "https://lrclib.net"
USER_AGENT = "UltraSinger (https://github.com/rakuri255/UltraSinger)"
HTTP_TIMEOUT_SECONDS = 15
# Provider timings come from a specific master; a different edit can easily be 10s off
MAX_DURATION_DIFFERENCE_SECONDS = 8

# [00:12.34] / [00:12:340] / [00:12] line timestamps of the LRC format
LRC_TIMESTAMP = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]")
SECTION_MARKER = re.compile(r"^\s*[\[(].*[\])]\s*$")
INLINE_ANNOTATION = re.compile(r"\s*[\[(](?:x\d+|\d+x|bis|repeat)[\])]\s*", re.IGNORECASE)

# Download sites and video suffixes that end up in the tags of user files:
# "X2Download.com - Morad - Pelele (Letra/Lyrics)" must be searched as "Morad - Pelele"
_DOWNLOAD_SITE = re.compile(r"\b(?:[\w-]+\.)+(?:com|net|org|co|me|tv|cc|io|ly|to)\b[\s\-–—|]*",
                            re.IGNORECASE)
_NOISE_BRACKETS = re.compile(
    r"[\[({][^\[\](){}]*\b(?:official|oficial|video|vídeo|audio|lyric|lyrics|letra|hd|hq|4k|8k|mv|"
    r"clip|remaster(?:ed)?|visualizer|clean|explicit|prod\.?|full\s*song)\b[^\[\](){}]*[\])}]",
    re.IGNORECASE)
_EDGE_SEPARATORS = re.compile(r"^[\s\-–—|.]+|[\s\-–—|.]+$")
_TRAILING_QUALITY = re.compile(r"[\s\-–—|]+(?:HD|HQ|4K|8K|MV)$")
_TRAILING_PHRASE = re.compile(
    r"[\s\-–—|]+(?:official\s+(?:video|audio|music\s+video)|video\s+oficial|audio\s+oficial)$",
    re.IGNORECASE)


def clean_metadata_field(text: str) -> str:
    """Remove download sites and video suffixes from a tag value"""

    if not text:
        return ""

    cleaned = _DOWNLOAD_SITE.sub(" ", text)
    cleaned = _NOISE_BRACKETS.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    previous = None
    while cleaned != previous:
        previous = cleaned
        cleaned = _TRAILING_QUALITY.sub("", cleaned)
        cleaned = _TRAILING_PHRASE.sub("", cleaned).strip()
    return _EDGE_SEPARATORS.sub("", cleaned)


def strip_artist_prefix(artist: str, title: str) -> str:
    """'Morad - Pelele' tagged with artist 'Morad' is just 'Pelele'"""

    names = [part.strip() for part in re.split(r"[,;&/]|\bfeat\.?\b|\bft\.?\b", artist) if part.strip()]
    for name in names:
        for separator in (" - ", " – ", " — ", " | "):
            prefix = name + separator
            if title.lower().startswith(prefix.lower()):
                return title[len(prefix):].strip()
    return title


def resolve_tag_metadata(tag_artist: str, tag_title: str, file_name: str) -> tuple[str, str]:
    """Turn the raw tags of a file into a searchable (artist, title) pair.

    Downloaded files often carry the site name in the title and no artist at all
    ("X2Download.com - Morad - Pelele (Letra/Lyrics)"), which makes the lyrics
    search fail. The file name is used as a hint to split a title that holds both.
    """

    artist = clean_metadata_field(tag_artist)
    title = strip_artist_prefix(artist, clean_metadata_field(tag_title))

    if title and not artist:
        left, separator, right = title.partition(" - ")
        # Both halves must appear in the file name; a real title such as
        # "Video Games - Remastered 2011" does not carry its second half there
        if (separator and left.strip().lower() in file_name.lower()
                and right.strip().lower() in file_name.lower()):
            artist, title = left.strip(), right.strip()

    return artist, title


@dataclass
class LyricWord:
    """A word of a lyric line with an optional provider timestamp"""
    text: str
    start: Optional[float] = None


@dataclass
class LyricLine:
    """A line of lyrics, optionally with coarse timings from the provider"""
    text: str
    start: Optional[float] = None
    end: Optional[float] = None
    words: list[LyricWord] = field(default_factory=list)


@dataclass
class Lyrics:
    """Lyrics of a song"""
    lines: list[LyricLine]
    source: str = "lrclib"
    word_synced: bool = False
    track_name: str = ""
    artist_name: str = ""
    language: Optional[str] = None

    def has_timings(self) -> bool:
        return all(line.start is not None for line in self.lines)


def lyrics_from_tags(tags: dict[str, str]) -> Optional[Lyrics]:
    """FFprobe may append a language code to ID3 USLT, e.g. lyrics-eng."""
    for key, text in tags.items():
        if key.lower().split("-")[0] not in {"lyrics", "unsyncedlyrics", "uslt", "©lyr"}:
            continue
        lines = parse_lrc(text) or parse_plain_lyrics(text)
        if lines:
            return Lyrics(lines=lines, source="embedded")
    return None


def lyrics_ovh(artist: str, title: str) -> Optional[Lyrics]:
    """Lyrics.ovh supplies plain text only. A miss must not block transcription."""
    artist = clean_metadata_field(artist)
    title = strip_artist_prefix(artist, clean_metadata_field(title))
    if not artist or not title or artist == "Unknown Artist":
        return None
    track = "/".join(urllib.parse.quote(value, safe="") for value in (artist, title))
    request = urllib.request.Request(f"https://api.lyrics.ovh/v1/{track}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=6) as response:
            payload = json.loads(response.read(1024 * 1024))
    except (OSError, ValueError):
        return None
    text = payload.get("lyrics") if isinstance(payload, dict) else None
    if not isinstance(text, str):
        return None
    # Some responses include a provider header before the actual words.
    text = re.sub(r"^Paroles de la chanson [^\n]+ par [^\n]+\n", "", text, flags=re.IGNORECASE)
    lines = parse_plain_lyrics(text)
    if lines:
        return Lyrics(lines=lines, source="lyrics.ovh", track_name=title, artist_name=artist)
    return None


def fetch_lyrics(
        artist: str,
        title: str,
        duration: Optional[float] = None,
        album: Optional[str] = None,
        language: Optional[str] = None,
) -> Optional[Lyrics]:
    """Fetch the original lyrics of a song from LRCLIB.

    Returns None when the track is unknown or has no lyrics. Network errors are
    reported and treated as "no lyrics", so the caller can fall back to the
    transcription. ``language`` (ISO code) prefers a version in that language: the
    same song often has a translation (La Vie en rose has French and English lyrics).
    """

    if not artist or not title:
        return None

    record = _find_record(artist, title, duration, album, language)
    if record is None:
        print(f"{ULTRASINGER_HEAD} No lyrics found on LRCLIB for "
              f"{blue_highlighted(f'{artist} - {title}')}")
        return None

    if record.get("instrumental"):
        print(f"{ULTRASINGER_HEAD} LRCLIB marks this track as instrumental")
        return None

    lines = _lines_from_record(record)
    if not lines:
        return None

    # Timings of another master (radio edit, live version, ...) do not fit this audio.
    # The text is still the right one, so keep it but let the aligner place every line.
    record_duration = record.get("duration")
    timings_usable = True
    if duration is not None and isinstance(record_duration, (int, float)):
        if abs(float(record_duration) - duration) > MAX_DURATION_DIFFERENCE_SECONDS:
            timings_usable = False
            for line in lines:
                line.start = None
                line.end = None
                line.words = []
            print(f"{ULTRASINGER_HEAD} LRCLIB record is {abs(float(record_duration) - duration):.0f}s "
                  f"longer/shorter than this audio; its timings are ignored")

    lyrics = Lyrics(
        lines=lines,
        source="lrclib",
        word_synced=bool(record.get("hasWordSync")) and timings_usable,
        track_name=str(record.get("trackName") or ""),
        artist_name=str(record.get("artistName") or ""),
        language=_lyricsfile_language(record),
    )
    timing = "word sync" if lyrics.word_synced else ("line sync" if lyrics.has_timings() else "no timing")
    print(f"{ULTRASINGER_HEAD} Using original lyrics from LRCLIB "
          f"({blue_highlighted(str(record.get('trackName')))} by {record.get('artistName')}, "
          f"{len(lines)} lines, {timing})")
    return lyrics


def _find_record(artist: str, title: str, duration: Optional[float], album: Optional[str],
                 language: Optional[str] = None) -> Optional[dict]:
    # Tags of downloaded files carry the site name and video suffixes
    artist = clean_metadata_field(artist)
    title = clean_metadata_field(title)
    title = strip_artist_prefix(artist, title)
    if not artist or not title:
        return None

    params = {"artist_name": artist, "track_name": title}
    if album:
        params["album_name"] = album
    if duration is not None:
        params["duration"] = str(int(round(duration)))

    record = _request("/api/get", params)
    if isinstance(record, dict) and record.get("trackName"):
        return record

    # /api/get requires the duration to match within a few seconds; a search is
    # more forgiving and lets us pick the closest duration ourselves.
    results = _request("/api/search", {"q": f"{artist} {title}"})
    if isinstance(results, list) and results:
        best = _best_candidate(results, artist, title, duration, language)
        if best is not None:
            return best

    # Tags often contain every performer ("EDITH PIAF, M. David, Louiguy, ..."),
    # which no record matches. Fall back to a search by title only.
    results = _request("/api/search", {"q": title})
    if isinstance(results, list) and results:
        return _best_candidate(results, artist, title, duration, language)

    return None


def _best_candidate(results: list[dict], artist: str, title: str, duration: Optional[float],
                    language: Optional[str] = None) -> Optional[dict]:
    wanted_title = _normalize(title)
    artist_tokens = [
        _normalize(part) for part in re.split(r"[,;&/]|feat\.?|ft\.?|with", artist)
        if _normalize(part)
    ]

    best = None
    best_score = 0.0
    for record in results:
        if not isinstance(record, dict) or record.get("instrumental"):
            continue
        if not (record.get("plainLyrics") or record.get("syncedLyrics") or record.get("lyricsfile")):
            continue

        title_similarity = Levenshtein.ratio(wanted_title, _normalize(str(record.get("trackName") or "")))
        artist_name = _normalize(str(record.get("artistName") or ""))
        artist_similarity = max(
            (Levenshtein.ratio(token, artist_name) for token in artist_tokens),
            default=0.0,
        )

        # The title identifies the song; the artist separates versions
        score = 0.6 * title_similarity + 0.25 * artist_similarity

        duration_penalty = 0.0
        if duration is not None and record.get("duration"):
            difference = abs(float(record["duration"]) - duration)
            # Same song and artist: a different running time is usually a different
            # master (vinyl transfer with lead-in, radio edit), not a wrong song
            if title_similarity >= 0.9 and artist_similarity >= 0.8:
                duration_penalty = min(difference / 60.0, 0.15)
            else:
                duration_penalty = min(difference / 10.0, 0.5)
        score -= duration_penalty

        # Same song in another language (a translation) is a different lyric
        if language:
            record_language = _lyricsfile_language(record)
            if record_language:
                score += 0.2 if record_language == language else -0.25

        if score > best_score:
            best_score = score
            best = record

    # A weak match is worse than no lyrics: it would align the wrong text
    if best_score < 0.5:
        return None
    return best


def _request(path: str, params: dict) -> Optional[object]:
    url = f"{LRCLIB_BASE}{path}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
                body = response.read().decode("utf-8", errors="replace")
            return json.loads(body)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code == 429 and attempt == 0:
                retry_after = error.headers.get("Retry-After") if error.headers else None
                time.sleep(float(retry_after) if retry_after else 2.0)
                continue
            print(f"{ULTRASINGER_HEAD} {red_highlighted('LRCLIB request failed:')} HTTP {error.code}")
            return None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            print(f"{ULTRASINGER_HEAD} {red_highlighted('LRCLIB request failed:')} {error}")
            return None

    return None


def _lines_from_record(record: dict) -> list[LyricLine]:
    """Prefer word timings, then line timings, then plain text"""

    if record.get("hasWordSync") and record.get("lyricsfile"):
        lines = _parse_lyricsfile(str(record["lyricsfile"]))
        if lines:
            return lines

    if record.get("syncedLyrics"):
        lines = parse_lrc(str(record["syncedLyrics"]))
        if lines:
            return lines

    if record.get("plainLyrics"):
        return parse_plain_lyrics(str(record["plainLyrics"]))

    return []


def _parse_lyricsfile(content: str) -> list[LyricLine]:
    document = _load_lyricsfile(content)
    if document is None:
        return []

    lines = []
    for raw_line in document.get("lines") or []:
        if not isinstance(raw_line, dict):
            continue
        text = str(raw_line.get("text") or "").strip()
        if not _is_usable_line(text):
            continue

        words = []
        for raw_word in raw_line.get("words") or []:
            if not isinstance(raw_word, dict):
                continue
            word_text = str(raw_word.get("text") or "").strip()
            if not word_text:
                continue
            start_ms = raw_word.get("start_ms")
            words.append(LyricWord(word_text, start_ms / 1000.0 if isinstance(start_ms, (int, float)) else None))

        start_ms = raw_line.get("start_ms")
        end_ms = raw_line.get("end_ms")
        lines.append(LyricLine(
            text=text,
            start=start_ms / 1000.0 if isinstance(start_ms, (int, float)) else None,
            end=end_ms / 1000.0 if isinstance(end_ms, (int, float)) else None,
            words=words,
        ))

    return lines


def _load_lyricsfile(content: str) -> Optional[dict]:
    try:
        import yaml
    except ImportError:  # pragma: no cover - yaml is a transitive dependency today
        return None

    try:
        document = yaml.safe_load(content)
    except yaml.YAMLError:
        return None

    return document if isinstance(document, dict) else None


def _lyricsfile_language(record: dict) -> Optional[str]:
    """Language declared in the LRCLIB lyricsfile metadata, if any"""

    if not record.get("lyricsfile"):
        return None

    document = _load_lyricsfile(str(record["lyricsfile"]))
    if document is None:
        return None

    language = (document.get("metadata") or {}).get("language")
    if isinstance(language, str) and language.strip():
        return language.strip()
    return None


def parse_lrc(content: str) -> list[LyricLine]:
    """Parse LRC formatted lyrics into lines with start times"""
    entries: list[tuple[float, str]] = []

    for raw_line in content.splitlines():
        stamps = list(LRC_TIMESTAMP.finditer(raw_line))
        if not stamps:
            continue
        text = LRC_TIMESTAMP.sub("", raw_line).strip()
        if not _is_usable_line(text):
            continue
        for stamp in stamps:
            minutes = int(stamp.group(1))
            seconds = int(stamp.group(2))
            fraction = stamp.group(3) or "0"
            milliseconds = int(fraction.ljust(3, "0")[:3])
            entries.append((minutes * 60 + seconds + milliseconds / 1000.0, text))

    entries.sort(key=lambda entry: entry[0])

    lines: list[LyricLine] = []
    for index, (start, text) in enumerate(entries):
        end = entries[index + 1][0] if index + 1 < len(entries) else None
        lines.append(LyricLine(text=text, start=start, end=end))

    return lines


def parse_plain_lyrics(content: str) -> list[LyricLine]:
    lines = []
    for raw_line in content.splitlines():
        text = INLINE_ANNOTATION.sub(" ", raw_line).strip()
        if _is_usable_line(text):
            lines.append(LyricLine(text=text))
    return lines


def _is_usable_line(text: str) -> bool:
    if not text or SECTION_MARKER.match(text):
        return False
    # A line needs letters to be sung; "♪", "..." or "(x2)" alone is not a line
    return any(character.isalpha() for character in text)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(character for character in decomposed if not unicodedata.combining(character))
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()
