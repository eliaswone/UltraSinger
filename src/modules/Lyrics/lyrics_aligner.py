"""Align known lyrics to the vocal track with the WhisperX wav2vec2 aligner.

Whisper is good at *transcribing* but it is not a lyric source: it mishears words,
especially in singing. The usual karaoke approach is the opposite: take the real
lyrics and force-align them to the audio, so the timings follow the recording but
the text is the original one.

``whisperx.align`` accepts segments with a known text and a time window and returns
word-level timings inside that window. The window comes from the lyric provider
(LRC line timings) when available, otherwise from the Whisper segments.
"""

from __future__ import annotations

import difflib
import unicodedata
from typing import Optional

import whisperx
from whisperx.audio import SAMPLE_RATE

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, red_highlighted
from modules.Lyrics.lyrics import LyricLine, Lyrics
from modules.Speech_Recognition.TranscribedData import TranscribedData

# A window shorter than this cannot contain a word; a window longer than this is
# usually a provider error (instrumental gap counted as part of the line)
MIN_WINDOW_SECONDS = 0.25
MAX_WINDOW_SECONDS = 30.0
# Resolution of the vocal activity check
VOICE_FRAME_SECONDS = 0.05


def align_lyrics_to_audio(
        lyrics: Lyrics,
        audio_path: str,
        language: str,
        device: str,
        alignment_model: Optional[str] = None,
        fallback_segments: Optional[list[dict]] = None,
) -> Optional[list[TranscribedData]]:
    """Return word level TranscribedData for the given lyrics.

    ``fallback_segments`` are the Whisper segments of the same audio; they are used
    to place lines that have no timings from the provider. Returns None when the
    lyrics cannot be aligned, so the caller keeps the transcription.
    """

    print(f"{ULTRASINGER_HEAD} Aligning original lyrics to the vocals "
          f"({len(lyrics.lines)} lines, language {blue_highlighted(language)})")

    try:
        audio = whisperx.load_audio(audio_path)
    except Exception as error:  # noqa: BLE001 - alignment is optional, never fatal
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Could not load the audio for alignment:')} {error}")
        return None

    windows = build_line_windows(lyrics, fallback_segments, voiced_mask=_voiced_mask(audio))
    if not windows:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('No usable line timings to align the lyrics')}")
        return None

    try:
        model_a, metadata = whisperx.load_align_model(
            language_code=language, device=device, model_name=alignment_model
        )
    except Exception as error:  # noqa: BLE001 - alignment is optional, never fatal
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Could not load the alignment model:')} {error}")
        return None

    segments = [
        {"text": line.text, "start": start, "end": end}
        for line, (start, end) in zip(lyrics.lines, windows)
    ]

    try:
        aligned = whisperx.align(
            segments,
            model_a,
            metadata,
            audio,
            device,
            interpolate_method="nearest",
            return_char_alignments=False,
        )
    except Exception as error:  # noqa: BLE001
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Lyrics alignment failed:')} {error}")
        return None

    return _to_transcribed_data(aligned)


def build_line_windows(
        lyrics: Lyrics,
        fallback_segments: Optional[list[dict]] = None,
        voiced_mask=None,
        frame_seconds: float = VOICE_FRAME_SECONDS,
) -> Optional[list[tuple[float, float]]]:
    """Build the (start, end) window of every line, or None if it cannot be done"""

    lines = lyrics.lines

    if any(line.start is not None for line in lines):
        windows = _windows_from_lines(lines)
    elif fallback_segments:
        windows = _windows_from_transcription(lines, fallback_segments)
    else:
        windows = None

    if not windows:
        return None

    windows = _extend_windows_to_next_line(windows)
    windows = _ensure_minimum_duration(windows, lines)

    if voiced_mask is not None:
        windows = [_clamp_to_voiced(window, voiced_mask, frame_seconds) for window in windows]

    # Lines without a window are dropped together with their lyric line
    kept_lines = [line for line, window in zip(lines, windows) if window is not None]
    kept_windows = [window for window in windows if window is not None]
    if not kept_lines:
        return None

    lyrics.lines = kept_lines
    kept_windows = _sanitize_windows(kept_windows)
    if not kept_windows:
        return None
    return kept_windows


def _extend_windows_to_next_line(
        windows: list[Optional[tuple[float, float]]],
        max_extension_seconds: float = 4.0,
) -> list[Optional[tuple[float, float]]]:
    """Let every line use the time until the next line starts.

    Provider line ends are often the start of the next line minus nothing, and the
    last word gets squeezed. A real instrumental break (longer than
    ``max_extension_seconds``) is respected.
    """

    extended = list(windows)

    for index in range(len(extended) - 1):
        window = extended[index]
        next_window = extended[index + 1]

        if window is None or next_window is None:
            continue

        start, end = window
        next_start = next_window[0]

        if start < next_start <= end + max_extension_seconds:
            extended[index] = (start, max(end, next_start - 0.05))

    return extended


def _ensure_minimum_duration(
        windows: list[Optional[tuple[float, float]]],
        lines: list[LyricLine],
) -> list[Optional[tuple[float, float]]]:
    """A line cannot be sung faster than its syllables allow.

    Transcription windows can cut the end of a phrase when the last word was not
    recognised. Overlapping the next window is fine, the aligner trims it later.
    """

    adjusted = list(windows)

    for index, window in enumerate(adjusted):
        if window is None or index >= len(lines):
            continue
        start, end = window
        expected = _estimate_line_seconds(lines[index].text) * 0.9
        if end - start < expected:
            adjusted[index] = (start, start + expected)

    return adjusted


def _voiced_mask(audio, frame_seconds: float = VOICE_FRAME_SECONDS, threshold: float = 1e-4):
    """Frames of the vocal track that actually contain sound.

    The threshold is relative to the loud parts of the song: a quiet vinyl transfer
    still has surface noise and instrument bleed in the vocal stem, and an absolute
    threshold would mark the whole intro as singing.
    """

    import numpy as np

    frame = max(1, int(SAMPLE_RATE * frame_seconds))
    usable = len(audio) - len(audio) % frame
    if usable == 0:
        return np.zeros(0, dtype=bool)

    frames = audio[:usable].reshape(-1, frame)
    rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
    relative_threshold = float(np.percentile(rms, 95)) * 0.25
    mask = rms > max(threshold, relative_threshold)

    # Fill single frame holes (consonants) so words are not cut in the middle
    for index in range(1, len(mask) - 1):
        if not mask[index] and mask[index - 1] and mask[index + 1]:
            mask[index] = True

    return mask


def _clamp_to_voiced(
        window: Optional[tuple[float, float]],
        voiced_mask,
        frame_seconds: float,
) -> Optional[tuple[float, float]]:
    if window is None or len(voiced_mask) == 0:
        return window

    start, end = window
    first_frame = max(0, int(start / frame_seconds))
    last_frame = min(len(voiced_mask), int(end / frame_seconds))

    if last_frame <= first_frame:
        return None

    voiced = voiced_mask[first_frame:last_frame]
    indexes = voiced.nonzero()[0]
    if len(indexes) == 0:
        # Nothing to clamp to: keep the provider window instead of losing the line
        return window

    clamped_start = (first_frame + int(indexes[0])) * frame_seconds
    clamped_end = (first_frame + int(indexes[-1]) + 1) * frame_seconds
    return clamped_start, clamped_end


def _windows_from_lines(lines: list[LyricLine]) -> list[Optional[tuple[float, float]]]:
    windows: list[Optional[tuple[float, float]]] = []
    last_end = 0.0

    for index, line in enumerate(lines):
        if line.start is None:
            windows.append(None)
            continue

        start = max(line.start, last_end)
        end = line.end

        if end is None and line.words and line.words[-1].start is not None:
            end = line.words[-1].start + 1.0
        if end is None:
            end = start + min(10.0, 0.35 * len(line.text) + 1.0)

        end = min(end, start + MAX_WINDOW_SECONDS)
        windows.append((start, end))
        last_end = end

    return windows


def _windows_from_transcription(
        lines: list[LyricLine],
        segments: list[dict],
) -> Optional[list[Optional[tuple[float, float]]]]:
    """Match unsynchronised lyric lines to Whisper segments by text similarity"""

    asr_words: list[tuple[float, float, str]] = []
    for segment in segments:
        for word in segment.get("words") or []:
            start = word.get("start")
            end = word.get("end")
            text = word.get("word") or ""
            if start is None or end is None or not text.strip():
                continue
            asr_words.append((float(start), float(end), _normalize(text)))

    if not asr_words:
        return None

    line_words: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        for word in line.text.split():
            normalized = _normalize(word)
            if normalized:
                line_words.append((index, normalized))

    if not line_words:
        return None

    asr_tokens = [word[2] for word in asr_words]
    lyric_tokens = [word[1] for word in line_words]

    matcher = difflib.SequenceMatcher(None, asr_tokens, lyric_tokens, autojunk=False)
    matches: dict[int, tuple[float, float]] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            matches[block.b + offset] = (asr_words[block.a + offset][0], asr_words[block.a + offset][1])

    # Coverage per line: a line that shares almost no words with the audio is very
    # likely a repeat the recording does not contain (or a provider mistake)
    line_tokens: dict[int, list[int]] = {}
    for token_index, (line_index, _) in enumerate(line_words):
        line_tokens.setdefault(line_index, []).append(token_index)

    windows: list[Optional[tuple[float, float]]] = []
    last_end = 0.0

    for line_index in range(len(lines)):
        token_indexes = line_tokens.get(line_index) or []
        matched = [matches[index] for index in token_indexes if index in matches]

        if not matched or len(matched) < max(1, len(token_indexes) // 2):
            windows.append(None)
            continue

        start = min(time[0] for time in matched)
        end = max(time[1] for time in matched)

        # Whisper stretches the first word of a segment over the silence in front of
        # it (a 20s held "Dos" over an instrumental intro). The last word is reliable,
        # so rebuild the window from there using the expected singing time.
        expected = _estimate_line_seconds(lines[line_index].text)
        if end - start > 1.5 * expected:
            start = max(start, end - 1.25 * expected)

        start = max(start, last_end)
        end = max(end, start + MIN_WINDOW_SECONDS)
        windows.append((start, end))
        last_end = end

    return windows


def _estimate_line_seconds(text: str) -> float:
    """Rough singing time of a line, based on its syllables.

    Used only to detect impossible provider/transcription windows, not to place words.
    """

    syllables = 0
    for word in text.split():
        normalized = _normalize(word)
        groups = 0
        previous_was_vowel = False
        for character in normalized:
            is_vowel = character in "aeiouy"
            if is_vowel and not previous_was_vowel:
                groups += 1
            previous_was_vowel = is_vowel
        syllables += max(1, groups)

    return max(0.8, syllables * 0.33)


def _sanitize_windows(windows: list[tuple[float, float]]) -> Optional[list[tuple[float, float]]]:
    sanitized = []

    for start, end in windows:
        if end - start < MIN_WINDOW_SECONDS:
            # Too small to align; give it a minimum and let the aligner interpolate
            end = start + MIN_WINDOW_SECONDS
        if end - start > MAX_WINDOW_SECONDS:
            end = start + MAX_WINDOW_SECONDS
        sanitized.append((start, end))

    return sanitized or None


def _to_transcribed_data(aligned: dict) -> Optional[list[TranscribedData]]:
    transcribed_data: list[TranscribedData] = []

    for line_index, segment in enumerate(aligned.get("segments") or []):
        for word in segment.get("words") or []:
            text = str(word.get("word") or "").strip()
            start = word.get("start")
            end = word.get("end")

            if not text or start is None or end is None:
                continue

            data = TranscribedData(
                confidence=float(word.get("score") or 0.0),
                word=text + " ",
                start=float(start),
                end=float(end),
                line_id=line_index,
            )
            if data.end <= data.start:
                data.end = data.start + 0.05
            transcribed_data.append(data)

    if not transcribed_data:
        return None

    # Overlapping windows can produce a word that starts before the previous one
    for index in range(1, len(transcribed_data)):
        if transcribed_data[index].start < transcribed_data[index - 1].end:
            transcribed_data[index].start = transcribed_data[index - 1].end
            if transcribed_data[index].end <= transcribed_data[index].start:
                transcribed_data[index].end = transcribed_data[index].start + 0.05

    return transcribed_data


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(character for character in decomposed if not unicodedata.combining(character))
    return "".join(character for character in ascii_text if character.isalnum())
