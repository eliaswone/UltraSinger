"""Correct the words of a transcription with the original lyrics.

When the forced alignment cannot be used (no timings and no usable transcription
segments, or a line the aligner could not fit) the transcription still has the right
*timing* but the wrong *text*. This module keeps the timings and replaces the words
that sound like a word of the lyrics, using a phonetic key instead of the spelling:
"garbenias" matches "gardenias", "despachada" matches "despechá".
"""

from __future__ import annotations

import unicodedata
from dataclasses import replace

import Levenshtein

from modules.Speech_Recognition.TranscribedData import TranscribedData
from modules.console_colors import ULTRASINGER_HEAD

# Two words are considered the same if their phonetic keys are this similar
MIN_PHONETIC_SIMILARITY = 0.5
# Cost of a word without counterpart in the other sequence
GAP_COST = 0.55

VOWELS = "aeiou"


def correct_transcription_with_lyrics(
        transcribed_data: list[TranscribedData],
        lyrics_texts: list[str],
) -> list[TranscribedData]:
    """Replace the words of the transcription that sound like a lyric word."""

    if not transcribed_data or not lyrics_texts:
        return transcribed_data

    lyrics_words = [word for text in lyrics_texts for word in text.split()]
    lyric_tokens = [(word, _normalize(word)) for word in lyrics_words]
    lyric_tokens = [(word, normalized) for word, normalized in lyric_tokens if normalized]

    if not lyric_tokens:
        return transcribed_data

    asr_tokens = [(index, _normalize(data.word)) for index, data in enumerate(transcribed_data)]
    matches = _align_tokens(asr_tokens, lyric_tokens)

    corrected = [replace(data) for data in transcribed_data]
    corrections = 0

    for asr_index, lyric_index, similarity in matches:
        if similarity < MIN_PHONETIC_SIMILARITY:
            continue

        original = transcribed_data[asr_index].word
        replacement = lyric_tokens[lyric_index][0]
        if _normalize(original) == _normalize(replacement):
            continue

        # Keep the trailing space the pipeline uses as word separator
        if original.endswith(" "):
            replacement += " "
        corrected[asr_index].word = replacement
        corrections += 1

    if corrections:
        print(f"{ULTRASINGER_HEAD} Corrected {corrections} word(s) of the transcription with the original lyrics")

    return corrected


def correct_words_with_line(words: list[TranscribedData], line_text: str) -> list[TranscribedData]:
    """Correct a handful of transcribed words against one line of the lyrics"""

    if not words or not line_text.strip():
        return words

    lyric_tokens = [(word, _normalize(word)) for word in line_text.split()]
    lyric_tokens = [(word, normalized) for word, normalized in lyric_tokens if normalized]
    asr_tokens = [(index, _normalize(data.word)) for index, data in enumerate(words)]

    if not lyric_tokens:
        return words

    corrected = [replace(data) for data in words]
    for asr_index, lyric_index, similarity in _align_tokens(asr_tokens, lyric_tokens):
        if similarity < MIN_PHONETIC_SIMILARITY:
            continue
        original = words[asr_index].word
        replacement = lyric_tokens[lyric_index][0]
        if _normalize(original) == _normalize(replacement):
            continue
        if original.endswith(" "):
            replacement += " "
        corrected[asr_index].word = replacement

    return corrected


def phonetic_key(word: str) -> str:
    """Coarse phonetic key of a word (Spanish oriented, harmless for English)"""

    text = _normalize(word)
    if not text:
        return ""

    result = []
    index = 0
    while index < len(text):
        character = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""
        pair = text[index:index + 2]

        if pair == "ll":
            result.append("i")
            index += 2
            continue
        if pair == "ph":
            result.append("f")
            index += 2
            continue
        if pair == "ch":
            result.append("x")
            index += 2
            continue
        if character in "cq" and following == "u" and index + 2 < len(text) and text[index + 2] in "aeio":
            result.append("k")
            index += 3
            continue
        if character == "h":
            index += 1
            continue
        if character == "q":
            result.append("k")
            index += 1
            continue
        if character == "c":
            result.append("s" if following in "eiy" else "k")
            index += 1
            continue
        if character == "z":
            result.append("s")
            index += 1
            continue
        if character == "g" and following in "ei":
            result.append("j")
            index += 1
            continue
        if character == "x":
            result.append("j")
            index += 1
            continue
        if character in "vw":
            result.append("b")
            index += 1
            continue
        if character == "y":
            result.append("i")
            index += 1
            continue
        result.append(character)
        index += 1

    key = "".join(result)

    # Collapse doubled letters: "perro" and "pero" sound the same for our purpose
    collapsed = []
    for character in key:
        if not collapsed or collapsed[-1] != character:
            collapsed.append(character)
    return "".join(collapsed)


def phonetic_similarity(first: str, second: str) -> float:
    first_key = phonetic_key(first)
    second_key = phonetic_key(second)

    if not first_key or not second_key:
        return 0.0
    if first_key == second_key:
        return 1.0

    return Levenshtein.ratio(first_key, second_key)


def _align_tokens(
        asr_tokens: list[tuple[int, str]],
        lyric_tokens: list[tuple[str, str]],
) -> list[tuple[int, int, float]]:
    """Needleman-Wunsch over the two word sequences, returns (asr, lyric, similarity)"""

    asr_count = len(asr_tokens)
    lyric_count = len(lyric_tokens)

    if asr_count == 0 or lyric_count == 0:
        return []

    asr_keys = [phonetic_key(token[1]) for token in asr_tokens]

    cost = [[0.0] * (lyric_count + 1) for _ in range(asr_count + 1)]
    for i in range(1, asr_count + 1):
        cost[i][0] = i * GAP_COST
    for j in range(1, lyric_count + 1):
        cost[0][j] = j * GAP_COST

    for i in range(1, asr_count + 1):
        asr_key = asr_keys[i - 1]
        row = cost[i]
        previous_row = cost[i - 1]
        for j in range(1, lyric_count + 1):
            lyric_key = phonetic_key(lyric_tokens[j - 1][1])
            substitution = 1.0 - (Levenshtein.ratio(asr_key, lyric_key) if asr_key and lyric_key else 0.0)
            row[j] = min(
                previous_row[j - 1] + substitution,
                previous_row[j] + GAP_COST,
                row[j - 1] + GAP_COST,
            )

    matches: list[tuple[int, int, float]] = []
    i, j = asr_count, lyric_count

    while i > 0 and j > 0:
        lyric_key = phonetic_key(lyric_tokens[j - 1][1])
        similarity = Levenshtein.ratio(asr_keys[i - 1], lyric_key) if asr_keys[i - 1] and lyric_key else 0.0
        substitution = 1.0 - similarity

        if cost[i][j] == cost[i - 1][j - 1] + substitution:
            matches.append((asr_tokens[i - 1][0], j - 1, similarity))
            i -= 1
            j -= 1
        elif cost[i][j] == cost[i - 1][j] + GAP_COST:
            i -= 1
        else:
            j -= 1

    matches.reverse()
    return matches


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text).lower())
    ascii_text = "".join(character for character in decomposed if not unicodedata.combining(character))
    return "".join(character for character in ascii_text if character.isalnum())
