"""Ultrastar writer module"""

import re
from dataclasses import dataclass

import langcodes
from packaging import version

from modules.console_colors import ULTRASINGER_HEAD
from modules.Ultrastar.coverter.ultrastar_converter import (
    real_bpm_to_ultrastar_bpm,
    second_to_beat, )
from modules.Ultrastar.coverter.ultrastar_midi_converter import convert_midi_note_to_ultrastar_note
from modules.Ultrastar.ultrastar_txt import UltrastarTxtValue, UltrastarTxtTag, UltrastarTxtNoteTypeTag, \
    FILE_ENCODING
from modules.Ultrastar.ultrastar_score_calculator import Score
from modules.Midi.MidiSegment import MidiSegment


def note_word(word: str) -> str:
    """Lyric text of a note as the UltraStar format expects it"""

    word = str(word)
    if word.strip() == "~":
        # A held syllable is a continuation note, not a word of its own
        return "~"
    return word


def merge_held_notes(midi_segments: list[MidiSegment], indexes: list[int]) -> list[MidiSegment]:
    """Join the '~' notes with the syllable they hold.

    A held syllable written as several '~' notes makes the players draw one tilde
    per note on screen ("De~~~troit"). When the pitch does not change there is
    nothing to sing differently, so the notes are merged into a single longer one.
    """

    notes: list[MidiSegment] = []
    for index in indexes:
        segment = midi_segments[index]
        word = str(segment.word)

        if word.strip() == "~" and notes and notes[-1].note == segment.note:
            notes[-1] = MidiSegment(
                note=notes[-1].note,
                start=notes[-1].start,
                end=segment.end,
                word=notes[-1].word,
                line_id=notes[-1].line_id,
            )
            continue

        notes.append(MidiSegment(
            note=segment.note,
            start=segment.start,
            end=segment.end,
            word=strip_held_marks(word),
            line_id=segment.line_id,
        ))

    return notes


def strip_held_marks(word: str) -> str:
    """Remove the '~' that marks a held syllable from the visible word"""

    trailing_space = word.endswith(" ")
    visible = word.strip().rstrip("~").rstrip()
    if not visible:
        return "~"
    return visible + " " if trailing_space else visible


def get_multiplier(real_bpm: float) -> int:
    """Calculates the multiplier for the BPM"""

    if real_bpm == 0:
        raise Exception("BPM is 0")

    multiplier = 1
    result = 0
    while result < 400:
        result = real_bpm * multiplier
        multiplier += 1
    return multiplier - 2


def get_language_name(language: str) -> str:
    """Creates the language name from the language code"""

    return langcodes.Language.make(language=language).display_name()


def create_ultrastar_txt(
        midi_segments: list[MidiSegment],
        ultrastar_file_output: str,
        ultrastar_class: UltrastarTxtValue,
        real_bpm: float,
        max_line_chars: int = 40) -> None:
    """Creates an Ultrastar txt file from the automation data"""

    print(f"{ULTRASINGER_HEAD} Creating UltraStar file {ultrastar_file_output}")

    ultrastar_bpm = real_bpm_to_ultrastar_bpm(real_bpm)
    multiplication = get_multiplier(ultrastar_bpm)
    ultrastar_bpm = ultrastar_bpm * get_multiplier(ultrastar_bpm)

    with open(ultrastar_file_output, "w", encoding=FILE_ENCODING) as file:
        gap = midi_segments[0].start

        if version.parse(ultrastar_class.version) >= version.parse("1.0.0"):
            file.write(f"#{UltrastarTxtTag.VERSION.value}:{ultrastar_class.version}\n")
        file.write(f"#{UltrastarTxtTag.ARTIST.value}:{ultrastar_class.artist}\n")
        file.write(f"#{UltrastarTxtTag.TITLE.value}:{ultrastar_class.title}\n")
        if ultrastar_class.year is not None:
            file.write(f"#{UltrastarTxtTag.YEAR.value}:{ultrastar_class.year}\n")
        if ultrastar_class.language is not None:
            file.write(f"#{UltrastarTxtTag.LANGUAGE.value}:{get_language_name(ultrastar_class.language)}\n")
        if ultrastar_class.genre:
            file.write(f"#{UltrastarTxtTag.GENRE.value}:{ultrastar_class.genre}\n")
        if ultrastar_class.cover is not None:
            file.write(f"#{UltrastarTxtTag.COVER.value}:{ultrastar_class.cover}\n")
        if version.parse(ultrastar_class.version) >= version.parse("1.2.0"):
            if ultrastar_class.coverUrl is not None:
                file.write(f"#{UltrastarTxtTag.COVERURL.value}:{ultrastar_class.coverUrl}\n")
        if ultrastar_class.background is not None:
            file.write(f"#{UltrastarTxtTag.BACKGROUND.value}:{ultrastar_class.background}\n")
        file.write(f"#{UltrastarTxtTag.MP3.value}:{ultrastar_class.mp3}\n")
        if version.parse(ultrastar_class.version) >= version.parse("1.1.0"):
            file.write(f"#{UltrastarTxtTag.AUDIO.value}:{ultrastar_class.audio}\n")
            if ultrastar_class.vocals is not None:
                file.write(f"#{UltrastarTxtTag.VOCALS.value}:{ultrastar_class.vocals}\n")
            if ultrastar_class.instrumental is not None:
                file.write(f"#{UltrastarTxtTag.INSTRUMENTAL.value}:{ultrastar_class.instrumental}\n")
        if ultrastar_class.video is not None:
            file.write(f"#{UltrastarTxtTag.VIDEO.value}:{ultrastar_class.video}\n")
        if ultrastar_class.videoGap is not None:
            file.write(f"#{UltrastarTxtTag.VIDEOGAP.value}:{ultrastar_class.videoGap}\n")
        if version.parse(ultrastar_class.version) >= version.parse("1.2.0"):
            if ultrastar_class.videoUrl is not None:
                file.write(f"#{UltrastarTxtTag.VIDEOURL.value}:{ultrastar_class.videoUrl}\n")
        file.write(f"#{UltrastarTxtTag.BPM.value}:{round(ultrastar_bpm, 2)}\n")  # not the real BPM!
        file.write(f"#{UltrastarTxtTag.GAP.value}:{int(gap * 1000)}\n")
        if version.parse(ultrastar_class.version) >= version.parse("1.1.0"):
            if ultrastar_class.tags is not None:
                file.write(f"#{UltrastarTxtTag.TAGS.value}:{ultrastar_class.tags}\n")
        file.write(f"#{UltrastarTxtTag.CREATOR.value}:{ultrastar_class.creator}\n")
        file.write(f"#{UltrastarTxtTag.COMMENT.value}:{ultrastar_class.comment}\n")

        # Write the singing part
        line_indexes = group_segments_into_lines(midi_segments, max_line_chars)
        lines = [merge_held_notes(midi_segments, indexes) for indexes in line_indexes]

        previous_end_beat = 0

        for line_index, line_notes in enumerate(lines):
            for midi_segment in line_notes:
                start_beat = round(second_to_beat((midi_segment.start - gap) * multiplication, real_bpm))
                end_beat = round(second_to_beat((midi_segment.end - gap) * multiplication, real_bpm))

                # Fix the round issue, so the beats don’t overlap
                start_beat = max(start_beat, previous_end_beat)
                duration = max(1, end_beat - start_beat)
                previous_end_beat = start_beat + duration

                # A "~" note holds the previous syllable: it is not a word of its own
                # and must not carry a trailing space, or the game would draw it as "~"
                word = note_word(midi_segment.word)

                # : 10 10 10 w
                # ':'   start midi part
                # 'n1'  start at real beat
                # 'n2'  duration at real beat
                # 'n3'  pitch where 0 == C4
                # 'w'   lyric
                line = f"{UltrastarTxtNoteTypeTag.NORMAL.value} " \
                       f"{str(start_beat)} " \
                       f"{str(duration)} " \
                       f"{str(convert_midi_note_to_ultrastar_note(midi_segment))} " \
                       f"{word}\n"

                file.write(line)

            # The line stays on screen until the next one starts
            if line_index < len(lines) - 1:
                next_segment = lines[line_index + 1][0]
                show_next = second_to_beat(next_segment.start - gap, real_bpm) * multiplication
                show_next = max(round(show_next), previous_end_beat)
                file.write(f"{UltrastarTxtTag.LINEBREAK.value} {str(show_next)}\n")

        file.write(f"{UltrastarTxtTag.FILE_END.value}")


def deviation(silence_parts):
    """Calculates the deviation of the silence parts"""

    if len(silence_parts) < 5:
        return 0

    # Remove the longest part so the deviation is not that high
    sorted_parts = sorted(silence_parts)
    filtered_parts = [part for part in sorted_parts if part < sorted_parts[-1]]

    sum_parts = sum(filtered_parts)
    if sum_parts == 0:
        return 0

    mean = sum_parts / len(filtered_parts)
    return mean


# A line with less characters than this is hard to read: it flashes on screen
MIN_LINE_CHARS = 12
# Above this silence a short line is joined to the previous one
MIN_BREATH_SECONDS = 1.5
MAX_WORDS_PER_LINE = 10
# Reward for a line break at a real pause, in squared characters per second
BREAK_BONUS_SECONDS = 400
# A line stays readable while it shows at most this many characters per second
MAX_CHARS_PER_SECOND = 12.0
# Splitting a line that is on screen for less than this would only make it flash
MIN_SPLIT_SECONDS = 1.6


@dataclass
class _WordUnit:
    """A whole word of the song, made of one or more syllable segments"""
    first_index: int
    last_index: int
    text: str
    line_id: int
    start: float
    end: float


def _build_word_units(midi_segments: list[MidiSegment]) -> list[_WordUnit]:
    units = []
    index = 0

    while index < len(midi_segments):
        first_index = index
        text = ""

        while index < len(midi_segments):
            word = str(midi_segments[index].word)
            # "~" are held notes of the previous syllable: they are not visible
            # characters and must not count when the line length is measured
            text += word.replace("~", "")
            is_last = index == len(midi_segments) - 1
            index += 1
            if word.endswith(" ") or is_last:
                break

        units.append(_WordUnit(
            first_index=first_index,
            last_index=index - 1,
            text=text.strip(),
            line_id=midi_segments[first_index].line_id,
            start=midi_segments[first_index].start,
            end=midi_segments[index - 1].end,
        ))

    return units


def _split_units_by_length(units: list[_WordUnit], max_line_chars: int) -> list[list[_WordUnit]]:
    """Split a list of words into lines the singer can actually read.

    A small dynamic program picks the split with the most even line lengths, so the
    second line does not end up with a single orphan word. A split where the singer
    pauses (or after punctuation) is strongly preferred: cutting a phrase in the
    middle of a breath is what makes the karaoke text hard to follow.

    In a fast song a 40 character line can be on screen for less than two seconds.
    The usable length of a line therefore grows with its duration: at most
    ``MAX_CHARS_PER_SECOND`` characters fit per second on screen.
    """

    if not units:
        return []

    total = _units_text_length(units)
    duration = max(0.2, units[-1].end - units[0].start)
    if total <= _line_limit(duration, max_line_chars):
        return [units]

    count = len(units)
    best_cost = [float("inf")] * (count + 1)
    best_next = [count] * (count + 1)
    best_cost[count] = 0

    for start in range(count - 1, -1, -1):
        length = 0
        for end in range(start, count):
            length += len(units[end].text) + (1 if end > start and units[end].text and units[end - 1].text else 0)
            if length > max_line_chars and end > start:
                break
            duration = max(0.2, units[end].end - units[start].start)
            limit = _line_limit(duration, max_line_chars)
            # Going over the readable limit is much worse than an uneven split
            overflow = max(0, length - limit)
            cost = (limit - length) ** 2 + overflow ** 2 * 100 + best_cost[end + 1]
            if end + 1 < count:
                cost -= _break_bonus(units, end)
            if cost < best_cost[start]:
                best_cost[start] = cost
                best_next[start] = end + 1

    lines = []
    start = 0
    while start < count:
        end = best_next[start]
        lines.append(units[start:end])
        start = end

    return lines


def _line_limit(duration: float, max_line_chars: int) -> int:
    """Characters that fit on screen during ``duration`` seconds"""

    if duration < MIN_SPLIT_SECONDS:
        return max_line_chars

    return min(max_line_chars, max(MIN_LINE_CHARS, duration * MAX_CHARS_PER_SECOND))


def _break_bonus(units: list[_WordUnit], index: int) -> float:
    """How good it is to end the line after ``units[index]``

    A pause or a punctuation mark is worth more than any length balance: cutting a
    phrase in the middle is what makes the karaoke text hard to follow.
    """

    if units[index].text.endswith((",", ";", ".", "!", "?", ":", "—", "-")):
        return BREAK_BONUS_SECONDS * 2.5

    if index + 1 >= len(units):
        return 0.0

    gap = max(0.0, units[index + 1].start - units[index].end)
    return min(gap, 2.5) * BREAK_BONUS_SECONDS


def _units_text_length(units: list[_WordUnit]) -> int:
    visible = [unit.text for unit in units if unit.text]
    return sum(len(text) for text in visible) + max(0, len(visible) - 1)


def _merge_orphan_lines(groups: list[list[_WordUnit]], max_line_chars: int) -> list[list[_WordUnit]]:
    """Merge lines that are too short to be read on their own into a neighbour.

    A line with one or two words flashes on screen and makes the reading stumble,
    so short lines are attached to the previous line when the singer does not take a
    real breath between them.
    """

    merged: list[list[_WordUnit]] = []
    for group in groups:
        if (merged
                and _units_text_length(group) < MIN_LINE_CHARS
                and group[0].start - merged[-1][-1].end < MIN_BREATH_SECONDS
                and _units_text_length(merged[-1]) + _units_text_length(group) + 1 <= max_line_chars):
            merged[-1].extend(group)
        else:
            merged.append(list(group))

    return merged


def group_segments_into_lines(midi_segments: list[MidiSegment], max_line_chars: int = 40) -> list[list[int]]:
    """Group the note segments into display lines and return their indexes.

    When the lyrics carry their original line breaks they are preserved (that is the
    phrasing a human chose for reading). Otherwise lines are cut at the breaths of
    the singer. In both cases a line never exceeds ``max_line_chars`` visible
    characters, which is what makes the text readable on screen.
    """

    if not midi_segments:
        return []

    units = _build_word_units(midi_segments)

    if any(unit.line_id >= 0 for unit in units):
        groups: list[list[_WordUnit]] = []
        current: list[_WordUnit] = []
        current_line_id = None

        for unit in units:
            if current and unit.line_id != current_line_id:
                groups.append(current)
                current = []
            current.append(unit)
            current_line_id = unit.line_id
        if current:
            groups.append(current)
    else:
        # No lyric lines: cut at the breaths, using the same silence statistics as before
        silence_parts = []
        for i in range(len(midi_segments) - 1):
            silence_parts.append(midi_segments[i + 1].start - midi_segments[i].end)
        mean_silence = deviation(silence_parts)
        threshold = max(0.6, mean_silence) if mean_silence > 0 else None

        groups = []
        current = [units[0]]
        current_end = units[0].end

        for unit in units[1:]:
            ends_phrase = threshold is not None and unit.start - current_end > threshold
            # One or two words are not a line: keep filling it up to a readable length
            if (ends_phrase and _units_text_length(current) >= MIN_LINE_CHARS) or len(current) >= MAX_WORDS_PER_LINE:
                groups.append(current)
                current = []
            current.append(unit)
            current_end = unit.end
        groups.append(current)

    groups = _merge_orphan_lines(groups, max_line_chars)

    lines: list[list[int]] = []
    for group in groups:
        for line in _split_units_by_length(group, max_line_chars):
            lines.append([index for unit in line for index in range(unit.first_index, unit.last_index + 1)])

    return lines


def calculate_silent_beat_length(midi_segments: list[MidiSegment]):
    print(f"{ULTRASINGER_HEAD} Calculating silence parts for linebreaks.")

    silent_parts = []
    for i, data in enumerate(midi_segments):
        if i < len(midi_segments) - 1:
            silent_parts.append(midi_segments[i + 1].start - data.end)

    return deviation(silent_parts)


def create_repitched_txt_from_ultrastar_data(
        input_file: str, note_numbers: list[int], output_repitched_ultrastar: str
) -> None:
    """Creates a repitched ultrastar txt file from the original one"""
    # todo: just add '_repitched' to input_file
    print(f"{ULTRASINGER_HEAD} Creating repitched ultrastar txt -> {input_file}_repitch.txt")

    # todo: to reader
    with open(input_file, "r", encoding=FILE_ENCODING) as file:
        txt = file.readlines()

    i = 0
    # todo: just add '_repitched' to input_file
    with open(output_repitched_ultrastar, "w", encoding=FILE_ENCODING) as file:
        for line in txt:
            if line.startswith((
                    f"{UltrastarTxtNoteTypeTag.FREESTYLE.value} ",
                    f"{UltrastarTxtNoteTypeTag.NORMAL.value} ",
                    f"{UltrastarTxtNoteTypeTag.GOLDEN.value} ",
                    f"{UltrastarTxtNoteTypeTag.RAP.value} ",
                    f"{UltrastarTxtNoteTypeTag.RAP_GOLDEN.value} ")):
                parts = re.findall(r"\S+|\s+", line)
                # between are whitespaces
                # [0] :
                # [2] start beat
                # [4] duration
                # [6] pitch
                # [8] word
                parts[6] = str(note_numbers[i])
                delimiter = ""
                file.write(delimiter.join(parts))
                i += 1
            else:
                file.write(line)


def add_score_to_ultrastar_txt(ultrastar_file_output: str, score: Score) -> None:
    """Adds the score to the ultrastar txt file"""
    with open(ultrastar_file_output, "r", encoding=FILE_ENCODING) as file:
        text = file.read()
    text = text.split("\n")

    for i, line in enumerate(text):
        if line.startswith(f"#{UltrastarTxtTag.COMMENT.value}:"):
            text[
                i
            ] = f"{line} | Score: total: {score.score}, notes: {score.notes} line: {score.line_bonus}, golden: {score.golden}"
            break

        if line.startswith((
                f"{UltrastarTxtNoteTypeTag.FREESTYLE.value} ",
                f"{UltrastarTxtNoteTypeTag.NORMAL.value} ",
                f"{UltrastarTxtNoteTypeTag.GOLDEN.value} ",
                f"{UltrastarTxtNoteTypeTag.RAP.value} ",
                f"{UltrastarTxtNoteTypeTag.RAP_GOLDEN.value} ")):
            text.insert(
                i,
                f"#{UltrastarTxtTag.COMMENT.value}: UltraSinger [GitHub] | Score: total: {score.score}, notes: {score.notes} line: {score.line_bonus}, golden: {score.golden}",
            )
            break

    text = "\n".join(text)

    with open(ultrastar_file_output, "w", encoding=FILE_ENCODING) as file:
        file.write(text)


class UltraStarWriter:
    """Docstring"""


def format_separated_string(data: str) -> str:
    temp = re.sub(r'[;/]', ',', data)
    words = temp.split(',')
    words = [s for s in words if s.strip()]

    for i, word in enumerate(words):
        if "-" not in word:
            words[i] = word.strip().capitalize() + ', '
        else:
            dash_words = word.split('-')
            capitalized_dash_words = [dash_word.strip().capitalize() for dash_word in dash_words]
            formatted_dash_word = '-'.join(capitalized_dash_words) + ', '
            words[i] = formatted_dash_word

    formatted_string = ''.join(words)

    if formatted_string.endswith(', '):
        formatted_string = formatted_string[:-2]

    return formatted_string
