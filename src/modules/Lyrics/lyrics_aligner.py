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

import re
import statistics
import unicodedata
from dataclasses import replace
from difflib import SequenceMatcher
from itertools import groupby
from typing import Optional

import Levenshtein
import whisperx
from whisperx.audio import SAMPLE_RATE

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, red_highlighted
from modules.Lyrics.lyrics import LyricLine, Lyrics
from modules.Lyrics.phonetic import phonetic_key
from modules.Speech_Recognition.TranscribedData import TranscribedData

# A window shorter than this cannot contain a word; a window longer than this is
# usually a provider error (instrumental gap counted as part of the line)
MIN_WINDOW_SECONDS = 0.25
MAX_WINDOW_SECONDS = 30.0
# Resolution of the vocal activity check
VOICE_FRAME_SECONDS = 0.05
ONSET_TOLERANCE = 0.15
MAX_WORD_SHIFT_SECONDS = 1.25
MIN_WORD_SECONDS = 0.07
PATTERN_FRAME_SECONDS = .02
MIN_PATTERN_CORRELATION = .85
# A single short word or a held note is normal. Look for both a cluster
# of three words in 330 ms and a neighbouring hold in the same breath.
BURST_SECONDS = 0.33
QUICK_WORD_SECONDS = 0.22
HOLD_SECONDS = 0.40
PHRASE_GAP = 0.22
RELEASE_PAUSE = 0.35
MAX_RELEASE_EXTENSION = 1.5
# Do not squeeze a line over a handful of heard words.
MIN_LINE_COVERAGE = 0.6
# A transcription replacement must still look like the lyric line, or it is dropped
MIN_REPAIR_SIMILARITY = 0.34
# Provider line timings are checked against the words heard in the vocals: the whole
# song is shifted when the provider timed another version (a longer intro), and a
# single line is moved when the voice starts it this much away from the provider
MIN_SONG_SHIFT_SECONDS = 0.15
MIN_LINE_SHIFT_SECONDS = 0.3
# A line is only moved to a hearing this close: farther away it is another repetition
MAX_LINE_SHIFT_SECONDS = 2.0
# A different intro rarely adds more than this; a larger "shift" is a chorus repetition
MAX_SONG_SHIFT_SECONDS = 10.0
# Lines whose hearings are this close agree on the same shift of the song
SHIFT_AGREEMENT_SECONDS = 0.3
MIN_CONFIRMED_LINES = 3
# A line is heard where this many of its first words are transcribed in a row
MIN_MATCHED_RUN = 2


def _phrase_entries(voiced, frame: float) -> list[float]:
    """Vocal attacks after a clear pause, ignoring isolated clicks."""
    quiet = max(1, round(0.4 / frame))
    return [i * frame for i in range(len(voiced)) if voiced[i]
            and not voiced[max(0, i - quiet):i].any() and voiced[i:i + 5].sum() >= 3]


def _word_key(text: str) -> tuple[str, str]:
    token = _normalize(text)
    return token, phonetic_key(token)


def _word_similarity(left: tuple[str, str], right: tuple[str, str]) -> float:
    """Short words need an exact match; longer ones can tolerate a transcription error."""
    token, sound = left
    other, key = right
    size = min(len(token), len(other))
    if not size:
        return 0.0
    similarity = Levenshtein.ratio(token, other)
    if size >= 3 and sound and key:
        similarity = max(similarity, Levenshtein.ratio(sound, key))
    return similarity if similarity >= (1.0 if size < 4 else .75) else 0.0


def _word_matches(words, heard, max_shift: float, min_run: int):
    """Best ordered one-to-one matches. Skipping an insertion or omission costs no other match."""
    refs = [_word_key(ref.word) for ref in heard]
    # Keep two score rows and one byte per decision: skip lyric, skip hearing or pair.
    scores = [0.0] * (len(heard) + 1)
    path = []
    for word in words:
        key = _word_key(word.word)
        previous, scores = scores, [0.0]
        decisions = bytearray(len(heard))
        for j, other in enumerate(refs):
            best = previous[j + 1]
            if scores[j] > best:
                best, decisions[j] = scores[j], 1
            distance = abs(word.start - heard[j].start)
            if distance <= max_shift:
                # A near homophone beats the exact same word in a distant chorus.
                weight = .5 if len(key[0]) < 3 else 1.0
                paired = previous[j] + weight * _word_similarity(key, other) / (1 + .25 * distance)
                if paired > best:
                    best, decisions[j] = paired, 2
            scores.append(best)
        path.append(decisions)

    i, j = len(words), len(heard)
    pairs = []
    while i and j:
        choice = path[i - 1][j - 1]
        if choice == 2:
            pairs.append((i - 1, j - 1))
        if choice != 1:
            i -= 1
        if choice != 0:
            j -= 1

    # Require local support, allowing one missed or extra word between neighbours.
    run = []
    for i, j in reversed(pairs):
        if run and (i - run[-1][0] > 2 or j - run[-1][1] > 2):
            if len(run) >= min_run:
                yield from run
            run = []
        run.append((i, j))
    if len(run) >= min_run:
        yield from run


def refine_lyric_clock(words: list[TranscribedData], pipeline, audio, language: str) -> list[TranscribedData]:
    """Cross-check untimed lyrics before a bad reference can move a whole verse.

    Both the original transcription and the lyrics normally use WhisperX
    forced alignment. The decoder's own word times are a separate measurement.
    Never take text from this second pass.
    """
    if len(words) < 3:
        return words
    try:
        segments, _ = pipeline.model.transcribe(
            audio, language=language, word_timestamps=True, beam_size=1, condition_on_previous_text=False
        )
        heard = [word for segment in segments for word in segment.words or []
                 if 0 <= word.start < word.end <= len(audio) / SAMPLE_RATE]
    except Exception as error:  # Optional clock; the transcription is already usable.
        print(f"{ULTRASINGER_HEAD} Lyrics sync: keeping original word timings: {error}")
        return words

    voiced = _voiced_mask(audio)
    frame = VOICE_FRAME_SECONDS
    heard = [word for word in heard if voiced[int(word.start / frame):int(word.end / frame) + 1].any()]
    # A decoder word can include the entire breath preceding its attack.
    entries = _phrase_entries(voiced, frame)
    duration = len(audio) / SAMPLE_RATE
    anchors = []
    for i, j in _word_matches(words, heard, MAX_SONG_SHIFT_SECONDS, min_run=3):
        start, end = float(heard[j].start), float(heard[j].end)
        if end - start > 0.65:
            entry = next((t for t in reversed(entries) if start + 0.4 < t < end and end - t < 0.75), None)
            if entry is not None:
                start = entry
        # Reject only the conflicting anchor, not every correction in the song.
        left, _, boundary = anchors[-1] if anchors else (-1, 0, 0)
        if (start - boundary < MIN_WORD_SECONDS * (i - left - 1)
                or duration - end < MIN_WORD_SECONDS * (len(words) - i - 1)):
            continue
        anchors.append((i, start, end))

    if len(anchors) < 3 or not any(abs(words[i].start - t) > ONSET_TOLERANCE for i, t, _ in anchors):
        return words

    revised = list(words)
    for i, start, end in anchors:
        revised[i] = replace(words[i], start=start, end=end)
    # A vocal entry is not a closing word boundary. Only redistribute the
    # words crossed by an anchor, never the unaffected rest of the verse.
    bounds = [(-1, 0, 0), *anchors, (len(words), duration, 0)]
    for (left, _, a), (right, b, _) in zip(bounds, bounds[1:]):
        def crossed(i):
            return (words[i].start < a + MIN_WORD_SECONDS * (i - left - 1)
                    or words[i].end > b - MIN_WORD_SECONDS * (right - i - 1))

        for affected, run in groupby(range(left + 1, right), key=crossed):
            if not affected:
                continue
            indices = list(run)
            first, last = indices[0], indices[-1]
            lower = a if first == left + 1 else words[first - 1].end
            upper = b if last == right - 1 else words[last + 1].start
            start = max(lower, words[first].start)
            end = min(upper, words[last].end)
            if end - start < MIN_WORD_SECONDS * len(indices):
                # The anchor overtook the word entirely. Slide its sung time
                # into the gap instead of squeezing it into a single frame.
                length = sum(max(MIN_WORD_SECONDS, words[i].end - words[i].start) for i in indices)
                start = max(lower, min(start, upper - length))
                end = min(upper, start + length)
            step = (end - start) / len(indices)
            for k, i in enumerate(indices):
                revised[i] = replace(words[i], start=start + k * step,
                                     end=end if i == last else start + (k + 1) * step)
    print(f"{ULTRASINGER_HEAD} Lyrics sync: {len(anchors)} word times matched to the Whisper decoder")
    return revised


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

    voiced = _voiced_mask(audio)
    windows = build_line_windows(lyrics, fallback_segments, voiced_mask=voiced)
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

    def align(batch):
        return whisperx.align(
            batch,
            model_a,
            metadata,
            audio,
            device,
            interpolate_method="nearest",
            return_char_alignments=False,
        )

    try:
        aligned = align(segments)
    except Exception as error:  # noqa: BLE001
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Lyrics alignment failed:')} {error}")
        return None

    transcribed_data = _to_transcribed_data(aligned)
    if transcribed_data is None:
        return None

    if fallback_segments:
        transcribed_data = _verify_and_repair_lines(transcribed_data, lyrics, windows, fallback_segments)

    # Quiet sustained vowels can fall below the onset threshold during vibrato.
    sustained = _voiced_mask(audio, relative_level=.10)
    return _check_line_timing(transcribed_data, fallback_segments or [], voiced, sustained, align, audio)


def _vocal_anchor(start: float, lower: float, upper: float, hearings: list[float], voiced) -> Optional[float]:
    """Prefer a matching opening phrase. Otherwise require a clear vocal entry after silence."""
    frame = VOICE_FRAME_SECONDS
    lower = max(lower, start - MAX_LINE_SHIFT_SECONDS)
    upper = min(upper, start + MAX_LINE_SHIFT_SECONDS)
    nearby = [t for t in hearings if lower <= t < upper]
    if nearby:
        heard = min(nearby, key=lambda t: abs(t - start))
        index = int(heard / frame)
        if voiced[max(0, index - 1):index + 4].sum() >= 2:
            return heard

    # A quiet gap of 200 ms followed by at least 150 ms of activity excludes
    # most consonant breaks and short clicks. Energy alone never moves a word.
    entries = []
    for i in range(max(0, round(lower / frame)), min(len(voiced), round(upper / frame))):
        if voiced[i] and not voiced[max(0, i - 4):i].any() and voiced[i:i + 3].sum() == 3:
            entries.append(i * frame)
    if voiced[max(0, int(start / frame) - 1):int(start / frame) + 2].any():
        # A later burst is more likely to be the next syllable of an active line.
        entries = [t for t in entries if t <= start + ONSET_TOLERANCE]
    return min(entries, key=lambda t: abs(t - start), default=None)


def _confirmed_timing(
        group: list[TranscribedData],
        candidate: Optional[list[TranscribedData]],
        anchor: float,
        left: float,
        right: float,
) -> Optional[list[TranscribedData]]:
    if not candidate or len(candidate) != len(group):
        return None
    if any(_normalize(a.word) != _normalize(b.word) for a, b in zip(candidate, group)):
        return None

    # WhisperX may attach leading silence to the first token and overshoot
    # the end by one model frame. Never apply that padding to the karaoke.
    first, last = candidate[0], candidate[-1]
    if not (left <= first.start < last.end <= right + VOICE_FRAME_SECONDS):
        return None
    if first.start - left <= VOICE_FRAME_SECONDS and first.start < anchor < first.end:
        first.start = anchor
    if last.end >= right - VOICE_FRAME_SECONDS and last.start < group[-1].end:
        last.end = min(group[-1].end, right)
    else:
        last.end = min(last.end, right)
    if (abs(first.start - anchor) > ONSET_TOLERANCE
            or round(abs(first.start - group[0].start), 3) <= ONSET_TOLERANCE):
        return None

    # Stop at the first stable word: an onset correction must not shift the
    # rest of the verse or change the spelling returned by the provider.
    revised = []
    for old, new in zip(group, candidate):
        if round(abs(old.start - new.start), 3) <= ONSET_TOLERANCE:
            revised[-1].end = min(revised[-1].end, old.start)
            break
        revised.append(replace(old, start=new.start, end=new.end))
    if any(w.start >= w.end for w in revised):
        return None
    return revised + group[len(revised):]


def _check_line_timing(words: list[TranscribedData], segments: list[dict], voiced, sustained, align,
                       audio) -> list[TranscribedData]:
    """Retry only displaced verses, with the loaded model and the original lyric text."""
    groups = [list(group) for _, group in groupby(words, key=lambda word: word.line_id)]
    lines = [LyricLine("".join(w.word for w in group).strip(), start=group[0].start) for group in groups]
    hearings = _line_hearings(lines, segments)
    duration = len(voiced) * VOICE_FRAME_SECONDS
    retried = corrected = 0
    for index, group in enumerate(groups):
        start = group[0].start
        lower = groups[index - 1][-1].end if index else 0.0
        upper = groups[index + 1][0].start if index + 1 < len(groups) else duration
        anchor = _vocal_anchor(start, lower, upper, hearings.get(index, []), voiced)
        if anchor is None or round(abs(start - anchor), 3) <= ONSET_TOLERANCE:
            continue

        # Include the missing attack even if the first window began mid-word.
        left = max(lower, min(start, anchor) - 0.35)
        right = min(upper, duration, group[-1].end + max(0.0, anchor - start) + 0.35)
        if not MIN_WINDOW_SECONDS <= right - left <= MAX_WINDOW_SECONDS:
            continue
        retried += 1
        try:
            result = align([{"text": lines[index].text, "start": left, "end": right}])
            candidate = _to_transcribed_data(result)
        except Exception as error:  # A failed retry must not lose the first alignment.
            print(f"{ULTRASINGER_HEAD} Lyrics sync: keeping line {group[0].line_id + 1}: {error}")
            continue
        revised = _confirmed_timing(group, candidate, anchor, left, right)
        if revised is None:
            continue
        groups[index] = revised
        corrected += 1
        print(f"{ULTRASINGER_HEAD} Lyrics sync: line {group[0].line_id + 1} "
              f"start {start:.3f}s -> {revised[0].start:.3f}s")
    print(f"{ULTRASINGER_HEAD} Lyrics sync: {len(groups)} starts checked, {retried} retried, {corrected} corrected")

    # Check the interior even when the opening was already correct.
    heard = [TranscribedData(word=str(w["word"]), start=float(w["start"]), end=float(w["end"]))
             for segment in segments for w in segment.get("words") or []
             if w.get("word") and w.get("start") is not None and w.get("end") is not None
             and float(w["end"]) > float(w["start"])]
    heard.sort(key=lambda word: word.start)
    repaired = adjusted = endings = 0
    for index, group in enumerate(groups):
        upper = groups[index + 1][0].start if index + 1 < len(groups) else duration
        local = [w for w in heard if group[0].start - ONSET_TOLERANCE <= w.start < group[-1].end]
        for start, stop in _compressed_spans(group):
            revised = _pace_span(group[start:stop], local, voiced)
            if revised:
                group[start:stop] = revised
                repaired += 1
        runs = _vocal_runs(sustained, group[0].start, group[-1].end + MAX_RELEASE_EXTENSION + RELEASE_PAUSE)
        adjusted += _sync_word_starts(group, local, voiced, runs)
        if _repair_phrase(group, local, runs, sustained, voiced, upper):
            endings += 1
    if repaired:
        print(f"{ULTRASINGER_HEAD} Lyrics sync: {repaired} compressed passage(s) retimed")
    if adjusted:
        print(f"{ULTRASINGER_HEAD} Lyrics sync: {adjusted} word starts corrected within lines")
    if endings:
        print(f"{ULTRASINGER_HEAD} Lyrics sync: {endings} lines with clipped words or held endings repaired")
    _check_boundaries(groups, audio, voiced, align)
    return [word for group in groups for word in group]


def _vocal_pattern(audio, start: float, length: int):
    """Centred 20 ms RMS frames so two takes can differ in volume."""
    import numpy as np

    frame = round(SAMPLE_RATE * PATTERN_FRAME_SECONDS)
    first = round(start * SAMPLE_RATE)
    stop = first + length * frame
    if first < 0 or stop > len(audio) or length < 25:
        return None
    samples = audio[first:stop].reshape(length, frame)
    level = np.sqrt(np.mean(samples ** 2, axis=1))
    level -= level.mean()
    norm = np.linalg.norm(level)
    return level / norm if norm > 1e-5 else None


def _repeated_boundary(groups, index, audio):
    """Compare the same transition elsewhere, aligned on the last word, not the disputed opening."""
    tail, line = groups[index - 1][-1], groups[index]
    tokens = [_normalize(w.word) for w in line]
    length = round(min(5.0, line[-1].end - tail.start) / PATTERN_FRAME_SECONDS)
    pattern = _vocal_pattern(audio, tail.start, length)
    if pattern is None:
        return None
    best, proposal = MIN_PATTERN_CORRELATION, None
    for j in range(1, len(groups)):
        other_tail, other = groups[j - 1][-1], groups[j]
        if (abs(index - j) < 2 or other_tail.end - other_tail.start < HOLD_SECONDS
                or _normalize(other_tail.word) != _normalize(tail.word)
                or [_normalize(w.word) for w in other] != tokens):
            continue
        onset = other[-1].start - line[-1].start
        release = other[-1].end - line[-1].end
        if abs(onset - release) > ONSET_TOLERANCE:
            continue
        # Either edge of the final word may have been rounded or clipped.
        for offset in (onset, release):
            reference = _vocal_pattern(audio, tail.start + offset, length)
            if reference is None:
                continue
            similarity = float(pattern @ reference)
            if similarity > best:
                best = similarity
                proposal = [replace(w, start=w.start - offset, end=w.end - offset)
                            for w in [other_tail, *other[:-1]]]
                proposal.append(replace(line[-1]))
    return proposal


def _joint_boundary(previous, line, align):
    """Remove the disputed split and ask the loaded model to locate both words together."""
    context = previous[-2:] + line
    start, end = context[0].start, context[-1].end
    if end - start > MAX_WINDOW_SECONDS:
        return None
    text = " ".join(w.word.strip() for w in context)
    try:
        candidate = _to_transcribed_data(align([{"text": text, "start": start, "end": end}]))
    except Exception as error:
        print(f"{ULTRASINGER_HEAD} Lyrics sync: keeping original verse boundary: {error}")
        return None
    if not candidate or len(candidate) != len(context):
        return None
    if any(_normalize(a.word) != _normalize(b.word) for a, b in zip(context, candidate)):
        return None
    tail, opening = candidate[1:3]
    if (min(tail.confidence, opening.confidence) < .5
            or tail.confidence <= previous[-1].confidence
            or abs(tail.start - previous[-1].start) > ONSET_TOLERANCE):
        return None
    return candidate[1:]


def _check_boundaries(groups, audio, voiced, align):
    # Use the original groups as evidence: a repair must not validate another one.
    original = list(groups)
    for i in range(1, len(groups)):
        previous, line = original[i - 1], original[i]
        tail, first = previous[-1], line[0]
        if (len(previous) < 2 or len(line) < 2 or tail.end - tail.start > ONSET_TOLERANCE
                or first.start - tail.end > RELEASE_PAUSE or first.end - first.start < HOLD_SECONDS):
            continue

        proposal = _repeated_boundary(original, i, audio)
        source = "repeated vocals" if proposal else "joint alignment"
        if not proposal:
            proposal = _joint_boundary(previous, line, align)
        if not proposal:
            continue
        end, start = proposal[0].end, proposal[1].start
        if not (tail.end + ONSET_TOLERANCE < end <= start
                and ONSET_TOLERANCE < start - first.start <= MAX_WORD_SHIFT_SECONDS
                and abs(proposal[-1].start - line[-1].start) <= ONSET_TOLERANCE):
            continue
        recovered = voiced[round(tail.end / VOICE_FRAME_SECONDS):round(end / VOICE_FRAME_SECONDS)]
        attack = round(start / VOICE_FRAME_SECONDS)
        if recovered.sum() < 2 or not voiced[attack:attack + 3].any():
            continue
        revised = _confirmed_timing(line, proposal[1:], start, end, line[-1].end)
        if (not revised or any(a.end > b.start for a, b in zip(revised, revised[1:]))
                or any(abs(a.start - b.start) > MAX_WORD_SHIFT_SECONDS for a, b in zip(line, revised))):
            continue
        groups[i - 1] = groups[i - 1][:-1] + [replace(tail, end=end)]
        groups[i] = revised
        print(f"{ULTRASINGER_HEAD} Lyrics sync: line {first.line_id + 1} boundary "
              f"{first.start:.3f}s -> {start:.3f}s ({source})")


def _vocal_runs(mask, start, end, pause=RELEASE_PAUSE, frame=VOICE_FRAME_SECONDS):
    """Keep short amplitude dips inside a note, but separate breaths."""
    first = max(0, round(start / frame))
    active = mask[first:round(end / frame)].nonzero()[0]
    runs = []
    for index in active:
        t = (first + int(index)) * frame
        if not runs or round(t - runs[-1][1], 3) >= pause:
            runs.append([t, t + frame])
        else:
            runs[-1][1] = t + frame
    return [(a, b) for a, b in runs if b - a >= .09]


def _sync_word_starts(words, heard, voiced, runs) -> int:
    """Keep the confirmed line limits. Do not drag unrecognised words along with a match."""
    starts = [w.start for w in words] + [words[-1].end]
    matches = {}
    for i, j in _word_matches(words, heard, MAX_WORD_SHIFT_SECONDS, MIN_MATCHED_RUN):
        ref = heard[j]
        pos = int(ref.start / VOICE_FRAME_SECONDS)
        if i and ref.end - ref.start >= MIN_WORD_SECONDS and voiced[pos:pos + 3].sum() >= 2:
            matches[i] = ref
    # A spurious hold or gap can displace an entire suffix across a breath.
    # Only reopen that boundary for a full phrase heard before the break.
    recovered_end = None
    if len(runs) > 1 and runs[0][1] + RELEASE_PAUSE < words[-1].end:
        for i, j in _word_matches(words, heard, 4.0, min_run=3):
            ref = heard[j]
            if (not i or i in matches or words[i].start - ref.start <= MAX_WORD_SHIFT_SECONDS
                    or ref.end - ref.start < MIN_WORD_SECONDS):
                continue
            for attack, release in runs:
                if (attack <= ref.start <= release - MIN_WORD_SECONDS
                        and release + RELEASE_PAUSE <= words[i].end
                        and release - PHRASE_GAP <= words[i].start):
                    matches[i] = ref
                    if i == len(words) - 1:
                        recovered_end = release
                    break
    if len(words) > 2 and len(matches) < 2:
        return 0

    moved = set()
    for i, ref in matches.items():
        if round(abs(ref.start - starts[i]), 3) > ONSET_TOLERANCE:
            starts[i] = ref.start
            moved.add(i)

    # A missing word or a rejected match can block its neighbours. Fall back
    # locally until all remaining edits leave room on both sides.
    while moved:
        conflicts = {i for i in moved if min(starts[i] - starts[i - 1],
                                              starts[i + 1] - starts[i]) < MIN_WORD_SECONDS}
        if not conflicts:
            break
        for i in conflicts:
            starts[i] = words[i].start
        moved -= conflicts

    for i, word in enumerate(words):
        if i not in moved and i + 1 not in moved:
            continue
        end = word.end
        if i + 1 < len(words):
            if i in moved:
                end = matches[i].end
            end = min(end, starts[i + 1])
        elif recovered_end is not None and i in moved:
            end = recovered_end
        words[i] = replace(word, start=starts[i], end=end)
    return len(moved)


def _vocable_count(text: str) -> int:
    """Keep provider tokens intact: 'uh-uh' occupies two pulses, 'uhhh' one."""
    parts = [_normalize(part) for part in text.split("-")]
    if all(re.fullmatch(r"u+h+|hu+h*|h?u+m+|h?m{2,}|hm|na+h*|a+h+|o+h+", p) for p in parts):
        return len(parts)
    return 0


def _recover_vocables(words, first, stop, runs, mask) -> bool:
    counts = [_vocable_count(w.word) for w in words[first:stop]]
    pulses = sum(counts)
    if pulses < 2 or not any(w.end - w.start < .16 * n for w, n in zip(words[first:stop], counts)):
        return False

    end = words[stop - 1].end
    # A separate vocal attack is required to borrow time before a cluster.
    run = next(((a, b) for a, b in runs if a < end <= b + ONSET_TOLERANCE), None)
    if not run:
        return False
    start = run[0] if first else words[0].start
    if first and (start < words[first - 1].end - VOICE_FRAME_SECONDS or start >= words[first].start):
        return False
    if first:
        start = max(start, words[first - 1].end)
    attacks = _vocal_runs(mask, start, end, pause=.10)
    if len(attacks) != pulses:
        # A continuous run has no reliable internal attacks. Only estimate
        # when the whole cluster was squeezed against a clear preceding gap.
        if not first or len(attacks) != 1 or words[first].start - start < RELEASE_PAUSE:
            return False
        step = (end - start) / pulses
        if step < MIN_WORD_SECONDS:
            return False
        attacks = [(start + i * step, start + (i + 1) * step) for i in range(pulses)]
    offset = 0
    for i, count in enumerate(counts, first):
        a = start if not offset else max(start, attacks[offset][0])
        offset += count
        b = end if offset == pulses else attacks[offset - 1][1]
        words[i] = replace(words[i], start=a, end=b)
    return True


def _repair_phrase(words, heard, runs, mask, voiced, upper) -> bool:
    """Repair only local timing outliers, never the confirmed entry or the next verse."""
    changed = False
    frame = VOICE_FRAME_SECONDS
    last = words[-1]
    # Require strong continuing voice to lengthen a note, but include its
    # quieter decay when deciding whether it extends into silence.
    strong = _vocal_runs(voiced, last.start, last.end + MAX_RELEASE_EXTENSION + RELEASE_PAUSE)
    if strong:
        attack, release = strong[0]
        if (attack <= last.end and RELEASE_PAUSE <= release - last.end <= MAX_RELEASE_EXTENSION
                and release <= upper and release + RELEASE_PAUSE <= len(mask) * frame):
            words[-1] = replace(last, end=release)
            changed = True
    for a, release in runs:
        if not a - ONSET_TOLERANCE <= last.start < release - ONSET_TOLERANCE:
            continue
        if (last.end - last.start >= 1.0 and last.end - release >= RELEASE_PAUSE
                and not any(release < t < last.end - PHRASE_GAP for t, _ in runs)):
            words[-1] = replace(last, end=release)
            changed = True
        break

    for vocal, indices in groupby(range(len(words)), key=lambda i: bool(_vocable_count(words[i].word))):
        if vocal:
            cluster = list(indices)
            if _recover_vocables(words, cluster[0], cluster[-1] + 1, runs, mask):
                changed = True
    for i in range(1, len(words)):
        word = words[i]
        gap = words[i - 1].end
        if word.end - word.start > .10 or word.start - gap < RELEASE_PAUSE:
            continue
        if any(abs(ref.start - word.start) <= ONSET_TOLERANCE and
               _word_key(ref.word) == _word_key(word.word) for ref in heard):
            continue
        sung = mask[round(gap / frame):round(word.start / frame)]
        if len(sung) and sung.mean() >= .85:
            words[i] = replace(word, start=gap)
            changed = True
    return changed


def _compressed_spans(words: list[TranscribedData]):
    """Include just the adjacent long note, never a pause or the rest of the verse."""
    durations = [w.end - w.start for w in words]
    i = available_from = 0
    while i < len(words):
        if durations[i] > QUICK_WORD_SECONDS:
            i += 1
            continue
        first = i
        i += 1
        while (i < len(words) and durations[i] <= QUICK_WORD_SECONDS
               and words[i].start - words[i - 1].end < PHRASE_GAP):
            i += 1
        if not any(words[k + 2].end - words[k].start <= BURST_SECONDS for k in range(first, i - 2)):
            continue

        before = after = 0
        if first > available_from and words[first].start - words[first - 1].end < PHRASE_GAP:
            before = durations[first - 1]
        if i < len(words) and words[i].start - words[i - 1].end < PHRASE_GAP:
            after = durations[i]
        if after >= HOLD_SECONDS and after >= before:
            yield first, i + 1
            i += 1
            available_from = i
        elif before >= HOLD_SECONDS:
            yield first - 1, i


def _pace_span(words: list[TranscribedData], heard: list[TranscribedData], voiced) -> Optional[list[TranscribedData]]:
    """Keep the outer bounds and use nearby Whisper matches as internal anchors."""
    start, end = words[0].start, words[-1].end
    frame = VOICE_FRAME_SECONDS
    heard = [w for w in heard if start <= w.start < end]
    anchors = [(0, start)]
    for index, j in _word_matches(words, heard, MAX_WORD_SHIFT_SECONDS, MIN_MATCHED_RUN):
        t = heard[j].start
        pos = int(t / frame)
        if index and voiced[max(0, pos - 1):pos + 2].any():
            anchors.append((index, t))
    anchors.append((len(words), end))

    intervals = []
    for (left, a), (right, b) in zip(anchors, anchors[1:]):
        if right - left == 1:
            intervals.append((a, b))
            continue
        estimated = _sung_intervals(words[left:right], a, b, voiced)
        if not estimated:
            return None
        intervals.extend(estimated)

    # Reject conflicting anchors and genuinely fast passages confirmed by Whisper.
    if (any(b - a < MIN_WORD_SECONDS for a, b in intervals)
            or any(last[1] - first[0] <= BURST_SECONDS for first, last in zip(intervals, intervals[2:]))):
        return None
    return [replace(w, start=a, end=b) for w, (a, b) in zip(words, intervals)]


def _sung_intervals(words: list[TranscribedData], start: float, end: float, voiced) -> list[tuple[float, float]]:
    """Estimate missing boundaries over sung frames, keeping a clear break inside a false hold."""
    frame = VOICE_FRAME_SECONDS
    first = max(0, round(start / frame))
    active = [(first + int(k)) * frame for k in voiced[first:round(end / frame)].nonzero()[0]]
    gaps = [i for i in range(1, len(active)) if active[i] - active[i - 1] > PHRASE_GAP]
    prefix, suffix = [], []
    if gaps:
        # A long note can cover two phrases. Only split it if a single
        # unambiguous silence leaves enough singing on both sides.
        i = gaps[0]
        stop, resume = active[i - 1] + frame, active[i]
        if len(gaps) != 1 or stop + HOLD_SECONDS > resume or min(i, len(active) - i) < 3:
            return []
        if resume < words[0].end:
            prefix = [(start, stop)]
            words, active, start = words[1:], active[i:], resume
        elif stop > words[-1].start:
            suffix = [(resume, end)]
            words, active, end = words[:-1], active[:i], stop
        else:
            return []

    if (len(active) * frame < 0.10 * len(words)
            or active[0] - start > PHRASE_GAP or end - active[-1] > PHRASE_GAP):
        return []
    weights = [1 + _syllables(w.word) for w in words]
    total = sum(weights)
    position = 0
    edges = [start]
    for weight in weights[:-1]:
        position += weight
        edges.append(active[round((len(active) - 1) * position / total)])
    edges.append(end)
    return prefix + list(zip(edges, edges[1:])) + suffix


def _lyric_words(words: list[TranscribedData], text: str) -> list[TranscribedData]:
    """Keep measured word times. Only split/merge spans where token counts differ."""
    tokens = text.split()
    if not tokens or not words:
        return []
    if len(words) == len(tokens):
        return [replace(word, word=token + " ") for word, token in zip(words, tokens)]

    # Anchor the next matching word so a missed syllable cannot shift the rest of the line.
    matches = SequenceMatcher(None, [_normalize(w.word) for w in words], [_normalize(t) for t in tokens])
    boundaries = [(0, 0)]
    for block in matches.get_matching_blocks():
        for offset in range(block.size):
            i, j = block.a + offset, block.b + offset
            if i > boundaries[-1][0] and j > boundaries[-1][1]:
                boundaries.append((i, j))
    boundaries.append((len(words), len(tokens)))
    result = []
    for (i, j), (end, stop) in zip(boundaries, boundaries[1:]):
        first, last = words[i], words[end - 1]
        step = (last.end - first.start) / (stop - j)
        for k, token in enumerate(tokens[j:stop]):
            result.append(replace(first, word=token + " ", start=first.start + k * step,
                                  end=last.end if j + k + 1 == stop else first.start + (k + 1) * step))
    return result


def lyrics_on_whisper_times(lyrics: Lyrics, segments: list[dict]) -> Optional[list[TranscribedData]]:
    """Rescue matching lyrics if forced alignment failed, not a different release or translation."""
    if not segments:
        return None
    # Forced-alignment windows trim long introductions and can cut through
    # measured words. Recover the exact matched word range instead.
    words, ranges = _match_transcription(lyrics.lines, segments)
    matched = []
    for index, (first, last) in sorted(ranges.items()):
        line = lyrics.lines[index].text
        span = words[first:last]
        if len(span) < MIN_LINE_COVERAGE * len(line.split()):
            continue
        if _phonetic_f1(line, [w["text"] for w in span]) < 0.6:
            continue
        timed = [TranscribedData(word=w["text"], start=w["start"], end=w["end"], line_id=index)
                 for w in span]
        matched.extend(_lyric_words(timed, line))
    expected = sum(len(line.text.split()) for line in lyrics.lines)
    if len(matched) < 0.6 * max(len(words), expected):
        return None
    return matched or None


def _verify_and_repair_lines(
        transcribed_data: list[TranscribedData],
        lyrics: Lyrics,
        windows: list[Optional[tuple[float, float]]],
        fallback_segments: list[dict],
) -> list[TranscribedData]:
    """Keep the original text, borrowing Whisper's times only for confirmed sung lines."""

    asr_words = []
    for segment in fallback_segments:
        for word in segment.get("words") or []:
            start = word.get("start")
            end = word.get("end")
            text = str(word.get("word") or "").strip()
            if start is None or end is None or not text:
                continue
            asr_words.append((float(start), float(end), text, float(word.get("score") or 0.0)))

    by_line: dict[int, list[TranscribedData]] = {}
    for data in transcribed_data:
        by_line.setdefault(data.line_id, []).append(data)

    repaired: list[TranscribedData] = []
    repaired_lines = 0
    dropped_lines = 0
    used_asr_words: set[int] = set()

    for line_index, lyric_line in enumerate(lyrics.lines):
        words = by_line.get(line_index) or []
        expected_words = max(1, len(lyric_line.text.split()))
        coverage = len(words) / expected_words

        # The text of a line that the aligner could place is the real lyrics: keep it
        # even if the confidence is low, the timing is what may be rough.
        if words and coverage >= MIN_LINE_COVERAGE:
            repaired.extend(_lyric_words(words, lyric_line.text))
            continue

        window = windows[line_index] if line_index < len(windows) else None
        replacement = _asr_words_in_window(asr_words, window, line_index, used_asr_words) if window else []

        if replacement:
            # Keep the transcription timing, but the words of the real lyrics. If the
            # transcription of that window does not look like the line at all, it is
            # an ad-lib or a hallucination over silence: drop the line instead.
            similarity = _phonetic_f1(lyric_line.text, [word.word for word in replacement])
            if similarity < MIN_REPAIR_SIMILARITY or len(replacement) < MIN_LINE_COVERAGE * expected_words:
                print(f"{ULTRASINGER_HEAD} Lyrics check: line {line_index + 1} dropped "
                      f"({len(words)}/{expected_words} words aligned, transcription does not match)")
                dropped_lines += 1
                continue
            # The search allows a small margin around the window. A borrowed
            # word must not steal time from an already aligned neighbour.
            lower = repaired[-1].end if repaired else 0.0
            following = by_line.get(line_index + 1)
            upper = following[0].start if following else replacement[-1].end
            bounded = [replace(w, start=max(w.start, lower), end=min(w.end, upper))
                       for w in replacement if w.end > lower and w.start < upper]
            if not bounded:
                dropped_lines += 1
                continue
            repaired.extend(_lyric_words(bounded, lyric_line.text))
            print(f"{ULTRASINGER_HEAD} Lyrics check: line {line_index + 1} timed by Whisper "
                  f"({len(words)}/{expected_words} words aligned, phonetic match {similarity:.2f})")
            repaired_lines += 1
        else:
            dropped_lines += 1

    if repaired_lines or dropped_lines:
        print(f"{ULTRASINGER_HEAD} Lyrics check: {repaired_lines} line(s) timed by Whisper, "
              f"{dropped_lines} line(s) dropped (not sung in this recording)")

    return repaired


def _asr_words_in_window(asr_words, window: tuple[float, float], line_index: int,
                         used: set[int]) -> list[TranscribedData]:
    start, end = window
    replacement = []

    for index, (word_start, word_end, text, score) in enumerate(asr_words):
        if index in used:
            continue
        middle = (word_start + word_end) / 2.0
        if start - 0.2 <= middle <= end + 0.2:
            used.add(index)
            replacement.append(TranscribedData(
                confidence=score,
                word=text + " ",
                start=word_start,
                end=word_end,
                line_id=line_index,
            ))

    return replacement


def build_line_windows(
        lyrics: Lyrics,
        fallback_segments: Optional[list[dict]] = None,
        voiced_mask=None,
        frame_seconds: float = VOICE_FRAME_SECONDS,
) -> Optional[list[tuple[float, float]]]:
    """Build the (start, end) window of every line, or None if it cannot be done"""

    lines = lyrics.lines

    provider_timed = any(line.start is not None for line in lines)
    if provider_timed:
        if fallback_segments:
            _resync_provider_lines(lines, fallback_segments)
        windows = _windows_from_lines(lines)
    elif fallback_segments:
        windows = _windows_from_transcription(lines, fallback_segments, voiced_mask, frame_seconds)
    else:
        windows = None

    if not windows:
        return None

    windows = _extend_windows_to_next_line(windows)
    windows = _ensure_minimum_duration(windows, lines)
    windows = _cap_at_next_line(windows)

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
    recognised. The next known line start takes precedence over this estimate.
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


def _resync_provider_lines(lines: list[LyricLine], fallback_segments: list[dict]) -> None:
    """Move the provider line timings to where the vocals actually sing them.

    The provider timings are made by hand for some release of the song: they are
    often a few tenths of a second off, and a different intro shifts every line. The
    aligner only searches inside each line's window, so a late window squeezes the
    words into the time left. The transcription of the same vocals knows when words
    are sung: a line is found where its first words are heard.

    A chorus is sung several times and the transcription mishears some of them, so a
    line can be heard at the wrong repetition. The shift of the whole song is
    therefore the one most lines agree on (within ``MAX_SONG_SHIFT_SECONDS``), and a
    single line is only moved to a hearing close to its time. Lines the vocals do not
    confirm keep the provider time.
    """

    heard_at = _line_hearings(lines, fallback_segments)

    song_shift = _voted_song_shift(lines, heard_at)
    if song_shift is not None and abs(song_shift) >= MIN_SONG_SHIFT_SECONDS:
        print(f"{ULTRASINGER_HEAD} Lyrics sync: the provider timings are {song_shift:+.2f}s off "
              f"the vocals, shifting every line")
        for line in lines:
            if line.start is not None:
                _shift_line(line, song_shift)

    moved = 0
    previous_start = None
    for index, line in enumerate(lines):
        if line.start is None:
            continue
        nearby = [time for time in heard_at.get(index, [])
                  if abs(time - line.start) <= MAX_LINE_SHIFT_SECONDS]
        if nearby:
            voice = min(nearby, key=lambda time: abs(time - line.start))
            delta = voice - line.start
            next_start = _next_provider_start(lines, index)
            in_order = ((previous_start is None or voice > previous_start)
                        and (next_start is None or voice < next_start))
            if abs(delta) >= MIN_LINE_SHIFT_SECONDS and in_order:
                _shift_line(line, delta)
                moved += 1
        previous_start = line.start

    if moved:
        print(f"{ULTRASINGER_HEAD} Lyrics sync: {moved} line(s) moved to where the vocals sing them")


def _line_hearings(lines: list[LyricLine], fallback_segments: list[dict]) -> dict[int, list[float]]:
    """Every time the first words of each timed line are heard in the vocals"""

    heard: list[tuple[str, float]] = []
    for segment in fallback_segments:
        for word in segment.get("words") or []:
            start = word.get("start")
            token = _normalize(str(word.get("word") or ""))
            if start is not None and token:
                heard.append((token, float(start)))

    hearings: dict[int, list[float]] = {}
    for index, line in enumerate(lines):
        tokens = _tokens(line.text)[:MIN_MATCHED_RUN]
        if line.start is None or len(tokens) < MIN_MATCHED_RUN:
            continue
        for position in range(len(heard) - len(tokens) + 1):
            if all(heard[position + offset][0] == token for offset, token in enumerate(tokens)):
                hearings.setdefault(index, []).append(heard[position][1])
    return hearings


def _voted_song_shift(lines: list[LyricLine], heard_at: dict[int, list[float]]) -> Optional[float]:
    """The shift of the provider timings that most lines agree on, or None"""

    candidates = [
        (time - lines[index].start, index)
        for index, times in heard_at.items()
        for time in times
        if abs(time - lines[index].start) <= MAX_SONG_SHIFT_SECONDS
    ]
    best_support, best_shift = 0, None
    for shift, _ in candidates:
        agreeing = {}
        for other, index in candidates:
            if abs(other - shift) <= SHIFT_AGREEMENT_SECONDS:
                if index not in agreeing or abs(other - shift) < abs(agreeing[index] - shift):
                    agreeing[index] = other
        support = len(agreeing)
        if support > best_support or (support == best_support and best_shift is not None
                                      and abs(shift) < abs(best_shift)):
            best_support = support
            best_shift = statistics.median(agreeing.values())

    if best_support < MIN_CONFIRMED_LINES:
        return None
    return best_shift


def _shift_line(line: LyricLine, seconds: float) -> None:
    line.start += seconds
    if line.end is not None:
        line.end += seconds
    for word in line.words:
        if word.start is not None:
            word.start += seconds


def _next_provider_start(lines: list[LyricLine], index: int) -> Optional[float]:
    for line in lines[index + 1:]:
        if line.start is not None:
            return line.start
    return None


def _cap_at_next_line(
        windows: list[Optional[tuple[float, float]]],
) -> list[Optional[tuple[float, float]]]:
    """Do not stretch a line into the next provider or Whisper window.

    Otherwise the overlap correction can push several words to the same
    instant and reduce them to a sequence of 50 ms notes.
    """
    capped = list(windows)
    next_start = None
    for index in reversed(range(len(windows))):
        window = windows[index]
        if window is None:
            continue
        start, end = window
        if next_start is not None and start < next_start < end:
            capped[index] = (start, next_start)
        next_start = start
    return capped


def _voiced_mask(audio, frame_seconds: float = VOICE_FRAME_SECONDS, threshold: float = 1e-4,
                 *, relative_level: float = .25):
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
    relative_threshold = float(np.percentile(rms, 95)) * relative_level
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
        next_start = _next_provider_start(lines, index)
        if next_start is not None and next_start > start:
            end = min(end, next_start)

        end = min(end, start + MAX_WINDOW_SECONDS)
        windows.append((start, end))
        last_end = end

    return windows


def _range_scores(scores: list[list[float]], start: int, stop: int):
    """Ordered fuzzy F1 for every prefix of a hearing, counting each word at most once."""
    count = len(scores[start])
    previous = [0.0] * (count + 1)
    for j in range(start, stop):
        current = [0.0]
        for i, similarity in enumerate(scores[j]):
            current.append(max(current[-1], previous[i + 1], previous[i] + similarity))
        previous = current
        yield j + 1, 2 * current[-1] / (count + j + 1 - start)


def _match_transcription(
        lines: list[LyricLine],
        segments: list[dict],
) -> tuple[list[dict], dict[int, tuple[int, int]]]:
    """Match unsynchronised lyric lines to the words of the transcription.

    A greedy text match breaks with repeated choruses and with lines the recording
    does not contain. A dynamic program aligns the whole lyric against the whole
    transcription and can skip a line (a repeat that is not sung) or a word (an
    ad-lib) at a cost, instead of shifting everything that comes after it. It works
    on words, not on Whisper segments, because one segment usually contains several
    lyric lines.
    """

    asr_words = []
    for segment in segments:
        for word in segment.get("words") or []:
            start = word.get("start")
            end = word.get("end")
            text = str(word.get("word") or "").strip()
            if start is None or end is None or not text:
                continue
            asr_words.append({"start": float(start), "end": float(end), "text": text,
                              "token": _normalize(text)})

    asr_words.sort(key=lambda word: word["start"])

    if not asr_words or not lines:
        return asr_words, {}

    line_count = len(lines)
    word_count = len(asr_words)

    SKIP_LINE_COST = 0.55
    SKIP_WORD_COST = 0.08
    MIN_MATCH_SIMILARITY = 0.3

    infinity = float("inf")
    cost = [[infinity] * (word_count + 1) for _ in range(line_count + 1)]
    # back[i][j] = (previous i, previous j, kind, end word of the match)
    back: list[list[Optional[tuple[int, int, str, int]]]] = [[None] * (word_count + 1) for _ in range(line_count + 1)]
    cost[0][0] = 0.0

    hearings = [_word_key(w["text"]) for w in asr_words]
    for i in range(line_count + 1):
        if i < line_count:
            keys = [_word_key(token) for token in lines[i].text.split()]
            expected_words = max(1, len(keys))
            scores = [[_word_similarity(key, other) for key in keys] for other in hearings]
        for j in range(word_count + 1):
            if cost[i][j] == infinity:
                continue

            if j < word_count and cost[i][j + 1] > cost[i][j] + SKIP_WORD_COST:
                cost[i][j + 1] = cost[i][j] + SKIP_WORD_COST
                back[i][j + 1] = (i, j, "word", j + 1)

            if i < line_count and cost[i + 1][j] > cost[i][j] + SKIP_LINE_COST:
                cost[i + 1][j] = cost[i][j] + SKIP_LINE_COST
                back[i + 1][j] = (i, j, "line", j)

            if i >= line_count or j >= word_count:
                continue

            last_word = min(word_count, j + max(4, 2 * expected_words))

            for end, similarity in _range_scores(scores, j, last_word):
                if similarity < MIN_MATCH_SIMILARITY:
                    continue
                extra_words = max(0, (end - j) - expected_words)
                match_cost = 1.0 - similarity + 0.02 * extra_words
                if cost[i + 1][end] > cost[i][j] + match_cost:
                    cost[i + 1][end] = cost[i][j] + match_cost
                    back[i + 1][end] = (i, j, "match", end)

    matches: dict[int, tuple[int, int]] = {}
    i, j = line_count, word_count
    while i > 0 or j > 0:
        step = back[i][j]
        if step is None:
            break
        previous_i, previous_j, kind, end = step
        if kind == "match":
            matches[previous_i] = (previous_j, end)
        i, j = previous_i, previous_j
    return asr_words, matches


def _windows_from_transcription(
        lines: list[LyricLine],
        segments: list[dict],
        voiced_mask=None,
        frame_seconds: float = VOICE_FRAME_SECONDS,
) -> Optional[list[Optional[tuple[float, float]]]]:
    asr_words, matches = _match_transcription(lines, segments)
    if not asr_words or not lines:
        return None
    windows: list[Optional[tuple[float, float]]] = []
    last_end = 0.0

    entries = _phrase_entries(voiced_mask, frame_seconds) if voiced_mask is not None else []
    # A weakly heard repeat may have lost its middle line. Only try it
    # inside an unused, sung gap in the same three-line sequence.
    if voiced_mask is not None:
        texts = [line.text for line in lines]
        # A partial sound-alike in a silent gap is not a sung repetition.
        for i, (first, last) in list(matches.items()):
            if last - first < MIN_LINE_COVERAGE * len(texts[i].split()):
                a = round(asr_words[first]["start"] / frame_seconds)
                b = round(asr_words[last - 1]["end"] / frame_seconds)
                if not voiced_mask[max(0, a):b].any():
                    del matches[i]
        confirmed = {tuple(texts[i - 1:i + 2]) for i in range(1, len(lines) - 1)
                     if all(j in matches for j in (i - 1, i, i + 1))}
        weak_repeats = {}
        for i in range(1, len(lines) - 1):
            if i in matches or i - 1 not in matches or i + 1 not in matches:
                continue
            context = tuple(texts[i - 1:i + 2])
            left, right = matches[i - 1][1], matches[i + 1][0]
            gap = asr_words[left:right]
            common = set(_tokens(texts[i])).intersection(w["token"] for w in gap)
            if not common:
                continue
            a, b = round(gap[0]["start"] / frame_seconds), round(gap[-1]["end"] / frame_seconds)
            if voiced_mask[a:b].sum() * frame_seconds < 0.15 * len(texts[i].split()):
                continue
            if context in confirmed:
                matches[i] = (left, right)
            elif len(texts[i].split()) >= 4 and len(gap) >= MIN_LINE_COVERAGE * len(texts[i].split()):
                # Both repetitions may be weak. Require the same distinctive
                # word in both sung gaps, with identical neighbouring lines.
                for token in common:
                    if len(token) >= 5:
                        weak_repeats.setdefault((context, token), []).append((i, left, right))
        for repeats in weak_repeats.values():
            if len(repeats) >= 2:
                for i, left, right in repeats:
                    matches[i] = (left, right)

    for line_index in range(len(lines)):
        match = matches.get(line_index)
        if match is None:
            windows.append(None)
            continue

        first_word, last_word = match
        # A range match can include an ad-lib or the end of the
        # previous line. Prefer an ordered opening phrase within this match.
        tokens = _tokens(lines[line_index].text)
        heard = [word["token"] for word in asr_words[first_word:last_word]]
        opening = SequenceMatcher(None, tokens, heard, autojunk=False).get_matching_blocks()[0]
        if opening.a == 0 and opening.size >= MIN_MATCHED_RUN:
            first_word += opening.b
        start = asr_words[first_word]["start"]
        end = asr_words[last_word - 1]["end"]

        # A long final word can span a breath and the next line's attack.
        # Split only at an audible restart inside that word, between two
        # consecutive matches, never at an arbitrary syllable estimate.
        previous = matches.get(line_index - 1)
        if previous and previous[1] == first_word and opening.a == 0 and opening.size >= MIN_MATCHED_RUN:
            # The decoder can attach the previous held vowel and the breath
            # to the opening word instead of the preceding word.
            head = asr_words[first_word]
            tail = asr_words[first_word - 1]
            if voiced_mask is not None and head["end"] - start > MAX_WORD_SHIFT_SECONDS:
                # The attack itself can be too brief for the ordinary onset detector.
                runs = _vocal_runs(voiced_mask, start, head["end"], pause=HOLD_SECONDS,
                                   frame=frame_seconds)
                if len(runs) == 2 and head["end"] - runs[1][0] <= .75:
                    start = runs[1][0]
            elif head["end"] - start < ONSET_TOLERANCE:
                attacks = [t for t in entries if tail["end"] + RELEASE_PAUSE <= t
                           and MIN_LINE_SHIFT_SECONDS < start - t <= 1.5]
                if len(attacks) == 1:
                    start = attacks[0]
            restarts = [t for t in entries if tail["start"] + 0.6 < t < tail["end"]
                        and MIN_LINE_SHIFT_SECONDS < start - t <= 1.5]
            if len(restarts) == 1 and windows[-1][0] < restarts[0]:
                start = last_end = restarts[0]
                windows[-1] = (windows[-1][0], start)

        # Whisper stretches the first word of a segment over the silence in front of
        # it (a 20s held "Dos" over an instrumental intro). The last word is reliable,
        # so rebuild the window from there using the expected singing time.
        expected = _estimate_line_seconds(lines[line_index].text)
        pos = max(0, round(start / frame_seconds))
        audible = voiced_mask is not None and voiced_mask[pos:pos + 6].sum() >= 2
        if not audible and end - start > 1.5 * expected:
            start = max(start, end - 1.25 * expected)

        start = max(start, last_end)
        end = max(end, start + MIN_WINDOW_SECONDS)
        windows.append((start, end))
        last_end = end

    return windows


def _words_similarity(line_text: str, texts: list[str]) -> float:
    """F1 of the words of a line and a list of raw words"""

    return _f1_similarity(_tokens(line_text), [_normalize(text) for text in texts])


def _phonetic_f1(line_text: str, texts: list[str]) -> float:
    """F1 comparing how the words sound, used to validate a transcription fallback"""

    line_keys = [phonetic_key(token) for token in _tokens(line_text)]
    range_keys = [phonetic_key(text) for text in texts]

    if not line_keys or not range_keys:
        return 0.0

    used: set[int] = set()
    hits = 0
    for line_key in line_keys:
        best_index = None
        best_similarity = 0.0
        for index, range_key in enumerate(range_keys):
            if index in used or not line_key or not range_key:
                continue
            similarity = Levenshtein.ratio(line_key, range_key)
            if similarity > best_similarity:
                best_similarity = similarity
                best_index = index
        if best_index is not None and best_similarity >= 0.8:
            used.add(best_index)
            hits += 1

    recall = hits / len(line_keys)
    precision = hits / len(range_keys)
    if recall + precision == 0:
        return 0.0
    return 2 * recall * precision / (recall + precision)


def _f1_similarity(line_tokens: list[str], range_tokens: list[str]) -> float:
    if not line_tokens or not range_tokens:
        return 0.0

    line_set = set(line_tokens)
    hits = sum(1 for token in range_tokens if token in line_set)
    recall = hits / len(line_tokens)
    precision = hits / len(range_tokens)
    if recall + precision == 0:
        return 0.0

    return 2 * recall * precision / (recall + precision)


def _tokens(text: str) -> list[str]:
    """Normalized words of a text (``_normalize`` removes the spaces)"""

    return [token for token in (_normalize(word) for word in str(text).split()) if token]


def _syllables(word: str) -> int:
    """Approximate syllable count from vowel groups."""
    groups = 0
    previous_was_vowel = False
    for character in _normalize(word):
        is_vowel = character in "aeiouy"
        if is_vowel and not previous_was_vowel:
            groups += 1
        previous_was_vowel = is_vowel
    return max(1, groups)


def _estimate_line_seconds(text: str) -> float:
    """Rough singing time of a line, based on its syllables."""
    syllables = sum(_syllables(word) for word in text.split())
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
