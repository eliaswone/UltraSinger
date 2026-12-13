"""UltraSinger uses AI to automatically create UltraStar song files"""

import copy
import getopt
import hashlib
import json
import os
import sys
import Levenshtein
import librosa

from packaging import version

from modules import os_helper
from modules.init_interactive_mode import init_settings_interactive
from modules.Audio.denoise import denoise_vocal_audio
from modules.Audio.separation import separate_vocal_from_audio
from modules.Audio.vocal_chunks import (
    create_audio_chunks_from_transcribed_data,
    create_audio_chunks_from_ultrastar_data,
)
from modules.Audio.key_detector import detect_key_from_audio, get_allowed_notes_for_key
from modules.Audio.silence_processing import remove_silence_from_transcription_data, mute_no_singing_parts
from modules.Audio.separation import DemucsModel
from modules.Audio.convert_audio import convert_audio_to_mono_wav, convert_audio_format
from modules.Audio.youtube import (
    download_from_youtube,
)
from modules.Audio.bpm import get_bpm_from_file

from modules.console_colors import (
    ULTRASINGER_HEAD,
    blue_highlighted,
    gold_highlighted,
    red_highlighted,
    green_highlighted,
    cyan_highlighted,
    bright_green_highlighted,
)
from modules.Midi.midi_creator import (
    create_midi_segments_from_transcribed_data,
    create_repitched_midi_segments_from_ultrastar_txt,
    create_midi_file,
)
from modules.Midi.MidiSegment import MidiSegment
from modules.Midi.note_length_calculator import get_thirtytwo_note_second, get_sixteenth_note_second
from modules.Pitcher.pitcher import (
    get_pitch_with_file,
)
from modules.Pitcher.pitched_data import PitchedData
from modules.Speech_Recognition.TranscriptionResult import TranscriptionResult
from modules.Speech_Recognition.hyphenation import (
    hyphenate_each_word,
)
from modules.Speech_Recognition.Whisper import transcribe_with_whisper
from modules.Ultrastar import (
    ultrastar_writer,
)
from modules.Speech_Recognition.TranscribedData import TranscribedData
from modules.Speech_Recognition.Whisper import WhisperModel
from modules.Lyrics.lyrics import (
    Lyrics,
    fetch_lyrics,
    lyrics_from_tags,
    lyrics_ovh,
    parse_lrc,
    parse_plain_lyrics,
    resolve_tag_metadata,
)
from modules.Lyrics.lyrics_aligner import align_lyrics_to_audio, lyrics_on_whisper_times, refine_lyric_clock
from modules.Lyrics.phonetic import correct_transcription_with_lyrics
from modules.Ultrastar.ultrastar_score_calculator import Score, calculate_score_points
from modules.Ultrastar.ultrastar_txt import FILE_ENCODING, FormatVersion
from modules.Ultrastar.coverter.ultrastar_txt_converter import from_ultrastar_txt, \
    create_ultrastar_txt_from_midi_segments, create_ultrastar_txt_from_automation
from modules.Ultrastar.ultrastar_parser import parse_ultrastar_txt
from modules.common_print import print_support, print_help, print_version
from modules.os_helper import check_file_exists, get_unused_song_output_dir
from modules.plot import create_plots
from modules.musicbrainz_client import search_musicbrainz, SongInfo
from modules.sheet import create_sheet
from modules.ProcessData import ProcessData, ProcessDataPaths, MediaInfo
from modules.DeviceDetection.device_detection import check_gpu_support
from modules.Image.image_helper import save_image
from modules.ffmpeg_helper import (
    is_ffmpeg_available,
    get_ffmpeg_and_ffprobe_paths,
    is_video_file,
    separate_audio_video,
    get_media_tags,
)

from Settings import Settings

settings = Settings()


def add_hyphen_to_data(
        transcribed_data: list[TranscribedData], hyphen_words: list[list[str]]
):
    """Add hyphen to transcribed data return new data list"""
    new_data = []

    for i, data in enumerate(transcribed_data):
        if not hyphen_words[i]:
            new_data.append(data)
        else:
            chunk_duration = data.end - data.start
            chunk_duration = chunk_duration / (len(hyphen_words[i]))

            next_start = data.start
            for j in enumerate(hyphen_words[i]):
                hyphenated_word_index = j[0]
                dup = copy.copy(data)
                dup.start = next_start
                next_start = data.end - chunk_duration * (
                        len(hyphen_words[i]) - 1 - hyphenated_word_index
                )
                dup.end = next_start
                dup.word = hyphen_words[i][hyphenated_word_index]
                dup.is_hyphen = True
                if hyphenated_word_index == len(hyphen_words[i]) - 1:
                    dup.is_word_end = True
                else:
                    dup.is_word_end = False
                new_data.append(dup)

    return new_data


# Todo: Unused
def correct_words(recognized_words, word_list_file):
    """Docstring"""
    with open(word_list_file, "r", encoding="utf-8") as file:
        text = file.read()
    word_list = text.split()

    for i, rec_word in enumerate(recognized_words):
        if rec_word.word in word_list:
            continue

        closest_word = min(
            word_list, key=lambda x: Levenshtein.distance(rec_word.word, x)
        )
        print(recognized_words[i].word + " - " + closest_word)
        recognized_words[i].word = closest_word
    return recognized_words


def remove_unecessary_punctuations(transcribed_data: list[TranscribedData]) -> None:
    """Remove unecessary punctuations from transcribed data"""
    punctuation = ".,"
    for i, data in enumerate(transcribed_data):
        data.word = data.word.translate({ord(i): None for i in punctuation})


def run() -> tuple[str, Score, Score]:
    """The processing function of this program"""
    #List selected options (can add more later)
    if settings.keep_numbers:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Numbers will be transcribed as numerics (i.e. 1, 2, 3, etc.)')}")
    if settings.create_plot:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Plot will be created')}")
    if settings.keep_cache:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Cache folder will not be deleted')}")
    if settings.create_audio_chunks:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Audio chunks will be created')}")
    if not settings.create_karaoke:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Karaoke txt will not be created')}")
    if not settings.use_separated_vocal:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Vocals will not be separated')}")
    if not settings.hyphenation:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Hyphenation will not be applied')}")
    if settings.quantize_to_key:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Notes will be quantized to the detected musical key')}")

    process_data = InitProcessData()

    process_data.process_data_paths.cache_folder_path = (
        os.path.join(settings.output_folder_path, "cache")
        if settings.cache_override_path is None
        else settings.cache_override_path
    )

    # Create process audio
    process_data.process_data_paths.processing_audio_path = CreateProcessAudio(process_data)

    # Get BPM from wav file
    if not settings.input_file_is_ultrastar_txt:
        process_data.media_info.bpm = get_bpm_from_file(process_data.process_data_paths.processing_audio_path)

    # Detect key
    detected_key, detected_mode = detect_key_from_audio(process_data.process_data_paths.processing_audio_path)
    if process_data.media_info.music_key is None:
        process_data.media_info.music_key = f"{detected_key} {detected_mode}"

    # Audio transcription
    process_data.media_info.language = settings.language
    if not settings.ignore_audio:
        TranscribeAudio(process_data)

    # Split syllables into segments
    if not settings.ignore_audio:
        process_data.transcribed_data = split_syllables_into_segments(process_data.transcribed_data,
                                                                  process_data.media_info.bpm)

    # Create audio chunks
    if settings.create_audio_chunks:
        create_audio_chunks(process_data)

    # Pitch audio
    process_data.pitched_data = pitch_audio(process_data.process_data_paths)

    # Allowed keys for quantization
    allowed_notes_for_key = None
    if settings.quantize_to_key and not settings.ignore_audio:
        allowed_notes_for_key = get_allowed_notes_for_key(detected_key, detected_mode)

    # Create Midi_Segments
    if not settings.ignore_audio:
        process_data.midi_segments = create_midi_segments_from_transcribed_data(
            process_data.transcribed_data,
            process_data.pitched_data,
            allowed_notes_for_key
        )
    else:
        process_data.midi_segments = create_repitched_midi_segments_from_ultrastar_txt(process_data.pitched_data,
                                                                                       process_data.parsed_file)

    # Merge syllable segments
    if not settings.ignore_audio:
        process_data.midi_segments, process_data.transcribed_data = merge_syllable_segments(process_data.midi_segments,
                                                                                        process_data.transcribed_data,
                                                                                        process_data.media_info.bpm)

    # Create plot
    if settings.create_plot:
        create_plots(process_data, settings.output_folder_path)

    # Create Ultrastar txt
    accurate_score, simple_score, ultrastar_file_output = CreateUltraStarTxt(process_data)

    # Create Midi
    if settings.create_midi:
        create_midi_file(process_data.media_info.bpm, settings.output_folder_path, process_data.midi_segments,
                         process_data.basename)

    # Sheet music
    create_sheet(process_data.midi_segments, settings.output_folder_path,
                 process_data.process_data_paths.cache_folder_path, settings.musescore_path, process_data.basename,
                 process_data.media_info)

    # Cleanup
    if not settings.keep_cache:
        remove_cache_folder(process_data.process_data_paths.cache_folder_path)

    # Print Support
    print_support()
    return ultrastar_file_output, simple_score, accurate_score


def split_syllables_into_segments(
        transcribed_data: list[TranscribedData],
        real_bpm: float) -> list[TranscribedData]:
    """Split every syllable into sub-segments

    This splits long syllables (including hyphenated ones) into smaller segments
    to allow detect for pitch changes within a syllable (e.g., singing a scale).
    """
    syllable_segment_size = get_sixteenth_note_second(real_bpm)
    thirtytwo_note = get_thirtytwo_note_second(real_bpm)

    segment_size_decimal_points = len(str(syllable_segment_size).split(".")[1])
    new_data = []

    for i, data in enumerate(transcribed_data):
        duration = data.end - data.start

        # If duration is less than or equal to a 16th note, don't split
        if duration <= syllable_segment_size:
            new_data.append(data)
            continue

        has_space = str(data.word).endswith(" ")
        first_segment = copy.deepcopy(data)
        filler_words_start = data.start + syllable_segment_size
        remainder = data.end - filler_words_start
        first_segment.end = filler_words_start
        if has_space:
            first_segment.word = first_segment.word[:-1]

        first_segment.is_word_end = False
        new_data.append(first_segment)

        full_segments, partial_segment = divmod(remainder, syllable_segment_size)

        if full_segments >= 1:
            first_segment.is_hyphen = True
            for i in range(int(full_segments)):
                segment = TranscribedData()
                segment.word = "~"
                segment.start = filler_words_start + round(
                    i * syllable_segment_size, segment_size_decimal_points
                )
                segment.end = segment.start + syllable_segment_size
                segment.is_hyphen = True
                segment.is_word_end = False
                new_data.append(segment)

        # Only add a partial_segment if it's at least as long as a 32nd note
        # Otherwise add it to the last note
        if partial_segment >= thirtytwo_note:
            first_segment.is_hyphen = True
            segment = TranscribedData()
            segment.word = "~"
            segment.start = filler_words_start + round(
                full_segments * syllable_segment_size, segment_size_decimal_points
            )
            segment.end = segment.start + partial_segment
            segment.is_hyphen = True
            segment.is_word_end = False
            new_data.append(segment)
        elif full_segments >= 1 or len(new_data) > 0:
            # Add remaining time to the last note
            new_data[-1].end += partial_segment

        if has_space:
            new_data[-1].word += " "
            new_data[-1].is_word_end = True
    return new_data


def merge_syllable_segments(midi_segments: list[MidiSegment],
                            transcribed_data: list[TranscribedData],
                            real_bpm: float) -> tuple[list[MidiSegment], list[TranscribedData]]:
    """Merge sub-segments of a syllable where the pitch is the same

    This function handles three cases:
    1. Merge consecutive ~ segments with the SAME pitch (same note held)
    2. Detect and merge SLIDES: short ~ segments with ±1-2 semitone jumps between syllables
    3. Merge ANY consecutive segments (including regular syllables) with the SAME pitch into one word
    """

    sixteenth_note = get_sixteenth_note_second(real_bpm)
    # Slides are typically very short (1-2 16th notes)
    max_slide_duration = sixteenth_note * 2

    new_data = []
    new_midi_notes = []

    previous_data = None

    for i, data in enumerate(transcribed_data):
        # Check if previous element exists
        is_same_note = i > 0 and midi_segments[i].note == midi_segments[i - 1].note
        has_breath_pause = False

        if previous_data is not None:
            has_breath_pause = (data.start - previous_data.end) > sixteenth_note

        # Check if current word is a ~ segment (continuation marker)
        current_word_stripped = str(data.word).strip()
        is_tilde_segment = current_word_stripped == "~"

        # Slide detection: Detect short ~ segments with small pitch jumps
        is_potential_slide = False
        if i > 0 and is_tilde_segment:
            duration = data.end - data.start

            # Calculate pitch jump in semitones
            try:
                prev_midi = librosa.note_to_midi(midi_segments[i - 1].note)
                curr_midi = librosa.note_to_midi(midi_segments[i].note)
                semitone_diff = abs(curr_midi - prev_midi)

                # Slide: Short duration AND small pitch jump (1-2 semitones)
                is_potential_slide = (duration <= max_slide_duration and
                                     semitone_diff <= 2 and
                                     semitone_diff > 0)
            except:
                # Ignore slide detection on error
                pass

        # Check if current segment should be merged with previous due to same pitch
        should_merge_same_pitch = False
        if (i > 0 and
            previous_data is not None and
            not is_tilde_segment and  # Not a ~ segment
            is_same_note and
            not has_breath_pause and
            not previous_data.is_word_end):  # Don't merge across word boundaries
            should_merge_same_pitch = True

        should_merge_tilde = (is_tilde_segment and
                             previous_data is not None and
                             (is_same_note or is_potential_slide) and
                             not has_breath_pause)

        if should_merge_tilde:
            new_data[-1].end = data.end
            new_midi_notes[-1].end = data.end

            # For slides: Keep the original note (not the transition note)
            if is_potential_slide and not is_same_note:
                new_midi_notes[-1].note = midi_segments[i - 1].note

            # Take over space and word_end flag from current segment
            # "~ " means end of word - add space to previous segment
            if str(data.word).endswith(" "):
                if not new_data[-1].word.endswith(" "):
                    new_data[-1].word += " "
                if not new_midi_notes[-1].word.endswith(" "):
                    new_midi_notes[-1].word += " "
                new_data[-1].is_word_end = True

        elif should_merge_same_pitch:
            # Merge regular syllable with previous syllable (same pitch)
            new_data[-1].end = data.end
            new_midi_notes[-1].end = data.end

            # Check if current word has space at end before stripping
            has_space = str(data.word).endswith(" ")

            # Concatenate the words (remove trailing space from previous, add current word)
            prev_word = new_data[-1].word.rstrip()
            curr_word = data.word.rstrip()

            # Remove ~ from BOTH previous and current word if present
            if prev_word == "~":
                prev_word = ""
            if curr_word.startswith("~"):
                curr_word = curr_word[1:]

            # Concatenate
            new_data[-1].word = prev_word + curr_word
            new_midi_notes[-1].word = prev_word + curr_word

            # Preserve space at end if current segment had it
            if has_space:
                new_data[-1].word += " "
                new_midi_notes[-1].word += " "

            if data.is_word_end:
                new_data[-1].is_word_end = True
                new_data[-1].is_hyphen = False
            else:
                # Keep hyphen status if either segment was hyphenated
                new_data[-1].is_hyphen = new_data[-1].is_hyphen or data.is_hyphen

        else:
            # Add as new segment
            new_data.append(data)
            new_midi_notes.append(midi_segments[i])

        previous_data = data

    return new_midi_notes, new_data


def create_audio_chunks(process_data):
    if not settings.ignore_audio:
        create_audio_chunks_from_transcribed_data(
            process_data.process_data_paths,
            process_data.transcribed_data)
    else:
        create_audio_chunks_from_ultrastar_data(
            process_data.process_data_paths,
            process_data.parsed_file
        )


def InitProcessData():
    settings.input_file_is_ultrastar_txt = settings.input_file_path.endswith(".txt")
    if settings.input_file_is_ultrastar_txt:
        # Parse Ultrastar txt
        (
            basename,
            settings.output_folder_path,
            audio_file_path,
            ultrastar_class,
            audio_extension,
        ) = parse_ultrastar_txt(settings.input_file_path, settings.output_folder_path)
        process_data = from_ultrastar_txt(ultrastar_class)
        process_data.basename = basename
        process_data.process_data_paths.audio_output_file_path = audio_file_path
        process_data.media_info.audio_extension = audio_extension
        # todo: ignore transcribe
        settings.ignore_audio = True

    elif settings.input_file_path.startswith("https:"):
        # Youtube
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Full Automatic Mode')}")
        process_data = ProcessData()
        (
            process_data.basename,
            settings.output_folder_path,
            process_data.process_data_paths.audio_output_file_path,
            process_data.media_info
        ) = download_from_youtube(settings.input_file_path, settings.output_folder_path,
                                  settings.cookiefile,
                                  use_musicbrainz=settings.metadata_source != "tags")
    else:
        # Audio/Video File
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Full Automatic Mode')}")
        process_data = ProcessData()
        (
            process_data.basename,
            settings.output_folder_path,
            process_data.process_data_paths.audio_output_file_path,
            process_data.media_info,
        ) = infos_from_audio_video_input_file()
    return process_data


def _untimed_vocal(paths, lyrics: Lyrics | None) -> str | None:
    """Keep both clocks on the same vocal track before muting quiet attacks."""
    vocal = getattr(paths, "vocals_audio_file_path", None)
    if (settings.use_separated_vocal and vocal and lyrics and lyrics.lines
            and not any(line.start is not None for line in lyrics.lines) and check_file_exists(vocal)):
        return vocal
    return None


def TranscribeAudio(process_data):
    lyrics = None
    if settings.lyrics_source != "whisper":
        lyrics = GetLyrics(process_data)

    # The transcription is needed even with original line timings: those are made by
    # hand for some release of the song, and the words heard in these vocals are what
    # re-anchors every line to this recording
    paths = process_data.process_data_paths
    untimed = bool(lyrics and lyrics.lines and not any(line.start is not None for line in lyrics.lines))
    transcription_result = transcribe_audio(
        paths.cache_folder_path,
        _untimed_vocal(paths, lyrics) or paths.processing_audio_path,
        initial_prompt=lyrics_prompt(lyrics),
        untimed_lyrics=untimed,
    )

    if process_data.media_info.language is None:
        process_data.media_info.language = settings.language or transcription_result.detected_language

    process_data.transcribed_data = transcription_result.transcribed_data
    origin = "whisper"

    if lyrics is not None:
        # The provider may know the song only in another language (a translation)
        if (lyrics.language and process_data.media_info.language
                and lyrics.language != process_data.media_info.language):
            print(f"{ULTRASINGER_HEAD} Lyrics are in {blue_highlighted(lyrics.language)} but the song is in "
                  f"{blue_highlighted(process_data.media_info.language)}; searching again")
            better = GetLyrics(process_data, language=process_data.media_info.language)
            if better is not None:
                lyrics = better

        segments = segments_from_transcribed_data(process_data.transcribed_data)
        # Building timing windows can drop unheard repeats. The fallback needs
        # the complete original text, not the failed alignment's subset.
        aligned = AlignLyrics(
            process_data, copy.deepcopy(lyrics), fallback_segments=segments,
            language=process_data.media_info.language or lyrics.language,
        )
        if aligned is None:
            aligned = lyrics_on_whisper_times(lyrics, segments)
        if aligned is not None:
            process_data.transcribed_data = aligned
            PostProcessTranscription(process_data, trim_silence=False)
            print(f"Lyrics origin: {lyrics.source}")
            return
        original = [word.word for word in process_data.transcribed_data]
        process_data.transcribed_data = correct_transcription_with_lyrics(
            process_data.transcribed_data, [line.text for line in lyrics.lines]
        )
        if original != [word.word for word in process_data.transcribed_data]:
            origin = f"whisper+{lyrics.source}"

    PostProcessTranscription(process_data)
    print(f"Lyrics origin: {origin}")


def lyrics_prompt(lyrics: Lyrics | None) -> str | None:
    """First lines of the lyrics, used as whisper initial prompt (opt-in)"""

    if lyrics is None or not settings.lyrics_prompt:
        return None

    prompt = " ".join(line.text for line in lyrics.lines[:16]).strip()
    return prompt[:800] if prompt else None


def PostProcessTranscription(process_data, trim_silence: bool = True) -> None:
    """Clean, hyphenate and cut the transcription data to the sung parts

    ``trim_silence`` is disabled for the lyrics alignment: those words were
    already checked against the audio, and cutting them by the muted file drops
    quiet but sung parts (e.g. the bridge of Waka Waka).
    """

    # Todo: Is it really unnecessary?
    remove_unecessary_punctuations(process_data.transcribed_data)
    if settings.hyphenation:
        hyphen_words = hyphenate_each_word(process_data.media_info.language, process_data.transcribed_data)

        if hyphen_words is not None:
            process_data.transcribed_data = add_hyphen_to_data(process_data.transcribed_data, hyphen_words)

    if not trim_silence:
        return

    process_data.transcribed_data = remove_silence_from_transcription_data(
        process_data.process_data_paths.processing_audio_path, process_data.transcribed_data
    )


def GetLyrics(process_data: ProcessData, language: str | None = None) -> Lyrics | None:
    """Get the original lyrics from a file or an online provider"""
    if settings.lyrics_file:
        return load_lyrics_file(settings.lyrics_file, process_data.media_info.language)

    if settings.lyrics_source == "file":
        print(f"{ULTRASINGER_HEAD} {red_highlighted('--lyrics_source file needs --lyrics_file')}")
        return None

    media_info = process_data.media_info
    duration = get_audio_duration(process_data.process_data_paths.processing_audio_path)
    lyrics = fetch_lyrics(media_info.artist, media_info.title, duration, language=language or settings.language)
    if not lyrics and os.path.isfile(settings.input_file_path):
        lyrics = lyrics_from_tags(get_media_tags(settings.input_file_path))
    if not lyrics:
        lyrics = lyrics_ovh(media_info.artist, media_info.title)
    return lyrics


def load_lyrics_file(path: str, language: str | None) -> Lyrics | None:
    """Load lyrics from a plain text or LRC file"""
    if not check_file_exists(path):
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Lyrics file not found:')} {path}")
        return None

    with open(path, "r", encoding=FILE_ENCODING) as file:
        content = file.read()

    lines = parse_lrc(content) if path.lower().endswith(".lrc") else []
    if not lines:
        lines = parse_plain_lyrics(content)

    if not lines:
        return None

    print(f"{ULTRASINGER_HEAD} Using lyrics from file {blue_highlighted(path)} ({len(lines)} lines)")
    return Lyrics(lines=lines, source="file", language=language)


def AlignLyrics(
        process_data: ProcessData,
        lyrics: Lyrics,
        fallback_segments: list[dict] | None,
        language: str | None,
) -> list[TranscribedData] | None:
    """Align the lyrics to the audio, with a cache so reruns are cheap"""

    if language is None:
        return None

    device = "cpu" if settings.force_whisper_cpu else settings.pytorch_device

    # The muted audio helps whisper, but it removes the quiet syllables the aligner
    # needs. Use the mono (denoised, not muted) file when it is available.
    alignment_audio_path = process_data.process_data_paths.processing_audio_path
    mono_audio_path = os.path.join(
        process_data.process_data_paths.cache_folder_path,
        str(process_data.basename) + "_mono.wav",
    )
    if check_file_exists(mono_audio_path):
        alignment_audio_path = mono_audio_path
    alignment_audio_path = _untimed_vocal(process_data.process_data_paths, lyrics) or alignment_audio_path

    cache_path = os.path.join(
        process_data.process_data_paths.cache_folder_path,
        f"lyrics_alignment_{_lyrics_cache_key(lyrics, language, audio_tag(alignment_audio_path))}.json",
    )
    if not settings.skip_cache_transcription and check_file_exists(cache_path):
        print(f"{ULTRASINGER_HEAD} {green_highlighted('cache')} reusing cached aligned lyrics")
        with open(cache_path, "r", encoding=FILE_ENCODING) as file:
            return [TranscribedData.from_dict(item) for item in json.load(file)]

    expected_words = sum(max(1, len(line.text.split())) for line in lyrics.lines)

    aligned = align_lyrics_to_audio(
        lyrics,
        alignment_audio_path,
        language,
        device,
        settings.whisper_align_model,
        fallback_segments,
    )
    if aligned is None:
        return None

    # A provider match can be the right title in the wrong language or version. If
    # barely any word could be placed, the text is not what is sung: keep the
    # transcription instead of writing an almost empty song.
    if expected_words and len(aligned) < 0.5 * expected_words:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Only')} {len(aligned)}/{expected_words} "
              f"{red_highlighted('words of the lyrics could be aligned; checking Whisper timings')}")
        return None

    with open(cache_path, "w", encoding=FILE_ENCODING) as file:
        json.dump([data.to_dict() for data in aligned], file)

    return aligned


LYRIC_TIMING_VERSION = "word-proximity-v6"


def _lyrics_cache_key(lyrics: Lyrics, language: str, audio_tag: str) -> str:
    content = "|".join(line.text for line in lyrics.lines)
    # Untimed lyrics now use decoder timestamps independent of forced alignment.
    mode = "timed" if any(line.start is not None for line in lyrics.lines) else "untimed"
    timing = f"{LYRIC_TIMING_VERSION}-{mode}-verse-boundaries-v2"
    digest = hashlib.sha1(f"{content}|{language}|{audio_tag}|{timing}".encode("utf-8")).hexdigest()
    return f"{lyrics.source}_{audio_tag}_{digest[:12]}"


def audio_tag(path: str | None) -> str:
    """Short marker of the audio used for the alignment (invalidates old caches)"""

    if not path:
        return "unknown"
    if path.endswith("_mono.wav"):
        return "mono"
    if path.endswith("_mute.wav"):
        return "mute"
    return "audio"


def get_audio_duration(path: str) -> float | None:
    try:
        import soundfile
        return float(soundfile.info(path).duration)
    except Exception:
        return None


def segments_from_transcribed_data(transcribed_data: list[TranscribedData]) -> list[dict]:
    """Rebuild whisper-like segments from the word level transcription.

    They are only used to place lyric lines that have no timings of their own.
    """
    segments = []
    current = None

    for data in transcribed_data:
        if current is None or data.start - current["end"] > 0.8:
            current = {"text": "", "start": data.start, "end": data.end, "words": []}
            segments.append(current)

        current["words"].append({"word": data.word, "start": data.start, "end": data.end})
        current["text"] = (current["text"] + " " + data.word.strip()).strip()
        current["end"] = max(current["end"], data.end)

    return segments


def CreateUltraStarTxt(process_data: ProcessData):
    # Move instrumental and vocals
    if settings.create_karaoke and version.parse(settings.format_version.value) < version.parse(
            FormatVersion.V1_1_0.value):
        karaoke_output_path = os.path.join(settings.output_folder_path, process_data.basename + " [Karaoke]." + process_data.media_info.audio_extension)
        convert_audio_format(process_data.process_data_paths.instrumental_audio_file_path, karaoke_output_path)

    if version.parse(settings.format_version.value) >= version.parse(FormatVersion.V1_1_0.value):
        instrumental_output_path = os.path.join(settings.output_folder_path,
                                                process_data.basename + " [Instrumental]." + process_data.media_info.audio_extension)
        convert_audio_format(process_data.process_data_paths.instrumental_audio_file_path, instrumental_output_path)
        vocals_output_path = os.path.join(settings.output_folder_path, process_data.basename + " [Vocals]." + process_data.media_info.audio_extension)
        convert_audio_format(process_data.process_data_paths.vocals_audio_file_path, vocals_output_path)

    # Create Ultrastar txt
    if not settings.ignore_audio:
        ultrastar_file_output = create_ultrastar_txt_from_automation(
            process_data.basename,
            settings.output_folder_path,
            process_data.midi_segments,
            process_data.media_info,
            settings.format_version,
            settings.create_karaoke,
            settings.APP_VERSION,
            settings.max_line_chars,
        )
    else:
        ultrastar_file_output = create_ultrastar_txt_from_midi_segments(
            settings.output_folder_path, settings.input_file_path, process_data.media_info.title,
            process_data.midi_segments
        )

    # Calc Points
    simple_score = None
    accurate_score = None
    if settings.calculate_score:
        simple_score, accurate_score = calculate_score_points(process_data, ultrastar_file_output)

    # Add calculated score to Ultrastar txt
    #Todo: Missing Karaoke
    if simple_score is not None:
        ultrastar_writer.add_score_to_ultrastar_txt(ultrastar_file_output, simple_score)
    return accurate_score, simple_score, ultrastar_file_output


def CreateProcessAudio(process_data) -> str:
    # Set processing audio to cache file
    process_data.process_data_paths.processing_audio_path = os.path.join(
        process_data.process_data_paths.cache_folder_path, process_data.basename + ".wav"
    )
    os_helper.create_folder(process_data.process_data_paths.cache_folder_path)

    # Separate vocal from audio
    audio_separation_folder_path = separate_vocal_from_audio(
        process_data.process_data_paths.cache_folder_path,
        process_data.process_data_paths.audio_output_file_path,
        settings.use_separated_vocal,
        settings.create_karaoke,
        settings.pytorch_device,
        settings.demucs_model,
        settings.skip_cache_vocal_separation
    )
    process_data.process_data_paths.vocals_audio_file_path = os.path.join(audio_separation_folder_path, "vocals.wav")
    process_data.process_data_paths.instrumental_audio_file_path = os.path.join(audio_separation_folder_path,
                                                                                "no_vocals.wav")

    if settings.use_separated_vocal:
        input_path = process_data.process_data_paths.vocals_audio_file_path
    else:
        input_path = process_data.process_data_paths.audio_output_file_path

    # Denoise vocal audio
    denoised_output_path = os.path.join(
        process_data.process_data_paths.cache_folder_path, process_data.basename + "_denoised.wav"
    )
    denoise_vocal_audio(input_path, denoised_output_path, settings.skip_cache_denoise_vocal_audio)

    # Convert to mono audio
    mono_output_path = os.path.join(
        process_data.process_data_paths.cache_folder_path, process_data.basename + "_mono.wav"
    )
    convert_audio_to_mono_wav(denoised_output_path, mono_output_path)

    # Mute silence sections
    mute_output_path = os.path.join(
        process_data.process_data_paths.cache_folder_path, process_data.basename + "_mute.wav"
    )
    mute_no_singing_parts(mono_output_path, mute_output_path)

    # Define the audio file to process
    return mute_output_path


def transcribe_audio(cache_folder_path: str, processing_audio_path: str,
                     initial_prompt: str | None = None, *, untimed_lyrics: bool = False) -> TranscriptionResult:
    """Transcribe audio with AI"""
    transcription_result = None
    whisper_align_model_string = None
    if settings.transcriber == "whisper":
        if not settings.whisper_align_model is None:
            whisper_align_model_string = settings.whisper_align_model.replace("/", "_")
        whisper_device = "cpu" if settings.force_whisper_cpu else settings.pytorch_device
        prompt_key = hashlib.sha1(initial_prompt.encode("utf-8")).hexdigest()[:8] if initial_prompt else None
        transcription_config = f"{settings.transcriber}_{settings.whisper_model.value}_{whisper_device}_{whisper_align_model_string}_{settings.whisper_batch_size}_{settings.whisper_compute_type}_{settings.language}_{prompt_key}"
        if untimed_lyrics:
            transcription_config += f"_{LYRIC_TIMING_VERSION}_{audio_tag(processing_audio_path)}"
        transcription_path = os.path.join(cache_folder_path, f"{transcription_config}.json")
        cached_transcription_available = check_file_exists(transcription_path)
        if settings.skip_cache_transcription or not cached_transcription_available:
            transcription_result = transcribe_with_whisper(
                processing_audio_path,
                settings.whisper_model,
                whisper_device,
                settings.whisper_align_model,
                settings.whisper_batch_size,
                settings.whisper_compute_type,
                settings.language,
                settings.keep_numbers,
                initial_prompt,
                timing_refiner=refine_lyric_clock if untimed_lyrics else None,
            )
            with open(transcription_path, "w", encoding=FILE_ENCODING) as file:
                file.write(transcription_result.to_json())
        else:
            print(f"{ULTRASINGER_HEAD} {green_highlighted('cache')} reusing cached transcribed data")
            with open(transcription_path) as file:
                json = file.read()
                transcription_result = TranscriptionResult.from_json(json)
    else:
        raise NotImplementedError
    return transcription_result


def infos_from_audio_video_input_file() -> tuple[str, str, str, MediaInfo]:
    """Infos from audio/video input file"""
    basename = os.path.basename(settings.input_file_path)
    basename_without_ext = os.path.splitext(basename)[0]

    # Embedded metadata (ID3/container tags) is preferred over the file name, see --metadata_source
    media_tags = {} if settings.metadata_source == "musicbrainz" else get_media_tags(settings.input_file_path)
    # Downloaded files often carry the site name and video suffixes in their tags:
    # "X2Download.com - Morad - Pelele (Letra/Lyrics)" is the track "Pelele"
    tag_artist, tag_title = resolve_tag_metadata(
        media_tags.get("artist") or media_tags.get("album_artist") or "",
        media_tags.get("title") or "",
        basename_without_ext,
    )
    tag_date = media_tags.get("date") or media_tags.get("year")
    tag_genre = media_tags.get("genre")

    artist, title = None, None
    if tag_artist and tag_title:
        # Only complete tags replace the file name as search terms
        artist, title = tag_artist, tag_title
    elif " - " in basename_without_ext:
        artist, title = basename_without_ext.split(" - ", 1)
    else:
        title = basename_without_ext

    if settings.metadata_source == "tags":
        song_info = SongInfo(title=title, artist=artist if artist else "Unknown Artist")
        use_file_tags = True
    else:
        song_info = search_musicbrainz(title, artist)
        # Musicbrainz found nothing: fall back to the embedded tags if available
        use_file_tags = song_info.artist == "Unknown Artist"

    if use_file_tags and (tag_artist or tag_title or tag_date or tag_genre):
        # Each available tag is used on its own, missing ones keep the file name based value
        if tag_artist:
            song_info.artist = tag_artist
        if tag_title:
            song_info.title = tag_title
        if tag_date and song_info.year is None:
            song_info.year = tag_date.split("-")[0].strip()
        if tag_genre and song_info.genres is None:
            song_info.genres = tag_genre
        print(f"{ULTRASINGER_HEAD} Using embedded file tags: Artist={blue_highlighted(song_info.artist)} Title={blue_highlighted(song_info.title)}")

    basename_without_ext = os_helper.sanitize_filename(f"{song_info.artist} - {song_info.title}")

    song_folder_output_path = os.path.join(settings.output_folder_path, basename_without_ext)
    song_folder_output_path = get_unused_song_output_dir(song_folder_output_path)
    os_helper.create_folder(song_folder_output_path)

    extension = os.path.splitext(basename)[1]
    if is_video_file(settings.input_file_path):
        print(f"{ULTRASINGER_HEAD} Video file detected - separating audio and video")

        video_with_audio_basename = f"{basename_without_ext}{extension}"
        video_with_audio_path = os.path.join(song_folder_output_path, video_with_audio_basename)
        os_helper.copy(settings.input_file_path, video_with_audio_path)

        # Separate audio and video
        ultrastar_audio_input_path, final_video_path, audio_ext, video_ext = separate_audio_video(
            video_with_audio_path, basename_without_ext, song_folder_output_path
        )
    else:
        # Audio file
        basename_with_ext = f"{basename_without_ext}{extension}"
        audio_ext = extension.lstrip('.')
        video_ext = None
        os_helper.copy(settings.input_file_path, song_folder_output_path)
        os_helper.rename(
            os.path.join(song_folder_output_path, os.path.basename(settings.input_file_path)),
            os.path.join(song_folder_output_path, basename_with_ext),
        )
        ultrastar_audio_input_path = os.path.join(song_folder_output_path, basename_with_ext)

    # Todo: Read ID3 tags
    if song_info.cover_image_data is not None:
        save_image(song_info.cover_image_data, basename_without_ext, song_folder_output_path)

    return (
        basename_without_ext,
        song_folder_output_path,
        ultrastar_audio_input_path,
        MediaInfo(
            artist=song_info.artist,
            title=song_info.title,
            year=song_info.year,
            genre=song_info.genres,
            cover_url=song_info.cover_url,
            audio_extension=audio_ext,
            video_extension=video_ext
        ),
    )


def pitch_audio(
        process_data_paths: ProcessDataPaths) -> PitchedData:
    """Pitch audio"""

    pitching_config = f"swiftf0_{settings.ignore_audio}"
    pitched_data_path = os.path.join(process_data_paths.cache_folder_path, f"{pitching_config}.json")
    cache_available = check_file_exists(pitched_data_path)

    if settings.skip_cache_pitch_detection or not cache_available:
        pitched_data = get_pitch_with_file(
            process_data_paths.processing_audio_path
        )

        pitched_data_json = pitched_data.to_json()
        with open(pitched_data_path, "w", encoding=FILE_ENCODING) as file:
            file.write(pitched_data_json)
    else:
        print(f"{ULTRASINGER_HEAD} {green_highlighted('cache')} reusing cached pitch data")
        with open(pitched_data_path) as file:
            json = file.read()
            pitched_data = PitchedData.from_json(json)

    return pitched_data


def main(argv: list[str]) -> None:
    """Main function"""
    print_version(settings.APP_VERSION)
    init_settings(argv)
    check_requirements()
    if settings.interactive_mode:
        init_settings_interactive(settings)
    run()
    sys.exit()


def check_requirements() -> None:
    if not settings.force_cpu:
        settings.pytorch_device = check_gpu_support()
    print(f"{ULTRASINGER_HEAD} ----------------------")

    if not is_ffmpeg_available(settings.user_ffmpeg_path):
        print(
            f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} {blue_highlighted('FFmpeg')} {red_highlighted('is not available. Provide --ffmpeg ‘path’ or install FFmpeg with PATH')}")
        sys.exit(1)
    else:
        ffmpeg_path, ffprobe_path = get_ffmpeg_and_ffprobe_paths()
        print(f"{ULTRASINGER_HEAD} {blue_highlighted('FFmpeg')} - using {red_highlighted(ffmpeg_path)}")
        print(f"{ULTRASINGER_HEAD} {blue_highlighted('FFprobe')} - using {red_highlighted(ffprobe_path)}")

    print(f"{ULTRASINGER_HEAD} ----------------------")

def remove_cache_folder(cache_folder_path: str) -> None:
    """Remove cache folder"""
    os_helper.remove_folder(cache_folder_path)


def init_settings(argv: list[str]) -> Settings:
    """Init settings"""
    long, short = arg_options()
    opts, args = getopt.getopt(argv, short, long)
    if len(opts) == 0:
        print_help()
        sys.exit()
    for opt, arg in opts:
        if opt == "-h":
            print_help()
            sys.exit()
        elif opt in ("-i", "--ifile"):
            settings.input_file_path = arg
        elif opt in ("-o", "--ofile"):
            settings.output_folder_path = arg
        elif opt in ("--whisper"):
            settings.transcriber = "whisper"

            #Addition of whisper model choice. Added error handling for unknown models.
            try:
                settings.whisper_model = WhisperModel(arg)
            except ValueError as ve:
                print(f"{ULTRASINGER_HEAD} The model {arg} is not a valid whisper model selection. Please use one of the following models: {blue_highlighted(', '.join([m.value for m in WhisperModel]))}")
                sys.exit()
        elif opt in ("--whisper_align_model"):
            settings.whisper_align_model = arg
        elif opt in ("--whisper_batch_size"):
            settings.whisper_batch_size = int(arg)
        elif opt in ("--whisper_compute_type"):
            settings.whisper_compute_type = arg
        elif opt in ("--keep_numbers"):
            settings.keep_numbers = True
        elif opt in ("--language"):
            settings.language = arg
        elif opt in ("--crepe"):
            settings.crepe_model_capacity = arg
        elif opt in ("--crepe_step_size"):
            settings.crepe_step_size = int(arg)
        elif opt in ("--plot"):
            settings.create_plot = True
        elif opt in ("--midi"):
            settings.create_midi = True
        elif opt in ("--disable_hyphenation"):
            settings.hyphenation = False
        elif opt in ("--disable_separation"):
            settings.use_separated_vocal = False
        elif opt in ("--disable_karaoke"):
            settings.create_karaoke = False
        elif opt in ("--create_audio_chunks"):
            settings.create_audio_chunks = arg
        elif opt in ("--ignore_audio"):
            settings.ignore_audio = True
        elif opt in ("--force_cpu"):
            settings.force_cpu = True
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        elif opt in ("--force_whisper_cpu"):
            settings.force_whisper_cpu = True
        elif opt in ("--force_crepe_cpu"):
            settings.force_crepe_cpu = True
        elif opt in ("--format_version"):
            if arg == FormatVersion.V0_3_0.value:
                settings.format_version = FormatVersion.V0_3_0
            elif arg == FormatVersion.V1_0_0.value:
                settings.format_version = FormatVersion.V1_0_0
            elif arg == FormatVersion.V1_1_0.value:
                settings.format_version = FormatVersion.V1_1_0
            elif arg == FormatVersion.V1_2_0.value:
                settings.format_version = FormatVersion.V1_2_0
            else:
                print(
                    f"{ULTRASINGER_HEAD} {red_highlighted('Error: Format version')} {blue_highlighted(arg)} {red_highlighted('is not supported.')}"
                )
                sys.exit(1)
        elif opt in ("--keep_cache"):
            settings.keep_cache = True
        elif opt in ("--musescore_path"):
            settings.musescore_path = arg
        #Addition of demucs model choice. Work seems to be needed to make sure syntax is same for models. Added error handling for unknown models
        elif opt in ("--demucs"):
            try:
                settings.demucs_model = DemucsModel(arg)
            except ValueError as ve:
                print(f"{ULTRASINGER_HEAD} The model {arg} is not a valid demucs model selection. Please use one of the following models: {blue_highlighted(', '.join([m.value for m in DemucsModel]))}")
                sys.exit()
        elif opt in ("--cookiefile"):
            settings.cookiefile = arg
        elif opt in ("--interactive"):
            settings.interactive_mode = True
        elif opt in ("--quantize_to_key"):
            settings.quantize_to_key = arg
        elif opt in ("--ffmpeg"):
            settings.user_ffmpeg_path = arg
        elif opt in ("--metadata_source"):
            if arg not in ("auto", "tags", "musicbrainz"):
                print(
                    f"{ULTRASINGER_HEAD} {red_highlighted('Error: Metadata source')} {blue_highlighted(arg)} {red_highlighted('is not supported. Use auto|tags|musicbrainz.')}"
                )
                sys.exit(1)
            settings.metadata_source = arg
        elif opt in ("--lyrics_source"):
            if arg not in ("auto", "whisper", "file"):
                print(
                    f"{ULTRASINGER_HEAD} {red_highlighted('Error: Lyrics source')} {blue_highlighted(arg)} {red_highlighted('is not supported. Use auto|whisper|file.')}"
                )
                sys.exit(1)
            settings.lyrics_source = arg
        elif opt in ("--lyrics_file"):
            settings.lyrics_file = arg
        elif opt in ("--lyrics_prompt"):
            settings.lyrics_prompt = True
        elif opt in ("--max_line_chars"):
            settings.max_line_chars = int(arg)
    if settings.output_folder_path == "":
        if settings.input_file_path.startswith("https:"):
            dirname = os.getcwd()
        else:
            dirname = os.path.dirname(settings.input_file_path)
        settings.output_folder_path = os.path.join(dirname, "output")

    return settings


#For convenience, made True/False options into noargs
def arg_options():
    short = "hi:o:amv:"
    long = [
        "ifile=",
        "ofile=",
        "crepe=",
        "crepe_step_size=",
        "demucs=",
        "whisper=",
        "whisper_align_model=",
        "whisper_batch_size=",
        "whisper_compute_type=",
        "language=",
        "plot",
        "midi",
        "disable_hyphenation",
        "disable_separation",
        "disable_karaoke",
        "create_audio_chunks",
        "ignore_audio",
        "force_cpu",
        "force_whisper_cpu",
        "force_crepe_cpu",
        "format_version=",
        "keep_cache",
        "musescore_path=",
        "keep_numbers",
        "quantize_to_key",
        "interactive",
        "cookiefile=",
        "ffmpeg=",
        "metadata_source=",
        "lyrics_source=",
        "lyrics_file=",
        "lyrics_prompt",
        "max_line_chars="
    ]
    return long, short

if __name__ == "__main__":
    main(sys.argv[1:])
