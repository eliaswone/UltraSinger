"""Pydantic models and the option whitelist that maps to UltraSinger CLI flags."""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import storage


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobOptions(BaseModel):
    """Only these keys reach the engine. Anything else is rejected (422)."""

    model_config = ConfigDict(extra="forbid")

    whisper: Optional[str] = None
    demucs: Optional[str] = None
    language: Optional[str] = None
    force_cpu: bool = False
    midi: bool = False
    plot: bool = False
    disable_separation: bool = False
    disable_karaoke: bool = False
    disable_hyphenation: bool = False
    keep_numbers: bool = False
    keep_cache: bool = False
    format_version: Optional[str] = None
    max_line_chars: Optional[int] = Field(None, ge=10, le=200)
    metadata_source: Optional[str] = None
    lyrics_source: Literal["auto", "whisper", "file"] = "auto"
    lyrics_prompt: bool = False
    output_folder: Optional[str] = Field(None, max_length=1024)

    @field_validator("output_folder")
    @classmethod
    def validate_output_folder(cls, value: str | None) -> str | None:
        if not value or not value.strip():
            return None
        storage.export_directory(value.strip())
        return value.strip()

    def to_argv(self) -> list[str]:
        argv: list[str] = []
        if self.whisper:
            argv += ["--whisper", self.whisper]
        if self.demucs:
            argv += ["--demucs", self.demucs]
        if self.language:
            argv += ["--language", self.language]
        if self.force_cpu:
            argv.append("--force_cpu")
        if self.midi:
            argv.append("--midi")
        if self.plot:
            argv.append("--plot")
        if self.disable_separation:
            argv.append("--disable_separation")
        if self.disable_karaoke:
            argv.append("--disable_karaoke")
        if self.disable_hyphenation:
            argv.append("--disable_hyphenation")
        if self.keep_numbers:
            argv.append("--keep_numbers")
        if self.keep_cache:
            argv.append("--keep_cache")
        if self.format_version:
            argv += ["--format_version", self.format_version]
        if self.max_line_chars:
            argv += ["--max_line_chars", str(self.max_line_chars)]
        if self.metadata_source:
            argv += ["--metadata_source", self.metadata_source]
        argv += ["--lyrics_source", self.lyrics_source]
        if self.lyrics_prompt:
            argv.append("--lyrics_prompt")
        return argv


class UrlRequest(BaseModel):
    urls: list[str]
    options: Optional[JobOptions] = None


class RssPreviewRequest(BaseModel):
    url: str


class RssItem(BaseModel):
    title: str
    audio_url: str


class RssJobRequest(BaseModel):
    items: list[RssItem]
    options: Optional[JobOptions] = None
