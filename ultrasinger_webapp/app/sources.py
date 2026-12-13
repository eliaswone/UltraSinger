"""Resolve media from links or RSS without importing the engine."""

import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlparse

import feedparser
import httpx

from . import config


class SourceError(ValueError):
    pass


def validate_url(url: str, *, allow_http: bool = False) -> str:
    url = url.strip()
    parsed = urlparse(url)
    schemes = {"https", "http"} if allow_http else {"https"}
    if parsed.scheme not in schemes or not parsed.hostname:
        raise SourceError("Expected a valid HTTPS URL")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror as exc:
        raise SourceError("The host could not be resolved") from exc
    if not all(ipaddress.ip_address(info[4][0]).is_global for info in infos):
        raise SourceError("Private network URLs are not supported")
    return url


MAX_FEED = 4 * 1024 * 1024


def parse_feed(url: str) -> dict:
    validate_url(url, allow_http=True)
    data = bytearray()
    try:
        with httpx.stream("GET", url, timeout=20) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                if len(data) + len(chunk) > MAX_FEED:
                    raise SourceError("RSS exceeds 4 MiB")
                data.extend(chunk)
    except httpx.HTTPError as exc:
        raise SourceError("Cannot read the feed. Try importing an XML file.") from exc
    return parse_contents(bytes(data))


def parse_contents(data: bytes) -> dict:
    if len(data) > MAX_FEED:
        raise SourceError("RSS exceeds 4 MiB")
    parsed = feedparser.parse(data)
    if parsed.bozo and not parsed.entries:
        raise SourceError("Expected an RSS or Atom file")
    items = []
    for entry in parsed.entries:
        for link in entry.get("links", []):
            url = link.get("href", "")
            if (
                link.get("type", "").startswith("audio/")
                or Path(urlparse(url).path).suffix.lower() in config.AUDIO_EXT
            ):
                items.append({"title": entry.get("title") or url, "audio_url": url})
                break
        if len(items) >= config.MAX_RSS_ITEMS:
            break
    return {"feed_title": parsed.feed.get("title", "RSS"), "items": items}


async def download_to(url: str, dest: Path, max_mb: int) -> None:
    total = 0
    async with httpx.AsyncClient(timeout=30) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            with dest.open("wb") as fh:
                async for chunk in response.aiter_bytes(1024 * 1024):
                    total += len(chunk)
                    if total > max_mb * 1024 * 1024:
                        raise SourceError(f"File exceeds {max_mb} MB")
                    fh.write(chunk)
