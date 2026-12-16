"""Readable timestamped paragraphs from Whisper's segment boundaries."""

import math
import re

TIMESTAMP_INTERVAL_SECONDS = 30
TIMESTAMP_PREFIX = re.compile(r"^(\[\d{2,}:\d{2}:\d{2}\])(?:\s+|$)")
_SENTENCE_END = re.compile(r"""[.!?…]["'”’»\)\]]*$""")
# Previous cache files stored Python tuples, optionally wrapped at 80 columns.
# Match whitespace inside tuples too, because wrapping could split a tuple.
_LEGACY_NUMBER = r"(?:None|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:inf|nan))"
_LEGACY_SEGMENT = re.compile(
    rf"(?<!\S)\(\s*({_LEGACY_NUMBER})\s*,\s*{_LEGACY_NUMBER}\s*\)\s*:\s*"
)


def _valid_start(value):
    """Return a real non-negative start time, or None without inventing one."""
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _timestamp(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"[{hours:02d}:{minutes:02d}:{seconds:02d}]"


def format_timestamped_chunks(chunks):
    """Group adjacent chunks into paragraphs, preserving all segment text.

    Start a new paragraph at the next known segment start at least 30 seconds
    after the current paragraph, provided the preceding chunk ends a sentence.
    Never estimate times inside a segment or split a sentence to meet the interval.
    An unknown end time is harmless; unknown starts cannot create timestamps.
    """
    paragraphs = []
    words = []
    paragraph_start = None
    last_start = None
    has_timestamp = False

    def flush():
        if words:
            prefix = _timestamp(paragraph_start) + " " if paragraph_start is not None else ""
            paragraphs.append(prefix + " ".join(words))
            words.clear()

    for chunk in chunks or ():
        text = " ".join((chunk.get("text") or "").split())
        if not text:
            continue
        times = chunk.get("timestamp")
        start = _valid_start(times[0]) if isinstance(times, (list, tuple)) and times else None
        if start is not None:
            # Do not create backwards timestamps from anomalous engine output.
            if last_start is not None and start < last_start:
                start = None
            else:
                last_start = start

        if start is not None and (
            paragraph_start is None
            or (start - paragraph_start >= TIMESTAMP_INTERVAL_SECONDS
                and words and _SENTENCE_END.search(words[-1]))
        ):
            flush()
            paragraph_start = start
            has_timestamp = True
        words.append(text)

    flush()
    # With no usable time information, the document uses its existing raw
    # transcription fallback rather than presenting invented timestamps.
    return "\n\n".join(paragraphs) if has_timestamp else ""


def upgrade_cached_timestamps(content):
    """Convert the old tuple notation without needing to transcribe again.

    Current cache files already contain readable paragraphs. Only recognise
    legacy data when it begins with a timestamp tuple.
    """
    content = (content or "").strip()
    if not _LEGACY_SEGMENT.match(content):
        return content

    matches = list(_LEGACY_SEGMENT.finditer(content))
    chunks = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        chunks.append({
            "timestamp": (match.group(1), None),
            "text": content[match.end():end],
        })
    return format_timestamped_chunks(chunks)
