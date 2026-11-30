"""Video I/O, ffprobe helpers, capture wrappers, and atomic file ops.

Extracted from processor.py as part of RFP-L-1. Holds every helper that
touches the filesystem or shells out to ffmpeg/ffprobe but is not part
of the per-frame inpainting pipeline:

- ``_open_capture``: dispatch entry point used by ``SubtitleRemover``.
  Routes directories to ``_FrameSequenceCapture``, trusted ``.vpy`` input
  to the VapourSynth bridge when ``VSR_VAPOURSYNTH=1``, and NVIDIA users
  to PyNvVideoCodec when opted in.
- ``_FrameSequenceCapture`` / ``_PrefetchReader`` /
  ``_LosslessIntermediateWriter``: cv2.VideoCapture-shaped adapters.
- ffprobe helpers (codec banner, audio stream count, duration,
  keyframe set, interlace probe).
- Atomic output helpers (``_allocate_temp_output_path`` etc.).

The module imports ``backend.processor`` symbols lazily where needed
(e.g. the registry-import dance) to avoid a top-level cycle.
"""

from __future__ import annotations

import json
import bisect
import errno
from fractions import Fraction
import hashlib
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from backend.safe_image import safe_imread, safe_imwrite
from backend.subprocess_policy import (
    popen_process,
    run_process,
    terminate_process,
)

logger = logging.getLogger(__name__)


def _fraction_from_value(value, *, default: Fraction = Fraction(0, 1),
                         allow_negative: bool = True) -> Fraction:
    """Parse an ffmpeg number without routing it through binary float math."""
    if isinstance(value, Fraction):
        result = value
    else:
        text = str(value or "").strip()
        if not text or text.lower() in {"n/a", "na", "none", "nan", "inf", "-inf"}:
            return default
        try:
            result = Fraction(text)
        except (TypeError, ValueError, ZeroDivisionError):
            return default
    if not allow_negative and result <= 0:
        return default
    return result


def _normalize_time_base(
    numerator: object,
    denominator: object,
    *,
    fallback_seconds: object = 0.0,
) -> tuple[int, int]:
    """Return a reduced positive rational seconds-per-tick time base."""
    try:
        num = int(numerator)
        den = int(denominator)
    except (TypeError, ValueError, OverflowError):
        num, den = 0, 0
    if num <= 0 or den <= 0:
        fallback = _fraction_from_value(
            fallback_seconds, default=Fraction(1, 1_000_000),
            allow_negative=False)
        if fallback <= 0:
            fallback = Fraction(1, 1_000_000)
        num, den = fallback.numerator, fallback.denominator
    value = Fraction(num, den)
    return value.numerator, value.denominator


def _parse_ffmpeg_rational(
    value: object,
    *,
    default: tuple[int, int] = (0, 1),
    allow_negative: bool = False,
) -> tuple[int, int]:
    """Parse ``N/D`` or decimal ffmpeg metadata into reduced integers."""
    parsed = _fraction_from_value(
        value,
        default=Fraction(default[0], default[1]),
        allow_negative=allow_negative,
    )
    if not allow_negative and parsed <= 0:
        return default
    if parsed.denominator == 0:
        return default
    return parsed.numerator, parsed.denominator


def _round_fraction_to_int(value: Fraction) -> int:
    """Round a rational to the nearest integer, halfway away from zero."""
    if value >= 0:
        return (value.numerator * 2 + value.denominator) // (
            2 * value.denominator)
    positive = -value
    return -((positive.numerator * 2 + positive.denominator) // (
        2 * positive.denominator))


def _seconds_to_ticks(
    seconds: object,
    time_base_num: int,
    time_base_den: int,
) -> int:
    """Convert seconds to nearest source ticks exactly once at a boundary."""
    seconds_fraction = _fraction_from_value(seconds)
    if time_base_num <= 0 or time_base_den <= 0:
        return 0
    return _round_fraction_to_int(
        seconds_fraction * time_base_den / time_base_num)


def _ticks_to_seconds(ticks: int, time_base_num: int, time_base_den: int) -> float:
    if time_base_num <= 0 or time_base_den <= 0:
        return 0.0
    return float(Fraction(int(ticks) * time_base_num, time_base_den))


def _fraction_to_decimal(value: Fraction, places: int = 15) -> str:
    """Format a rational for a tool boundary with bounded decimal error."""
    return f"{float(value):.{int(places)}f}".rstrip("0").rstrip(".") or "0"


def timing_ticks_digest(
    timestamp_ticks: List[int], duration_ticks: List[int]
) -> str:
    """Hash the canonical tick arrays without a lossy decimal projection."""
    digest = hashlib.sha256()
    for label, values in ((b"t", timestamp_ticks), (b"d", duration_ticks)):
        digest.update(label)
        digest.update(b":")
        for value in values:
            digest.update(str(int(value)).encode("ascii"))
            digest.update(b",")
        digest.update(b";")
    return digest.hexdigest()


@dataclass
class VideoFrameTiming:
    """Presentation timing for a decoded video stream.

    Timestamps are normalized so the first decoded frame starts at zero;
    durations are derived from the next presentation timestamp wherever
    possible.  The structure is intentionally codec-independent so OpenCV,
    checkpoint PNGs, SRT/NLE exporters, and ffmpeg encoding share one clock.
    """

    timestamps: List[float] = field(default_factory=list)
    durations: List[float] = field(default_factory=list)
    time_base: float = 0.0
    average_fps: float = 0.0
    source_start: float = 0.0
    is_vfr: bool = False
    # These integer fields are the canonical clock. The float fields above
    # remain as compatibility/display views for older callers and manifests.
    timestamp_ticks: Optional[List[int]] = None
    duration_ticks: Optional[List[int]] = None
    time_base_num: int = 0
    time_base_den: int = 1
    source_start_ticks: Optional[int] = None
    stream_start_ticks: Optional[int] = None
    anomalies: List[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        base_num, base_den = _normalize_time_base(
            self.time_base_num,
            self.time_base_den,
            fallback_seconds=self.time_base,
        )
        self.time_base_num = base_num
        self.time_base_den = base_den
        if self.timestamp_ticks is None:
            self.timestamp_ticks = [
                _seconds_to_ticks(value, base_num, base_den)
                for value in self.timestamps
            ]
        else:
            self.timestamp_ticks = [int(value) for value in self.timestamp_ticks]
        if self.duration_ticks is None:
            self.duration_ticks = [
                _seconds_to_ticks(value, base_num, base_den)
                for value in self.durations
            ]
        else:
            self.duration_ticks = [int(value) for value in self.duration_ticks]
        if self.source_start_ticks is None:
            self.source_start_ticks = _seconds_to_ticks(
                self.source_start, base_num, base_den)
        else:
            self.source_start_ticks = int(self.source_start_ticks)
        self.time_base = _ticks_to_seconds(1, base_num, base_den)
        self.timestamps = [
            _ticks_to_seconds(value, base_num, base_den)
            for value in self.timestamp_ticks
        ]
        self.durations = [
            _ticks_to_seconds(value, base_num, base_den)
            for value in self.duration_ticks
        ]
        self.source_start = _ticks_to_seconds(
            self.source_start_ticks, base_num, base_den)
        if self.stream_start_ticks is None:
            self.stream_start_ticks = int(self.source_start_ticks)
        else:
            self.stream_start_ticks = int(self.stream_start_ticks)
        self.anomalies = [dict(item) for item in (self.anomalies or [])]

    @property
    def frame_count(self) -> int:
        return len(self.timestamp_ticks or [])

    @property
    def time_base_numerator(self) -> int:
        return int(self.time_base_num)

    @property
    def time_base_denominator(self) -> int:
        return int(self.time_base_den)

    @property
    def duration(self) -> float:
        if not self.timestamp_ticks:
            return 0.0
        tail = self.duration_ticks[-1] if self.duration_ticks else 0
        return max(0.0, _ticks_to_seconds(
            self.timestamp_ticks[-1] + tail,
            self.time_base_num,
            self.time_base_den,
        ))

    @property
    def total_duration_ticks(self) -> int:
        if not self.timestamp_ticks:
            return 0
        tail = self.duration_ticks[-1] if self.duration_ticks else 0
        return max(0, int(self.timestamp_ticks[-1]) + int(tail))

    def frame_time_ticks(self, index: int, fallback_fps: float = 30.0) -> int:
        if 0 <= int(index) < len(self.timestamp_ticks or []):
            return int(self.timestamp_ticks[int(index)])
        rate = self.average_fps if self.average_fps > 0 else fallback_fps
        fallback_seconds = int(index) / max(rate, 1e-6)
        return _seconds_to_ticks(
            fallback_seconds, self.time_base_num, self.time_base_den)

    def frame_duration_ticks(self, index: int, fallback_fps: float = 30.0) -> int:
        if 0 <= int(index) < len(self.duration_ticks or []):
            return int(self.duration_ticks[int(index)])
        rate = self.average_fps if self.average_fps > 0 else fallback_fps
        return max(1, _seconds_to_ticks(
            1.0 / max(rate, 1e-6), self.time_base_num, self.time_base_den))

    def frame_time_fraction(self, index: int, fallback_fps: float = 30.0) -> Fraction:
        return Fraction(
            self.frame_time_ticks(index, fallback_fps) * self.time_base_num,
            self.time_base_den,
        )

    def frame_duration_fraction(
        self, index: int, fallback_fps: float = 30.0
    ) -> Fraction:
        return Fraction(
            self.frame_duration_ticks(index, fallback_fps) * self.time_base_num,
            self.time_base_den,
        )

    def frame_time(self, index: int, fallback_fps: float = 30.0) -> float:
        return max(0.0, _ticks_to_seconds(
            self.frame_time_ticks(index, fallback_fps),
            self.time_base_num,
            self.time_base_den,
        ))

    def frame_duration(self, index: int, fallback_fps: float = 30.0) -> float:
        return max(0.0, _ticks_to_seconds(
            self.frame_duration_ticks(index, fallback_fps),
            self.time_base_num,
            self.time_base_den,
        ))

    def frame_range(
        self,
        start_seconds: float,
        end_seconds: float,
        total_frames: int,
    ) -> Tuple[int, int]:
        limit = min(max(0, int(total_frames)), self.frame_count)
        if limit <= 0:
            return 0, 0
        values = (self.timestamp_ticks or [])[:limit]
        def _target_ticks(seconds: float) -> Fraction:
            seconds_fraction = _fraction_from_value(seconds)
            return max(Fraction(0, 1), seconds_fraction) * (
                Fraction(self.time_base_den, self.time_base_num))
        start_value = _fraction_from_value(start_seconds)
        end_value = _fraction_from_value(end_seconds)
        start = (
            bisect.bisect_left(values, _target_ticks(start_value))
            if start_value > 0 else 0
        )
        end = (
            bisect.bisect_left(values, _target_ticks(end_value))
            if end_value > 0 else limit
        )
        # Clamp to [0, limit], not [0, limit-1]. A start at or past the last
        # timestamp is an empty window; squeezing it onto the last frame
        # would process one unexpected frame instead of failing closed.
        start = min(max(0, start), limit)
        end = min(max(0, end), limit)
        return start, end

    def range_durations(
        self,
        start_frame: int,
        end_frame: int,
        fallback_fps: float = 30.0,
    ) -> List[float]:
        return [
            self.frame_duration(index, fallback_fps)
            for index in range(max(0, start_frame), max(0, end_frame))
        ]

    def range_duration_ticks(self, start_frame: int, end_frame: int) -> List[int]:
        return [
            self.frame_duration_ticks(index)
            for index in range(max(0, start_frame), max(0, end_frame))
        ]

    def checkpoint_metadata(
        self,
        start_frame: int,
        end_frame: int,
        next_frame: int = 0,
    ) -> dict:
        """Return compact exact-clock data for a pause checkpoint."""
        start = max(0, int(start_frame))
        end = min(self.frame_count, max(start, int(end_frame)))
        cursor = min(max(0, int(next_frame)), max(0, end - start))
        next_index = start + cursor
        next_timestamp = (
            self.frame_time_ticks(next_index)
            if next_index < end else self.total_duration_ticks
        )
        next_duration = (
            self.frame_duration_ticks(next_index)
            if next_index < end else 0
        )
        return {
            "schema": "vsr.frame_timing.v2",
            "time_base_num": int(self.time_base_num),
            "time_base_den": int(self.time_base_den),
            "source_start_ticks": int(self.source_start_ticks or 0),
            "stream_start_ticks": int(self.stream_start_ticks or 0),
            "start_frame": start,
            "end_frame": end,
            "next_frame_timestamp_ticks": int(next_timestamp),
            "next_frame_duration_ticks": int(next_duration),
            "timestamp_ticks_sha256": timing_ticks_digest(
                list(self.timestamp_ticks[start:end]),
                list(self.duration_ticks[start:end]),
            ),
        }

    def report(self) -> dict:
        return {
            "mode": "vfr" if self.is_vfr else "cfr",
            "frame_count": self.frame_count,
            "duration_seconds": round(self.duration, 9),
            "time_base_seconds": round(max(0.0, self.time_base), 12),
            "time_base_num": int(self.time_base_num),
            "time_base_den": int(self.time_base_den),
            "time_base": {
                "num": int(self.time_base_num),
                "den": int(self.time_base_den),
            },
            "source_start_ticks": int(self.source_start_ticks or 0),
            "stream_start_ticks": int(self.stream_start_ticks or 0),
            "timing_anomaly_count": len(self.anomalies),
            "timing_anomalies": [dict(item) for item in self.anomalies],
            "average_fps": round(max(0.0, self.average_fps), 6),
        }


class MediaInputError(ValueError):
    """User-actionable media input failure.

    These errors are expected support cases, not programmer failures. Keep
    the public message calm and concise; the detailed ffprobe/OpenCV text is
    retained for debug logs only.
    """

    def __init__(
        self,
        user_message: str,
        *,
        reason: str,
        path: str,
        detail: str = "",
    ):
        super().__init__(user_message)
        self.user_message = user_message
        self.reason = reason
        self.path = path
        self.detail = detail


class MediaWriteError(RuntimeError):
    """Intermediate/frame-sequence writer failure that must fail closed.

    A partially written intermediate (timed-out or nonzero-exit FFV1 pass) or a
    frame image that never reached disk must never be treated as a complete
    result. Raising a typed error here keeps the caller from advancing frame or
    checkpoint state and from promoting the partial output.
    """

    def __init__(
        self,
        user_message: str,
        *,
        reason: str,
        path: str,
        detail: str = "",
    ):
        super().__init__(user_message)
        self.user_message = user_message
        self.reason = reason
        self.path = path
        self.detail = detail


_CORRUPT_VIDEO_MARKERS = (
    "invalid data",
    "moov atom not found",
    "end of file",
    "eof",
    "truncated",
    "partial file",
    "could not find codec parameters",
    "header damaged",
)


def _clean_probe_error(stderr: str) -> str:
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    return " | ".join(lines)[-600:]


def _looks_corrupt_or_truncated(stderr: str) -> bool:
    text = (stderr or "").lower()
    return any(marker in text for marker in _CORRUPT_VIDEO_MARKERS)


def _probe_video_stream_status(path: str) -> dict:
    """Return a small ffprobe status payload for input validation."""
    if shutil.which("ffprobe") is None:
        return {
            "available": False,
            "ok": None,
            "hasVideo": None,
            "codec": "",
            "width": None,
            "height": None,
            "error": "",
        }
    try:
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height",
            "-of", "json", path,
        ]
        result = run_process(cmd, capture_output=True, text=True, timeout=20)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {
            "available": True,
            "ok": False,
            "hasVideo": None,
            "codec": "",
            "width": None,
            "height": None,
            "error": str(exc),
        }
    error = _clean_probe_error(result.stderr)
    if result.returncode != 0:
        return {
            "available": True,
            "ok": False,
            "hasVideo": None,
            "codec": "",
            "width": None,
            "height": None,
            "error": error,
        }
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        return {
            "available": True,
            "ok": False,
            "hasVideo": None,
            "codec": "",
            "width": None,
            "height": None,
            "error": f"ffprobe returned invalid JSON: {exc}",
        }
    streams = payload.get("streams") if isinstance(payload, dict) else None
    stream = streams[0] if isinstance(streams, list) and streams else {}
    return {
        "available": True,
        "ok": True,
        "hasVideo": bool(stream),
        "codec": str(stream.get("codec_name") or "") if isinstance(stream, dict) else "",
        "width": stream.get("width") if isinstance(stream, dict) else None,
        "height": stream.get("height") if isinstance(stream, dict) else None,
        "error": error,
    }


def _invalid_container_error(path: str, detail: str = "") -> MediaInputError:
    if _looks_corrupt_or_truncated(detail):
        return MediaInputError(
            "The selected video appears corrupt or incomplete. Re-download, "
            "remux, or convert it before retrying.",
            reason="corrupt_or_truncated",
            path=path,
            detail=detail,
        )
    return MediaInputError(
        "The selected file is not a readable video container. Convert it to a "
        "standard MP4 or MKV before retrying.",
        reason="invalid_container",
        path=path,
        detail=detail,
    )


def _validate_video_input_file(path: str) -> None:
    """Reject common bad media inputs before decode/temporary outputs start."""
    source = Path(path)
    if source.is_dir():
        return
    try:
        size = source.stat().st_size
    except OSError as exc:
        raise MediaInputError(
            "The selected video could not be read. Check that the file still "
            "exists and that you have permission to open it.",
            reason="unreadable",
            path=path,
            detail=str(exc),
        ) from exc
    if size <= 0:
        raise MediaInputError(
            "The selected video is empty. Choose a non-empty video file.",
            reason="empty_file",
            path=path,
        )
    status = _probe_video_stream_status(path)
    if status["available"] and status["ok"] is False:
        raise _invalid_container_error(path, str(status.get("error") or ""))
    if status["available"] and status["hasVideo"] is False:
        raise MediaInputError(
            "No video stream was found in the selected file.",
            reason="no_video_stream",
            path=path,
            detail=str(status.get("error") or ""),
        )


def _video_capture_open_error(path: str, decode_path: str) -> MediaInputError:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        return MediaInputError(
            "Reading video needs FFmpeg 9.0.1 or newer. Install it (for "
            "example with `winget install ffmpeg`) and retry. Still images "
            "work without it.",
            reason="ffmpeg_missing",
            path=path,
            detail="ffmpeg and ffprobe must both be on PATH",
        )
    status = _probe_video_stream_status(decode_path)
    if status["available"] and status["ok"] is False:
        return _invalid_container_error(path, str(status.get("error") or ""))
    if status["available"] and status["hasVideo"] is False:
        return MediaInputError(
            "No video stream was found in the selected file.",
            reason="no_video_stream",
            path=path,
            detail=str(status.get("error") or ""),
        )
    codec = str(status.get("codec") or "").strip()
    codec_label = f" ({codec})" if codec else ""
    return MediaInputError(
        "This video uses a codec this build cannot decode"
        f"{codec_label}. Convert it to H.264 or H.265 MP4 and retry.",
        reason="unsupported_codec",
        path=path,
        detail=str(status.get("error") or ""),
    )


def _invalid_video_dimensions_error(path: str, width: int, height: int) -> MediaInputError:
    return MediaInputError(
        "The selected video reports invalid dimensions. Remux or convert it "
        "before retrying.",
        reason="invalid_dimensions",
        path=path,
        detail=f"{width}x{height}",
    )


def _video_decode_error(path: str, decoded_frames: int, expected_frames: int) -> MediaInputError:
    if decoded_frames <= 0:
        return MediaInputError(
            "No video frames could be decoded from the selected file.",
            reason="no_decodable_frames",
            path=path,
            detail=f"expected at least {expected_frames} frame(s)",
        )
    return MediaInputError(
        "The video ended before all expected frames could be decoded. The file "
        "may be truncated or damaged.",
        reason="truncated_decode",
        path=path,
        detail=f"decoded {decoded_frames} of {expected_frames} frame(s)",
    )


def _terminate_subprocess(proc: subprocess.Popen, timeout: float = 2.0) -> None:
    """Terminate a subprocess, escalating to kill when it ignores shutdown."""
    terminate_process(proc, timeout=timeout)


def _run_subprocess_checked(
    cmd: List[str],
    *,
    timeout: float,
    on_process: Optional[Callable[[Optional[subprocess.Popen]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> None:
    """Run a command like subprocess.run(..., check=True, capture_output=True).

    The Popen handle is exposed while active so GUI shutdown can terminate
    long ffmpeg jobs instead of waiting for the timeout budget.
    """
    run_process(
        cmd,
        capture_output=True,
        timeout=timeout,
        check=True,
        on_process=on_process,
        cancel_check=cancel_check,
    )


# ---------------------------------------------------------------------------
# ffprobe helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubtitleStreamInfo:
    index: int
    codec_name: str = ""
    language: str = ""
    title: str = ""
    default: bool = False
    forced: bool = False


def _probe_codec_for_log(path: str) -> Optional[str]:
    """RM-74: read the video codec for the diagnostic log banner."""
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=codec_name,width,height,r_frame_rate',
            '-of', 'csv=p=0', path,
        ]
        result = run_process(cmd, capture_output=True, text=True, timeout=15)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().splitlines()[0]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def probe_video_fps(path: str) -> Optional[float]:
    """Return the source video frame rate, or ``None`` when it cannot be read.

    Uses ffprobe ``avg_frame_rate`` (falling back to ``r_frame_rate``),
    which reports the true rate for 25/30/50/60 fps and VFR sources. There is
    no OpenCV fallback: its embedded FFmpeg predates the reviewed security
    floor (RM-348). Callers that need a concrete rate should treat ``None``
    as "probe failed" and log before substituting a default -- a silently
    wrong fps mis-maps every timecode->frame conversion.
    """
    if not Path(path).is_dir() and shutil.which("ffprobe") is not None:
        try:
            cmd = [
                'ffprobe', '-v', 'error', '-select_streams', 'v:0',
                '-show_entries', 'stream=avg_frame_rate,r_frame_rate',
                '-of', 'json', path,
            ]
            result = run_process(cmd, capture_output=True, text=True, timeout=15)
            if result.returncode == 0 and result.stdout.strip():
                streams = (json.loads(result.stdout).get("streams") or [])
                stream = streams[0] if streams and isinstance(streams[0], dict) else {}
                fps = _parse_ffmpeg_ratio(stream.get("avg_frame_rate"), 0.0)
                if fps <= 0:
                    fps = _parse_ffmpeg_ratio(stream.get("r_frame_rate"), 0.0)
                if fps > 0:
                    return fps
        except (
            FileNotFoundError,
            subprocess.TimeoutExpired,
            json.JSONDecodeError,
            OSError,
            ValueError,
        ) as exc:
            logger.debug("ffprobe fps probe failed for %s: %s", path, exc)
    return None


def _probe_audio_stream_count(path: str) -> int:
    """B-4: count audio streams via ffprobe; default to 1 on failure."""
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'a',
            '-show_entries', 'stream=index',
            '-of', 'csv=p=0', path,
        ]
        result = run_process(cmd, capture_output=True, text=True, timeout=20)
        if result.returncode == 0:
            lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
            return max(1, len(lines))
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return 1


def _probe_subtitle_streams(path: str) -> List[SubtitleStreamInfo]:
    """Return embedded subtitle stream metadata via ffprobe JSON output."""
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 's',
            '-show_entries',
            'stream=index,codec_name,codec_type:stream_tags=language,title:'
            'stream_disposition=default,forced',
            '-of', 'json', path,
        ]
        result = run_process(cmd, capture_output=True, text=True, timeout=20)
        if result.returncode != 0:
            if result.stderr:
                logger.debug(
                    f"ffprobe subtitle stream probe stderr: "
                    f"{result.stderr.strip()[:400]}"
                )
            return []
        payload = json.loads(result.stdout or "{}")
        streams = payload.get("streams", [])
        if not isinstance(streams, list):
            return []
        parsed: List[SubtitleStreamInfo] = []
        for stream in streams:
            if not isinstance(stream, dict):
                continue
            try:
                index = int(stream.get("index"))
            except (TypeError, ValueError):
                continue
            tags = stream.get("tags") if isinstance(stream.get("tags"), dict) else {}
            disposition = (
                stream.get("disposition")
                if isinstance(stream.get("disposition"), dict)
                else {}
            )
            parsed.append(SubtitleStreamInfo(
                index=index,
                codec_name=str(stream.get("codec_name") or ""),
                language=str(tags.get("language") or ""),
                title=str(tags.get("title") or ""),
                default=_ffprobe_bool(disposition.get("default")),
                forced=_ffprobe_bool(disposition.get("forced")),
            ))
        return parsed
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return []


def _ffprobe_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _probe_duration_seconds(path: str) -> float:
    """F-6: container duration in seconds via ffprobe, 0.0 on failure."""
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1', path,
        ]
        result = run_process(cmd, capture_output=True, text=True, timeout=20)
        if result.returncode == 0:
            return max(0.0, float(result.stdout.strip()))
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return 0.0


def _parse_ffmpeg_ratio(value, default: float = 0.0) -> float:
    text = str(value or "").strip()
    try:
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            denominator_value = float(denominator)
            if denominator_value == 0:
                return default
            result = float(numerator) / denominator_value
        else:
            result = float(text)
    except (TypeError, ValueError, ZeroDivisionError):
        return default
    return result if np.isfinite(result) and result > 0 else default


def _parse_frame_timing_csv(text: str) -> List[dict]:
    """Turn `-of csv=p=0` frame rows into the dicts the parser below expects.

    Named compact rows are the production format because ffprobe does not
    guarantee that ``-show_entries`` preserves request order. Positional rows
    remain accepted for old tests and callers: six columns use the FFmpeg 9
    duration fields followed by packet-duration fallbacks, while four or fewer
    retain the historical packet-duration layout. ffprobe writes ``N/A`` for
    unknown values, which the caller keeps as an explicit timing anomaly.
    """
    frames: List[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|") if "|" in line else line.split(",")
        if any("=" in part for part in parts):
            record = {}
            for part in parts:
                if "=" not in part:
                    continue
                key, value = part.split("=", 1)
                record[key.strip()] = value.strip()
            frames.append(record)
            continue
        record = {
            "best_effort_timestamp": parts[0] if parts else "",
            "duration": "",
            "pkt_duration": "",
            "best_effort_timestamp_time": "",
            "duration_time": "",
            "pkt_duration_time": "",
        }
        if len(parts) >= 6:
            record.update({
                "duration": parts[1],
                "best_effort_timestamp_time": parts[2],
                "duration_time": parts[3],
                "pkt_duration": parts[4],
                "pkt_duration_time": parts[5],
            })
        elif len(parts) >= 4:
            record.update({
                "pkt_duration": parts[1],
                "best_effort_timestamp_time": parts[2],
                "pkt_duration_time": parts[3],
            })
        elif len(parts) == 3:
            second = parts[1].strip().lower()
            if "." in second or "e" in second or "/" in second:
                record["best_effort_timestamp_time"] = parts[1]
                record["pkt_duration_time"] = parts[2]
            else:
                record["pkt_duration"] = parts[1]
                record["best_effort_timestamp_time"] = parts[2]
        elif len(parts) == 2:
            second = parts[1].strip().lower()
            if "." in second or "e" in second or "/" in second:
                record["best_effort_timestamp_time"] = parts[1]
            else:
                record["pkt_duration"] = parts[1]
        frames.append(record)
    return frames


# A pretty-printed JSON frame record costs 70-110 bytes. The named compact
# rows below are not much smaller: measured 2026-11-30 at about 100 bytes a
# frame (14,935 bytes for 150 frames), and a frame carrying side data (SEI,
# closed captions) adds a `side_datum/...` field to its row. At 256 MiB that
# still covers about 2.7 million frames, 31 hours at 24 fps or 12 at 60 fps,
# before the cap binds. The old JSON probe ran under the shared 8 MiB
# output cap, and that collector trims from the *head* (it was built for
# stderr tails), so any video past roughly 80k frames -- about 45 minutes at
# 30 fps -- lost the start of its own JSON document and failed to parse.
# Silently: the failure logged at DEBUG and the caller fell back to CFR.
_FRAME_TIMING_MAX_OUTPUT_BYTES = 256 * 1024 * 1024


def _probe_video_frame_timing(
    path: str,
    *,
    timeout: Optional[float] = None,
) -> Optional[VideoFrameTiming]:
    """Read per-frame presentation timestamps with ffprobe.

    Returns ``None`` when ffprobe is absent or cannot provide at least two
    video-frame timestamps.  Callers then retain the existing CFR behavior.
    ``best_effort_timestamp_time`` is presentation-ordered, unlike packet DTS,
    and therefore matches the decoded frame order exposed by OpenCV.

    The per-frame rows are read as CSV rather than JSON, and the output cap
    and timeout scale with the source, because losing this probe is not
    cosmetic: a VFR source silently reverts to the CFR clock (mistimed
    mattes, audio offsets and SRT cues), and the frame-count correction it
    provides disappears -- which can end the decode loop early and fail a
    perfectly good file as ``truncated_decode``.
    """
    if Path(path).is_dir() or shutil.which("ffprobe") is None:
        return None
    if timeout is None:
        # -show_frames decodes the whole stream, so a fixed 120 s budget
        # expired on long or 4K sources and took the probe with it.
        timeout = _ffmpeg_subprocess_timeout(_probe_duration_seconds(path))
    stream_cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=time_base,avg_frame_rate,r_frame_rate,start_time,duration",
        "-of", "json", str(path),
    ]
    frame_cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp,duration,"
        "best_effort_timestamp_time,duration_time,"
        "pkt_duration,pkt_duration_time",
        "-of", "compact=p=0:nk=0:s=|", str(path),
    ]
    try:
        stream_result = run_process(
            stream_cmd,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout)),
        )
        if stream_result.returncode != 0:
            logger.debug(
                "Frame-timing stream probe failed: %s", stream_result.stderr)
            return None
        payload = json.loads(stream_result.stdout or "{}")
        frame_result = run_process(
            frame_cmd,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout)),
            max_output_bytes=_FRAME_TIMING_MAX_OUTPUT_BYTES,
        )
        if frame_result.returncode != 0:
            logger.debug(
                "Frame-timing frame probe failed: %s", frame_result.stderr)
            return None
        payload["frames"] = _parse_frame_timing_csv(frame_result.stdout or "")
    except (
        FileNotFoundError,
        subprocess.TimeoutExpired,
        json.JSONDecodeError,
        OSError,
        ValueError,
    ) as exc:
        # WARNING, not DEBUG: this used to vanish silently and take VFR
        # timing accuracy with it.
        logger.warning(
            "Frame-timing probe failed for %s (%s); falling back to the "
            "constant-frame-rate clock, which is wrong for a VFR source",
            Path(path).name, exc,
        )
        return None

    streams = payload.get("streams") or []
    stream = streams[0] if streams and isinstance(streams[0], dict) else {}
    average_num, average_den = _parse_ffmpeg_rational(
        stream.get("avg_frame_rate"), default=(0, 1))
    if average_num <= 0:
        average_num, average_den = _parse_ffmpeg_rational(
            stream.get("r_frame_rate"), default=(30, 1))
    average_fraction = Fraction(average_num, average_den)
    average_fps = float(average_fraction)
    time_base_num, time_base_den = _parse_ffmpeg_rational(
        stream.get("time_base"), default=(1, 1_000_000))
    time_base_num, time_base_den = _normalize_time_base(
        time_base_num, time_base_den, fallback_seconds=1 / 1_000_000)
    stream_start_num, stream_start_den = _parse_ffmpeg_rational(
        stream.get("start_time"), default=(0, 1), allow_negative=True)
    stream_start_ticks = _round_fraction_to_int(
        Fraction(stream_start_num, stream_start_den)
        * time_base_den / time_base_num
    )
    stream_duration = _fraction_from_value(
        stream.get("duration"), default=Fraction(0, 1),
        allow_negative=False)
    fallback_tick = max(1, _round_fraction_to_int(
        Fraction(1, 1) / average_fraction
        * time_base_den / time_base_num
    ))

    anomalies: List[dict] = []

    def record_anomaly(
        frame_index: int,
        kind: str,
        raw_value: object = None,
        repaired_to: Optional[int] = None,
    ) -> None:
        entry = {"frame": int(frame_index), "kind": str(kind)}
        if raw_value not in (None, ""):
            entry["raw"] = str(raw_value)
        if repaired_to is not None:
            entry["repaired_to_ticks"] = int(repaired_to)
        anomalies.append(entry)
        detail = f" raw={raw_value!r}" if raw_value not in (None, "") else ""
        if repaired_to is not None:
            detail += f" repaired_to={int(repaired_to)} ticks"
        logger.warning(
            "Frame timing anomaly frame=%d kind=%s (%s)%s",
            int(frame_index), kind, str(kind).replace("_", "-"), detail,
        )

    def optional_fraction(value: object) -> Optional[Fraction]:
        text = str(value or "").strip()
        if not text or text.lower() in {
            "n/a", "na", "none", "nan", "inf", "-inf",
        }:
            return None
        try:
            return Fraction(text)
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    raw_timestamps: List[int] = []
    packet_durations: List[int] = []
    authoritative_durations: List[bool] = []
    previous: Optional[int] = None
    for frame_index, frame in enumerate(payload.get("frames") or []):
        if not isinstance(frame, dict):
            continue
        raw_timestamp = frame.get("best_effort_timestamp")
        timestamp: Optional[int] = None
        timestamp_fraction = optional_fraction(raw_timestamp)
        if timestamp_fraction is not None:
            timestamp = _round_fraction_to_int(timestamp_fraction)
        if timestamp is None:
            timestamp_time = optional_fraction(
                frame.get("best_effort_timestamp_time"))
            if timestamp_time is not None:
                timestamp = _round_fraction_to_int(
                    timestamp_time * time_base_den / time_base_num)
                record_anomaly(
                    frame_index,
                    "timestamp_quantized",
                    frame.get("best_effort_timestamp_time"),
                    timestamp,
                )
        if timestamp is None:
            record_anomaly(
                frame_index,
                "missing_timestamp",
                raw_timestamp or frame.get("best_effort_timestamp_time"),
            )
            timestamp = (
                previous + fallback_tick
                if previous is not None else stream_start_ticks
            )
            record_anomaly(
                frame_index,
                "repaired_timestamp",
                raw_timestamp or frame.get("best_effort_timestamp_time"),
                timestamp,
            )
        if previous is not None and timestamp <= previous:
            kind = "repeated_pts" if timestamp == previous else "non_monotonic_pts"
            record_anomaly(frame_index, kind, raw_timestamp, timestamp)
            timestamp = previous + fallback_tick
            record_anomaly(frame_index, "repaired_timestamp", raw_timestamp, timestamp)

        raw_duration = frame.get("duration")
        duration: Optional[int] = None
        duration_is_authoritative = False
        duration_fraction = optional_fraction(raw_duration)
        if duration_fraction is not None and duration_fraction > 0:
            duration = _round_fraction_to_int(duration_fraction)
            duration_is_authoritative = True
        if duration is None or duration <= 0:
            duration_time = optional_fraction(frame.get("duration_time"))
            if duration_time is not None and duration_time > 0:
                duration = _round_fraction_to_int(
                    duration_time * time_base_den / time_base_num)
                duration_is_authoritative = True
        # FFmpeg 8 and older exposed packet-duration names in frame sections.
        # Keep those only as compatibility fallbacks; FFmpeg 9's AVFrame
        # duration is the authoritative value and must win when both exist.
        if duration is None or duration <= 0:
            legacy_duration = optional_fraction(frame.get("pkt_duration"))
            if legacy_duration is not None and legacy_duration > 0:
                duration = _round_fraction_to_int(legacy_duration)
        if duration is None or duration <= 0:
            legacy_duration_time = optional_fraction(
                frame.get("pkt_duration_time"))
            if legacy_duration_time is not None and legacy_duration_time > 0:
                duration = _round_fraction_to_int(
                    legacy_duration_time * time_base_den / time_base_num)
        if duration is None or duration <= 0:
            duration = 0
        raw_timestamps.append(int(timestamp))
        packet_durations.append(int(duration))
        authoritative_durations.append(duration_is_authoritative)
        previous = int(timestamp)

    if len(raw_timestamps) < 2:
        return None

    origin = int(raw_timestamps[0])
    timestamp_ticks = [max(0, value - origin) for value in raw_timestamps]
    deltas = [
        timestamp_ticks[index + 1] - timestamp_ticks[index]
        for index in range(len(timestamp_ticks) - 1)
    ]
    positive_deltas = [value for value in deltas if value > 0]
    if positive_deltas:
        ordered = sorted(positive_deltas)
        typical_tick = int(ordered[(len(ordered) - 1) // 2])
        typical_tick = max(1, typical_tick)
    else:
        typical_tick = fallback_tick

    durations: List[int] = []
    for index, delta in enumerate(deltas):
        if delta <= 0:
            record_anomaly(index + 1, "invalid_duration", delta, typical_tick)
            delta = typical_tick
        durations.append(int(delta))

    last_duration = packet_durations[-1]
    last_duration_is_authoritative = authoritative_durations[-1]
    if last_duration <= 0 and stream_duration > 0:
        stream_end_ticks = stream_start_ticks + _round_fraction_to_int(
            stream_duration * time_base_den / time_base_num)
        last_duration = stream_end_ticks - raw_timestamps[-1]
    if (
        last_duration <= 0
        or (
            not last_duration_is_authoritative
            and last_duration > max(typical_tick * 10, 1)
        )
    ):
        record_anomaly(len(raw_timestamps) - 1, "missing_duration", None,
                       typical_tick)
        last_duration = typical_tick
        record_anomaly(len(raw_timestamps) - 1, "repaired_duration", None,
                       last_duration)
    durations.append(int(last_duration))

    tolerance = max(1, int(round(typical_tick * 0.01)))
    variable_spacing = any(
        abs(value - typical_tick) > tolerance for value in positive_deltas)
    variable_duration = any(
        abs(value - typical_tick) > tolerance for value in durations)
    is_vfr = variable_spacing or variable_duration
    observed_duration_ticks = timestamp_ticks[-1] + durations[-1]
    observed_duration = _ticks_to_seconds(
        observed_duration_ticks, time_base_num, time_base_den)
    observed_fps = (
        len(timestamp_ticks) / observed_duration
        if observed_duration > 0 else average_fps
    )
    return VideoFrameTiming(
        timestamp_ticks=timestamp_ticks,
        duration_ticks=durations,
        time_base_num=time_base_num,
        time_base_den=time_base_den,
        average_fps=(
            observed_fps
            if is_vfr and observed_fps > 0
            else average_fps
        ),
        source_start_ticks=origin,
        stream_start_ticks=stream_start_ticks,
        is_vfr=is_vfr,
        anomalies=anomalies,
    )


def _probe_frame_count(path: str) -> int:
    """Video frame count from the stream header (``nb_frames``), 0 if unknown.

    Uses the cheap header field rather than ``-count_packets`` so promotion
    stays fast on multi-hour outputs; callers treat 0 as "unknown, skip the
    frame check" and fall back to the duration envelope.
    """
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_frames',
            '-of', 'default=noprint_wrappers=1:nokey=1', path,
        ]
        result = run_process(cmd, capture_output=True, text=True, timeout=20)
        if result.returncode == 0:
            text = (result.stdout or "").strip()
            if text and text.lower() != "n/a":
                return max(0, int(text))
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return 0


def _opencv_video_integrity(path: str) -> dict:
    """Bounded OpenCV fallback used when ffprobe is unavailable."""
    result = {
        "has_video": False, "duration": 0.0, "frames": 0,
        "width": None, "height": None, "error": "", "prober": "opencv",
    }
    try:
        import cv2  # local import; OpenCV is a hard dep but keep io import light
    except Exception as exc:  # pragma: no cover - cv2 is installed in practice
        result["error"] = f"opencv unavailable: {exc}"
        return result
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            result["error"] = "opencv could not open the file"
            return result
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = cap.read()
        result["has_video"] = bool(ok and frame is not None)
        result["frames"] = max(0, frames)
        result["width"] = width or None
        result["height"] = height or None
        if fps > 0 and frames > 0:
            result["duration"] = frames / fps
        if not result["has_video"]:
            result["error"] = "opencv could not decode a first frame"
    finally:
        cap.release()
    return result


def probe_video_integrity(path, *, timeout: float = 30.0) -> dict:
    """Return a decode-integrity summary for ``path``.

    Prefers ffprobe; falls back to a bounded OpenCV probe when ffprobe is not
    on PATH. Keys: has_video, duration, frames, width, height, error, prober.
    """
    path = str(path)
    result = {
        "path": path, "has_video": False, "duration": 0.0, "frames": 0,
        "width": None, "height": None, "error": "", "prober": "",
    }
    status = _probe_video_stream_status(path)
    if status.get("available"):
        result["prober"] = "ffprobe"
        result["has_video"] = bool(status.get("hasVideo"))
        result["width"] = status.get("width")
        result["height"] = status.get("height")
        if status.get("ok") is False:
            result["error"] = status.get("error") or "ffprobe could not read a video stream"
        result["duration"] = _probe_duration_seconds(path)
        result["frames"] = _probe_frame_count(path)
        return result
    return _opencv_video_integrity(path)


def validate_video_output(
    candidate,
    *,
    reference=None,
    expected_frames: Optional[int] = None,
    expected_duration: Optional[float] = None,
    duration_tol_ratio: float = 0.05,
    duration_tol_abs: float = 0.75,
    frame_tol_ratio: float = 0.02,
    frame_tol_abs: int = 2,
    timeout: float = 30.0,
) -> tuple:
    """Validate a finished video before it replaces a destination.

    Fails closed (returns ``(False, reason, details)``) when the candidate has
    no decodable video stream, or when its duration/frame count falls below the
    expected envelope (truncation, e.g. ``-shortest`` shortening video to a
    shorter audio track, or a fixed-frame-limit stall). Only *short* deviations
    fail; equal-or-longer valid CFR/VFR/time-range outputs pass. When neither a
    prober nor an expectation can determine a problem, it passes -- it never
    invents a failure it cannot substantiate.
    """
    details = {}
    cand = probe_video_integrity(candidate, timeout=timeout)
    details["candidate"] = cand
    probed = bool(cand.get("prober"))
    if probed and not cand.get("has_video"):
        reason = cand.get("error") or "output has no decodable video stream"
        return False, reason, details

    if reference is not None and (expected_duration is None or expected_frames is None):
        ref = probe_video_integrity(reference, timeout=timeout)
        details["reference"] = ref
        if expected_duration is None:
            expected_duration = ref.get("duration") or None
        if expected_frames is None:
            expected_frames = ref.get("frames") or None

    cand_duration = float(cand.get("duration") or 0.0)
    if expected_duration and expected_duration > 0 and cand_duration > 0:
        tol = max(duration_tol_abs, expected_duration * duration_tol_ratio)
        if cand_duration < expected_duration - tol:
            reason = (
                f"output duration {cand_duration:.3f}s is shorter than the "
                f"expected {float(expected_duration):.3f}s (tolerance {tol:.3f}s)"
            )
            return False, reason, details

    cand_frames = int(cand.get("frames") or 0)
    if expected_frames and expected_frames > 0 and cand_frames > 0:
        tol = max(frame_tol_abs, int(expected_frames * frame_tol_ratio))
        if cand_frames < expected_frames - tol:
            reason = (
                f"output frame count {cand_frames} is below the expected "
                f"{int(expected_frames)} (tolerance {tol})"
            )
            return False, reason, details

    return True, "ok", details


def _ffmpeg_subprocess_timeout(duration_seconds: float,
                                base: float = 180.0,
                                factor: float = 4.0,
                                cap: float = 24 * 3600.0) -> float:
    """Budget an ffmpeg subprocess timeout that scales with content length."""
    if duration_seconds <= 0:
        return base + 600.0
    return max(base, min(cap, base + duration_seconds * factor))


def _probe_keyframe_indices(video_path: str) -> Optional[set]:
    """v3.12: list decode-order I-frame indices via ffprobe."""
    try:
        cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'frame=key_frame',
            '-of', 'csv=print_section=0', video_path,
        ]
        result = run_process(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            if result.stderr:
                logger.debug(f"ffprobe keyframe scan stderr: {result.stderr.strip()[:400]}")
            return None
        keyframe_indices = set()
        frame_idx = 0
        for raw in result.stdout.splitlines():
            line = raw.strip()
            if not line:
                continue
            first = line.split(',', 1)[0].strip()
            if first in ('0', '1'):
                if first == '1':
                    keyframe_indices.add(frame_idx)
                frame_idx += 1
        return keyframe_indices if keyframe_indices else None
    except FileNotFoundError:
        return None
    except subprocess.TimeoutExpired:
        logger.warning("ffprobe keyframe scan timed out; falling back to pHash skip")
        return None
    except Exception as exc:
        logger.warning(f"ffprobe keyframe scan failed: {exc}")
        return None


def _probe_is_interlaced(video_path: str) -> bool:
    """v3.12: idet filter probe; True when majority of 200-frame sample
    reports interlaced content."""
    try:
        cmd = [
            'ffmpeg', '-hide_banner', '-nostats', '-i', video_path,
            '-vf', 'idet', '-frames:v', '200', '-an', '-f', 'null', '-',
        ]
        result = run_process(cmd, capture_output=True, text=True, timeout=60)
        stderr = result.stderr
        import re as _re
        m = _re.search(r'Multi frame detection:.*TFF:\s*(\d+).*BFF:\s*(\d+).*Progressive:\s*(\d+)',
                        stderr, _re.DOTALL)
        if m:
            tff, bff, prog = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return (tff + bff) > prog
    except Exception as exc:
        logger.warning("interlace detection failed for %s: %s", video_path, exc)
    return False


def _deinterlace_to_temp(
    src: str,
    temp_dir: str,
    *,
    output_contract=None,
    prefer_d3d12: bool = False,
    on_process: Optional[Callable[[Optional[subprocess.Popen]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> str:
    """Create a lossless progressive intermediate with safe CPU fallback."""
    dst = (
        output_contract.deinterlace_path(temp_dir)
        if output_contract is not None
        else os.path.join(temp_dir, "deinterlaced.mkv")
    )
    output_args = []
    if output_contract is not None:
        output_args += output_contract.deinterlace_args()
    else:
        output_args += ['-c:v', 'ffv1', '-level', '3', '-c:a', 'copy']
    timeout = _ffmpeg_subprocess_timeout(_probe_duration_seconds(src))
    if prefer_d3d12:
        d3d12_cmd = [
            'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-nostats',
            '-init_hw_device', 'd3d12va=vsr_d3d12',
            '-filter_hw_device', 'vsr_d3d12',
            '-i', src,
            '-vf', (
                'format=nv12,hwupload,'
                'deinterlace_d3d12=mode=field,'
                'hwdownload,format=nv12'
            ),
        ] + output_args + [dst]
        try:
            _run_subprocess_checked(
                d3d12_cmd,
                timeout=timeout,
                on_process=on_process,
                cancel_check=cancel_check,
            )
            return dst
        except InterruptedError:
            # InterruptedError is an OSError subclass, so a user Stop used to
            # be caught here and "retried" with yadif.
            raise
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            logger.warning(
                "D3D12 deinterlace failed; retrying with yadif: %s", exc)
            try:
                Path(dst).unlink(missing_ok=True)
            except OSError:
                pass
    cmd = [
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-nostats',
        '-i', src,
        '-vf', 'yadif=1',
    ] + output_args + [dst]
    _run_subprocess_checked(
        cmd,
        timeout=timeout,
        on_process=on_process,
        cancel_check=cancel_check,
    )
    return dst


# ---------------------------------------------------------------------------
# Atomic file helpers
# ---------------------------------------------------------------------------


def _ensure_output_parent(path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _path_key(path) -> str:
    return str(Path(path).resolve(strict=False)).casefold()


def _choose_available_output_path(base_path: Path, reserved: Optional[set] = None) -> Path:
    """Avoid overwriting an existing file or a path reserved earlier in the batch."""
    reserved = reserved or set()
    candidate = base_path
    counter = 2
    while candidate.exists() or _path_key(candidate) in reserved:
        candidate = base_path.with_name(f"{base_path.stem}({counter}){base_path.suffix}")
        counter += 1
    return candidate


def _write_text_atomic(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(path.parent),
        )
        temp_path = Path(temp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp_path, path)
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def _allocate_temp_output_path(path, *, temp_dir=None) -> Path:
    """Create a temp path that preserves the final suffix.

    ``temp_dir`` lets the processing storage policy keep large staging files
    on the selected work volume.  The default stays beside the destination for
    callers that require same-volume atomic replacement.
    """
    final_path = Path(path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    parent = Path(temp_dir) if temp_dir is not None else final_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{final_path.stem}.",
        suffix=final_path.suffix or ".tmp",
        dir=str(parent),
    )
    os.close(fd)
    return Path(temp_name)


def _cleanup_temp_output(path) -> None:
    if not path:
        return
    try:
        Path(path).unlink()
    except OSError:
        pass


def _promote_temp_output(temp_path, final_path) -> None:
    _ensure_output_parent(str(final_path))
    source = Path(temp_path)
    destination = Path(final_path)
    try:
        os.replace(source, destination)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV and getattr(exc, "winerror", None) != 17:
            raise
    # Cross-volume replace is not atomic. Copy to a sibling staging file,
    # flush it, then atomically replace the destination on its own volume.
    sibling = _allocate_temp_output_path(destination)
    try:
        with source.open("rb") as reader, sibling.open("wb") as writer:
            shutil.copyfileobj(reader, writer, length=4 * 1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(sibling, destination)
        try:
            source.unlink()
        except OSError:
            # The destination is complete and durable at this point. A stale
            # work-file cleanup failure must not turn a successful encode into
            # an apparent processing failure (for example under an antivirus
            # handle race on Windows).
            logger.warning(
                "Could not remove promoted work file '%s'", source,
                exc_info=True,
            )
    finally:
        _cleanup_temp_output(sibling)


def _copy_file_atomic(source: str, output: str) -> None:
    temp_output = _allocate_temp_output_path(output)
    try:
        shutil.copy2(source, temp_output)
        _promote_temp_output(temp_output, output)
    finally:
        _cleanup_temp_output(temp_output)


# ---------------------------------------------------------------------------
# Capture wrappers
# ---------------------------------------------------------------------------


class _FrameSequenceCapture:
    """cv2.VideoCapture-shaped adapter for a directory of images."""

    SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}

    def __init__(self, dir_path: str, fps: float = 24.0):
        self._dir = Path(dir_path)
        if not self._dir.is_dir():
            raise ValueError(f"Not a directory: {dir_path}")
        self._files: List[Path] = sorted(
            p for p in self._dir.iterdir()
            if p.is_file() and p.suffix.lower() in self.SUPPORTED_EXTS
        )
        if not self._files:
            raise ValueError(
                f"No supported image files in {dir_path} "
                f"(expected one of {sorted(self.SUPPORTED_EXTS)})"
            )
        # The libpng status is process-static; resolve it once for the whole
        # sequence instead of re-parsing cv2.getBuildInformation() per frame.
        from backend.safe_image import libpng_vulnerable
        self._png_vulnerable = libpng_vulnerable()
        first = safe_imread(self._files[0], png_vulnerable=self._png_vulnerable)
        if first is None:
            raise ValueError(f"Could not read first frame: {self._files[0]}")
        self._h, self._w = first.shape[:2]
        fps_value = float(fps)
        self._fps = fps_value if fps_value > 0 else 24.0
        self._pos = 0

    def isOpened(self) -> bool:
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._w)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._h)
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self._files))
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return float(self._pos)
        return 0.0

    def set(self, prop, value) -> bool:
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self._pos = max(0, min(len(self._files), int(value)))
            return True
        return False

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._pos >= len(self._files):
            return False, None
        frame = safe_imread(self._files[self._pos],
                            png_vulnerable=self._png_vulnerable)
        self._pos += 1
        if frame is None:
            return False, None
        if frame.shape[:2] != (self._h, self._w):
            frame = cv2.resize(
                frame, (self._w, self._h), interpolation=cv2.INTER_AREA
            )
        return True, frame

    def release(self) -> None:
        return None


# A forward seek this short reads ahead on the running decoder instead of
# starting a new FFmpeg process at the target.
_FFMPEG_SKIP_AHEAD_FRAMES = 48


class _FfmpegCapture:
    """cv2.VideoCapture-shaped reader over the external FFmpeg binary.

    RM-348: OpenCV's wheel embeds FFmpeg 7.1, which predates every 2026
    advisory the external 9.0.1 floor exists for, so user media is decoded
    by the external binary instead and piped back as raw frames. The
    reader only offers what the product calls: ``isOpened``, ``read``,
    ``grab``/``retrieve``, ``release`` and the ``CAP_PROP_*`` fields for
    size, rate, count and position.

    ``decode_matrix`` and ``decode_range`` record the Y'CbCr conversion this
    reader applied (empty for RGB sources), so the final encode can
    invert exactly that conversion rather than guess it.
    """

    pixel_format = "bgr24"

    def __init__(
        self,
        path: str,
        *,
        width: int,
        height: int,
        fps: float,
        frame_count: int,
        pixel_format: Optional[str] = None,
        video_filter: str = "",
        hw_accel: str = "off",
        decode_matrix: str = "",
        decode_range: str = "",
    ):
        self._path = path
        self.pixel_format = pixel_format or type(self).pixel_format
        self._width = int(width)
        self._height = int(height)
        try:
            fps_f = float(fps)
        except (TypeError, ValueError):
            fps_f = 30.0
        self._fps = fps_f if np.isfinite(fps_f) and fps_f > 0 else 30.0
        # An estimate until set_frame_timing supplies the real count, so
        # reads continue to end of stream rather than stopping at a header
        # figure that can be short.
        self._frame_count = max(1, int(frame_count or 0))
        self._frame_count_exact = False
        self._pos = 0
        self._frame_timestamps: Optional[List[float]] = None
        self._frame_timestamp_fractions: Optional[List[Fraction]] = None
        self._frame_timing_exact = False
        self._proc: Optional[subprocess.Popen] = None
        self._grabbed: Optional[bytes] = None
        self._video_filter = str(video_filter or "")
        self._hw_accel_args = _ffmpeg_hwaccel_args(hw_accel)
        self.decode_matrix = decode_matrix
        self.decode_range = decode_range
        high_bit = self.pixel_format == "bgr48le"
        self._dtype = np.uint16 if high_bit else np.uint8
        self._frame_bytes = self._width * self._height * 3 * (2 if high_bit else 1)
        self._opened = (
            shutil.which("ffmpeg") is not None
            and self._width > 0
            and self._height > 0
            and self._frame_bytes > 0
        )

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self._frame_count)
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return float(self._pos)
        return 0.0

    def set(self, prop, value) -> bool:
        orientation = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
        if orientation is not None and prop == orientation:
            # FFmpeg applies the display matrix itself (-autorotate).
            return True
        if prop != cv2.CAP_PROP_POS_FRAMES:
            return False
        try:
            pos = int(value)
        except (TypeError, ValueError):
            pos = 0
        pos = max(0, pos)
        if self._frame_count_exact:
            pos = min(self._frame_count, pos)
        if (
            self._proc is not None
            and self._proc.poll() is None
            and self._pos <= pos <= self._pos + _FFMPEG_SKIP_AHEAD_FRAMES
        ):
            # Preview code steps through neighbouring frames; reading ahead
            # on the running decoder is far cheaper than a new process.
            while self._pos < pos and self.grab():
                pass
            self._grabbed = None
            return True
        self._pos = pos
        self._restart()
        return True

    def set_frame_timing(
        self,
        timestamps,
        *,
        time_base_num: Optional[int] = None,
        time_base_den: Optional[int] = None,
    ) -> None:
        """Use exact source PTS for seeks instead of the FPS estimate."""
        exact_ticks = getattr(timestamps, "timestamp_ticks", None)
        if exact_ticks is not None:
            time_base_num = int(getattr(timestamps, "time_base_num", 0) or 0)
            time_base_den = int(getattr(timestamps, "time_base_den", 0) or 0)
            timestamps = exact_ticks
        if (
            exact_ticks is not None
            or (time_base_num is not None and time_base_den is not None)
        ):
            try:
                base_num, base_den = _normalize_time_base(
                    time_base_num, time_base_den)
                ticks = [int(value) for value in timestamps]
                if any(value < 0 for value in ticks):
                    return
                fractions = [
                    Fraction(value * base_num, base_den)
                    for value in ticks
                ]
            except (TypeError, ValueError, OverflowError):
                return
            if fractions:
                self._frame_timestamp_fractions = fractions
                self._frame_timestamps = [
                    float(value) for value in fractions
                ]
                self._frame_timing_exact = True
                self._frame_count = len(fractions)
                self._frame_count_exact = True
            return
        values = []
        for value in timestamps:
            try:
                timestamp = float(value)
            except (TypeError, ValueError):
                return
            if not np.isfinite(timestamp) or timestamp < 0:
                return
            values.append(timestamp)
        if values:
            self._frame_timestamps = values
            self._frame_timestamp_fractions = [
                _fraction_from_value(value) for value in values
            ]
            self._frame_timing_exact = False
            self._frame_count = len(values)
            self._frame_count_exact = True

    def _restart(self) -> None:
        self.release()

    def _seek_seconds(self) -> str:
        """Where to start so the first frame out is frame ``_pos``.

        FFmpeg's input seek decodes from the preceding keyframe and drops
        frames timed before the target. A known timestamp is exact enough,
        since FFmpeg truncates the target to microseconds. An estimate from
        the frame rate is not: at 29.97 fps, frame 10 is at 0.3336667 s and
        10 / 29.97 formats as 0.333667, which drops the frame it names, so
        the estimate aims half a frame early instead.
        """
        pos = self._pos
        if (
            self._frame_timestamps is not None
            and pos < len(self._frame_timestamps)
        ):
            if (
                self._frame_timing_exact
                and self._frame_timestamp_fractions is not None
            ):
                return _fraction_to_decimal(
                    self._frame_timestamp_fractions[pos], 15)
            return f"{self._frame_timestamps[pos]:.9f}"
        return f"{max(0.0, (pos - 0.5) / max(self._fps, 1e-6)):.9f}"

    def _ensure_proc(self) -> bool:
        if not self._opened:
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        if self._proc is not None:
            # The previous decoder ended; a new one would restart at the
            # current position, which is past the end of the stream.
            return False
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats"]
        cmd += self._hw_accel_args
        if self._pos > 0:
            cmd += ["-ss", self._seek_seconds()]
        cmd += [
            "-i", self._path,
            "-map", "0:v:0",
            "-an", "-sn", "-dn",
            # One raw frame per decoded frame: the rawvideo muxer would
            # otherwise duplicate and drop frames to a constant rate, and a
            # VFR source would lose its alignment with the PTS map.
            "-fps_mode", "passthrough",
        ]
        if self._video_filter:
            cmd += ["-vf", self._video_filter]
        cmd += ["-f", "rawvideo", "-pix_fmt", self.pixel_format, "-"]
        self._proc = popen_process(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return True

    def grab(self) -> bool:
        self._grabbed = None
        if self._frame_count_exact and self._pos >= self._frame_count:
            return False
        if not self._ensure_proc() or self._proc is None or self._proc.stdout is None:
            return False
        data = self._proc.stdout.read(self._frame_bytes)
        if len(data) != self._frame_bytes:
            return False
        self._grabbed = data
        self._pos += 1
        return True

    def retrieve(self, *_args) -> Tuple[bool, Optional[np.ndarray]]:
        if self._grabbed is None:
            return False, None
        frame = np.frombuffer(self._grabbed, dtype=self._dtype).reshape(
            (self._height, self._width, 3)
        ).copy()
        return True, frame

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.grab():
            return False, None
        return self.retrieve()

    def release(self) -> None:
        proc = self._proc
        self._proc = None
        self._grabbed = None
        if proc is None:
            return
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except OSError:
            logger.debug("FFmpeg capture stdout close failed", exc_info=True)
        _terminate_subprocess(proc, timeout=2.0)


class _FfmpegBgr48Capture(_FfmpegCapture):
    """High-bit variant for HDR surfaces.

    OpenCV's normal video path returns 8-bit BGR for HDR10/HLG content.
    This reader asks ffmpeg for BGR48LE so the processor can keep a
    high-bit source surface around its existing 8-bit model inputs.
    """

    pixel_format = "bgr48le"


def _ffmpeg_hwaccel_args(hw_accel: str) -> List[str]:
    """Map the product's decode-acceleration setting onto ``-hwaccel``.

    FFmpeg falls back to software decoding by itself when the named method
    cannot initialise, which is what the OpenCV path used to do by hand.
    """
    value = str(hw_accel or "").strip().lower()
    method = {
        "any": "auto",
        "auto": "auto",
        "d3d11": "d3d11va",
        "vaapi": "vaapi",
        "mfx": "qsv",
    }.get(value)
    return ["-hwaccel", method] if method else []


_SWS_MATRIX_FOR_TAG = {
    "bt709": "bt709",
    "bt470bg": "bt470",
    "smpte170m": "smpte170m",
    "smpte240m": "smpte240m",
    "fcc": "fcc",
    "bt2020nc": "bt2020",
    "bt2020c": "bt2020",
    "bt2020_ncl": "bt2020",
}


def _probe_video_stream(path: str, *, timeout: float = 30.0) -> Optional[dict]:
    """Everything a capture needs to know, read by ffprobe rather than OpenCV.

    Width and height are the displayed size: FFmpeg rotates by the display
    matrix before the frames reach the pipe, so a portrait phone clip
    arrives portrait, as it did through OpenCV's orientation handling.
    """
    if Path(path).is_dir() or shutil.which("ffprobe") is None:
        return None
    try:
        result = run_process(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,"
                "duration,pix_fmt,color_space,color_range"
                ":stream_side_data=rotation:format=duration",
                "-of", "json", str(path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        payload = json.loads(result.stdout or "{}") if result.returncode == 0 else {}
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        logger.debug("ffprobe stream probe failed for %s: %s", path, exc)
        return None
    streams = payload.get("streams") or []
    stream = streams[0] if streams and isinstance(streams[0], dict) else None
    if stream is None:
        return None
    try:
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
    except (TypeError, ValueError):
        return None
    rotation = 0
    for side_data in stream.get("side_data_list") or []:
        if isinstance(side_data, dict) and "rotation" in side_data:
            try:
                rotation = int(float(side_data["rotation"]))
            except (TypeError, ValueError):
                rotation = 0
    if abs(rotation) % 180 == 90:
        width, height = height, width
    fps = _parse_ffmpeg_ratio(stream.get("avg_frame_rate"), 0.0)
    if fps <= 0:
        fps = _parse_ffmpeg_ratio(stream.get("r_frame_rate"), 0.0)
    try:
        frame_count = int(stream.get("nb_frames") or 0)
    except (TypeError, ValueError):
        frame_count = 0
    if frame_count <= 0 and fps > 0:
        duration = _fraction_from_value(
            stream.get("duration")
            or (payload.get("format") or {}).get("duration"),
            allow_negative=False,
        )
        frame_count = int(round(float(duration) * fps))
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "frameCount": frame_count,
        "rotation": rotation,
        "pixelFormat": str(stream.get("pix_fmt") or ""),
        "colorSpace": str(stream.get("color_space") or "").lower(),
        "colorRange": str(stream.get("color_range") or "").lower(),
    }


def _sdr_decode_colorimetry(stream: dict) -> Tuple[str, str]:
    """The matrix and range a YUV source is decoded with.

    The tagged matrix and range where the file states them: OpenCV ignored
    both, decoding everything as BT.601 and every non-yuvj stream as limited
    range, which clipped full-range VP9 outright. Untagged sources keep
    FFmpeg's own defaults. Empty strings for RGB sources, which carry no
    matrix.
    """
    pixel_format = str(stream.get("pixelFormat") or "").lower()
    tagged_range = str(stream.get("colorRange") or "").lower()
    if pixel_format.startswith("gray"):
        # swscale reads GRAY8 as full range unless the file says otherwise;
        # the matrix is irrelevant with no chroma, but naming the range
        # keeps the decode explicit and the encode's inverse exact.
        return "bt601", tagged_range if tagged_range in {"tv", "pc"} else "pc"
    if not pixel_format.startswith(("yuv", "nv", "p0", "p2", "p4")):
        return "", ""
    matrix = _SWS_MATRIX_FOR_TAG.get(
        str(stream.get("colorSpace") or "").lower(), "bt601")
    if tagged_range in {"tv", "pc"}:
        return matrix, tagged_range
    return matrix, "pc" if pixel_format.startswith("yuvj") else "tv"


def open_ffmpeg_capture(
    path: str,
    *,
    hw_accel: str = "off",
    input_fps: float = 24.0,
    pixel_format: str = "bgr24",
):
    """Open a video file for decoding through the external FFmpeg.

    Returns None when FFmpeg or ffprobe is missing or the file has no
    decodable video stream; callers turn that into a user-facing error.
    """
    if shutil.which("ffmpeg") is None:
        return None
    stream = _probe_video_stream(path)
    if stream is None or stream["width"] <= 0 or stream["height"] <= 0:
        return None
    fps = stream["fps"]
    if not fps or fps <= 0:
        fallback = float(input_fps or 24.0)
        fps = fallback if fallback > 0 else 24.0
    matrix, colour_range = ("", "")
    video_filter = ""
    if pixel_format == "bgr24":
        matrix, colour_range = _sdr_decode_colorimetry(stream)
        if matrix:
            video_filter = (
                f"scale=in_color_matrix={matrix}:in_range={colour_range}:"
                "flags=accurate_rnd+full_chroma_int,format=bgr24"
            )
    capture_cls = _FfmpegBgr48Capture if pixel_format == "bgr48le" else _FfmpegCapture
    return capture_cls(
        path,
        width=stream["width"],
        height=stream["height"],
        fps=fps,
        frame_count=max(1, stream["frameCount"]),
        pixel_format=pixel_format,
        video_filter=video_filter,
        hw_accel=hw_accel,
        decode_matrix=matrix,
        decode_range=colour_range,
    )


def _open_bgr48_capture(path: str, *, input_fps: float = 24.0):
    """Best-effort high-bit ffmpeg reader for HDR video files."""
    reader = open_ffmpeg_capture(
        path, input_fps=input_fps, pixel_format="bgr48le")
    if reader is not None and reader.isOpened():
        logger.info("HDR high-bit decode active: ffmpeg bgr48le rawvideo")
        return reader
    return None


def _enable_orientation_auto(cap):
    """Make source rotation a decoded-pixel property, never stale metadata."""
    prop = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if prop is not None:
        try:
            cap.set(prop, 1)
        except Exception:
            pass
    return cap


class _ClosedCapture:
    """What `_open_capture` returns when a file cannot be opened at all.

    Callers already treat ``isOpened() == False`` as "report why", and
    `_video_capture_open_error` explains a missing FFmpeg specifically.
    """

    def isOpened(self) -> bool:
        return False

    def read(self):
        return False, None

    def grab(self) -> bool:
        return False

    def retrieve(self, *_args):
        return False, None

    def get(self, _prop):
        return 0.0

    def set(self, _prop, _value) -> bool:
        return False

    def release(self) -> None:
        return None


def _open_capture(path: str, hw_accel: str = "off", *,
                  input_fps: float = 24.0):
    """Open a frame source. Directory -> ``_FrameSequenceCapture``,
    trusted ``.vpy`` -> VapourSynth bridge when ``VSR_VAPOURSYNTH=1``,
    VSR_PYNVVIDEOCODEC=1 -> PyNvVideoCodec, else the external FFmpeg
    (RM-348), optionally hardware-accelerated. Never OpenCV's embedded
    FFmpeg, which predates the reviewed security floor.
    """
    if Path(path).is_dir():
        logger.info(f"Frame-sequence input detected at {path} (fps={input_fps})")
        return _FrameSequenceCapture(path, fps=input_fps)
    if path.lower().endswith(".vpy"):
        try:
            from backend.vapoursynth_bridge import try_open_vpy
            cap = try_open_vpy(path)
            if cap is not None:
                logger.info(f"VapourSynth bridge active for {path}")
                return cap
        except Exception as exc:
            logger.debug(f"VapourSynth bridge failed: {exc}")
    pynv_requested = (
        str(hw_accel or "").lower() in {"pynv", "pynvvideocodec", "nvdec"}
        or os.environ.get("VSR_PYNVVIDEOCODEC", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    if pynv_requested:
        try:
            from backend.decode_accel import try_open_pynv
            pynv = try_open_pynv(path)
            if pynv is not None:
                return pynv
        except Exception as exc:
            logger.debug(f"PyNvVideoCodec probe failed: {exc}")
        if str(hw_accel or "").lower() in {"pynv", "pynvvideocodec", "nvdec"}:
            logger.warning(
                "PyNvVideoCodec decode was requested but unavailable; "
                "falling back to FFmpeg software decode."
            )
            hw_accel = "off"
    capture = open_ffmpeg_capture(path, hw_accel=hw_accel, input_fps=input_fps)
    return capture if capture is not None else _ClosedCapture()


def open_video_capture(path: str, *, hw_accel: str = "off",
                       input_fps: float = 24.0):
    """Public entry point for every reader of a user-supplied video."""
    return _open_capture(path, hw_accel, input_fps=input_fps)


class _PrefetchReader:
    """Background frame reader that wraps a cv2.VideoCapture so the
    detect+inpaint critical path overlaps with decode I/O. Ownership:
    once wrapped, the underlying capture is owned by the worker
    thread; the main thread must never call ``.set/.get/.read`` on it
    directly until ``.release()`` returns.
    """

    _STOP = object()

    def __init__(self, cap, *, max_frames: int, queue_size: int = 16):
        self._cap = cap
        self._max = max(0, int(max_frames))
        self._q: "queue.Queue" = queue.Queue(maxsize=max(2, int(queue_size)))
        self._stop = threading.Event()
        self._exhausted = False
        self._thread = threading.Thread(
            target=self._loop, name="vsr-prefetch", daemon=True,
        )
        self._thread.start()

    def _loop(self) -> None:
        try:
            for _ in range(self._max):
                if self._stop.is_set():
                    break
                ret, frame = self._cap.read()
                if not ret:
                    break
                while not self._stop.is_set():
                    try:
                        self._q.put((True, frame), timeout=0.25)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            logger.warning(f"Prefetch reader crashed: {exc}")
        finally:
            # The sentinel must never be dropped while a consumer is
            # alive: a slow inpaint batch keeps the queue full for far
            # longer than any fixed timeout, and a lost sentinel makes
            # the next read() block forever. Only give up once release()
            # has signalled stop (it drains the queue itself).
            while True:
                try:
                    self._q.put(self._STOP, timeout=0.25)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._exhausted:
            return False, None
        while True:
            try:
                item = self._q.get(timeout=1.0)
                break
            except queue.Empty:
                if not self._thread.is_alive() and self._q.empty():
                    self._exhausted = True
                    return False, None
        if item is self._STOP:
            self._exhausted = True
            return False, None
        return item

    def release(self) -> None:
        self._stop.set()
        deadline = time.monotonic() + 5.0
        while self._thread.is_alive() and time.monotonic() < deadline:
            try:
                while True:
                    self._q.get_nowait()
            except queue.Empty:
                pass
            self._thread.join(timeout=0.25)
        if self._thread.is_alive():
            # Worker may be blocked inside cv2.VideoCapture.read() on a
            # slow source; releasing the capture under it can segfault.
            logger.warning(
                "Prefetch reader did not stop within 5s; leaving the "
                "capture open rather than releasing it mid-read."
            )
            return
        try:
            self._cap.release()
        except Exception:
            pass

    def isOpened(self) -> bool:
        return self._cap.isOpened()

    def get(self, prop):
        return self._cap.get(prop)


class _LosslessIntermediateWriter:
    """Streams BGR frames through ``ffmpeg -c:v ffv1`` so the final
    encode is the only lossy step in the pipeline. Falls back to
    ``cv2.VideoWriter('mp4v')`` when ffmpeg is missing."""

    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        fps: float,
        *,
        pixel_format: str = "bgr24",
        allow_lossy_fallback: bool = True,
    ):
        self._path = path
        self._width = int(width)
        self._height = int(height)
        requested_pixel_format = str(pixel_format).lower()
        self._pixel_format = (
            requested_pixel_format
            if requested_pixel_format in {"bgr24", "bgr48le", "gray"}
            else "bgr24"
        )
        self._dtype = np.uint16 if self._pixel_format == "bgr48le" else np.uint8
        self._allow_lossy_fallback = bool(allow_lossy_fallback)
        try:
            fps_f = float(fps)
        except (TypeError, ValueError):
            fps_f = 30.0
        if not np.isfinite(fps_f) or fps_f <= 0.0:
            fps_f = 30.0
        self._fps = fps_f
        self._proc: Optional[subprocess.Popen] = None
        self._fallback: Optional[cv2.VideoWriter] = None
        self._opened = False
        self._lossless = False
        self._stderr_thread: Optional[threading.Thread] = None
        self._stderr_tail_buf = bytearray()
        self._stderr_tail_truncated = False
        self._stderr_lock = threading.Lock()
        self._open()

    def _drain_stderr(self) -> None:
        """Continuously drain ffmpeg stderr so a full pipe buffer can never
        deadlock the frame writer blocked on stdin. Keeps only the tail for
        diagnostics."""
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for chunk in iter(lambda: proc.stderr.read(4096), b""):
                if not chunk:
                    break
                with self._stderr_lock:
                    self._stderr_tail_buf.extend(chunk)
                    if len(self._stderr_tail_buf) > 8192:
                        del self._stderr_tail_buf[:-8192]
        except Exception as exc:
            # RM-326: this used to swallow the failure silently, which meant
            # the diagnostics the error path later reports were short by an
            # unknown amount with nothing saying so. The drain still must not
            # raise into the writer thread, but it must not lie either.
            with self._stderr_lock:
                self._stderr_tail_truncated = True
            logger.warning(
                "FFmpeg stderr drain stopped early; the diagnostic tail is "
                "incomplete: %s", exc, exc_info=True,
            )

    def _stderr_tail(self) -> str:
        with self._stderr_lock:
            text = self._stderr_tail_buf.decode(
                "utf-8", errors="replace")[-400:]
            if getattr(self, "_stderr_tail_truncated", False):
                return (
                    "[the FFmpeg diagnostic tail is incomplete; the reader "
                    "stopped early] " + text
                )
            return text

    def _open(self):
        if shutil.which("ffmpeg") is None:
            self._open_fallback("ffmpeg not on PATH")
            return
        try:
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostats",
                "-f", "rawvideo", "-pix_fmt", self._pixel_format,
                "-s", f"{self._width}x{self._height}",
                "-r", f"{self._fps:.6f}",
                "-i", "-",
                "-c:v", "ffv1", "-level", "3", "-coder", "1",
                "-context", "1", "-g", "1", "-slices", "16",
                "-slicecrc", "1",
                "-pix_fmt", self._pixel_format,
                self._path,
            ]
            self._proc = popen_process(
                cmd, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr, name="vsr-ffv1-stderr", daemon=True,
            )
            self._stderr_thread.start()
            self._opened = True
            self._lossless = True
            logger.info(
                f"Intermediate writer: FFV1 lossless via ffmpeg stdin "
                f"({self._width}x{self._height} @ {self._fps:.2f} fps, "
                f"{self._pixel_format})"
            )
        except Exception as exc:
            self._open_fallback(f"ffmpeg Popen failed: {exc}")

    def _open_fallback(self, reason: str) -> None:
        if not self._allow_lossy_fallback:
            logger.warning("Lossless FFV1 writer unavailable (%s)", reason)
            self._opened = False
            self._lossless = False
            return
        logger.warning(
            f"Lossless intermediate unavailable ({reason}); "
            f"falling back to mp4v writer."
        )
        fallback_path = self._path
        if fallback_path.lower().endswith(".mkv"):
            fallback_path = fallback_path[:-4] + ".mp4"
            self._path = fallback_path
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self._fallback = cv2.VideoWriter(
            fallback_path, fourcc, self._fps, (self._width, self._height),
            isColor=self._pixel_format != "gray",
        )
        self._opened = self._fallback.isOpened()
        self._lossless = False

    @property
    def path(self) -> str:
        return self._path

    @property
    def lossless(self) -> bool:
        return self._lossless

    @property
    def pixel_format(self) -> str:
        return self._pixel_format

    def isOpened(self) -> bool:
        return self._opened

    def write(self, frame: np.ndarray) -> None:
        if frame is None:
            return
        if frame.dtype != self._dtype:
            if self._dtype == np.uint16:
                frame = np.clip(frame, 0, 65535).astype(np.uint16)
            else:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
        if not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame)
        if self._proc is not None and self._proc.stdin is not None:
            if self._proc.poll() is not None:
                raise MediaWriteError(
                    "The intermediate video writer stopped before the current "
                    "frame was saved; the partial output was discarded.",
                    reason="intermediate_writer_died",
                    path=self._path,
                    detail=(
                        f"FFV1 ffmpeg process exited with code "
                        f"{self._proc.returncode} before frame could be written"
                    ),
                )
            try:
                self._proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError) as exc:
                # stderr is drained by a background thread; read the buffered
                # tail instead of the pipe (reading it here would race the
                # drainer and could block).
                stderr_excerpt = self._stderr_tail()
                logger.error(
                    f"FFV1 ffmpeg stdin broke after writing frames: {exc}"
                    + (f"\nffmpeg stderr: {stderr_excerpt}" if stderr_excerpt else "")
                )
                raise MediaWriteError(
                    "The intermediate video writer stopped while saving a frame; "
                    "the partial output was discarded.",
                    reason="intermediate_writer_died",
                    path=self._path,
                    detail=(str(exc)
                            + (f"; ffmpeg stderr: {stderr_excerpt}"
                               if stderr_excerpt else "")),
                ) from exc
        elif self._fallback is not None:
            self._fallback.write(frame)

    def release(self) -> None:
        """Flush and close the writer, raising when the encode did not finish.

        RM-139: a flush timeout or a nonzero ffmpeg exit means the intermediate
        on disk is truncated. Report it as a typed ``MediaWriteError`` instead of
        logging a warning and letting the pipeline promote a partial result. The
        process handles are cleared before raising so a second (cleanup) release
        is a no-op.
        """
        failure: Optional[MediaWriteError] = None
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            timed_out = False
            try:
                self._proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                timed_out = True
                logger.warning("FFV1 ffmpeg flush timeout; killing")
                self._proc.kill()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            stderr_thread = getattr(self, "_stderr_thread", None)
            if stderr_thread is not None:
                stderr_thread.join(timeout=5.0)
                self._stderr_thread = None
            returncode = self._proc.returncode
            if self._proc.stderr is not None:
                try:
                    self._proc.stderr.close()
                except Exception:
                    pass
            self._proc = None
            if timed_out:
                failure = MediaWriteError(
                    "The lossless intermediate did not finish writing in time. "
                    "The partial file was discarded; try again, ideally on a "
                    "faster or less busy drive.",
                    reason="intermediate_writer_timeout",
                    path=self._path,
                    detail=self._stderr_tail(),
                )
            elif returncode not in (0, None):
                failure = MediaWriteError(
                    "The lossless intermediate encoder failed, so the "
                    "processed frames are incomplete. The partial file was "
                    "discarded.",
                    reason="intermediate_writer_failed",
                    path=self._path,
                    detail=(
                        f"ffmpeg exit code {returncode}"
                        + (f": {self._stderr_tail()}" if self._stderr_tail() else "")
                    ),
                )
        if self._fallback is not None:
            try:
                self._fallback.release()
            except Exception:
                pass
            self._fallback = None
        if failure is not None:
            self._opened = False
            logger.error("%s (%s)", failure.user_message, failure.detail)
            raise failure

    def terminate(self, timeout: float = 2.0) -> None:
        """Abort the active ffmpeg writer process during app shutdown."""
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            _terminate_subprocess(self._proc, timeout=timeout)
            stderr_thread = getattr(self, "_stderr_thread", None)
            if stderr_thread is not None:
                stderr_thread.join(timeout=2.0)
                self._stderr_thread = None
            if self._proc.stderr is not None:
                try:
                    self._proc.stderr.close()
                except Exception:
                    pass
            self._proc = None
        if self._fallback is not None:
            try:
                self._fallback.release()
            except Exception:
                pass
            self._fallback = None


class _FrameSequenceWriter:
    """Write each frame as a numbered PNG to a directory.

    RM-35 follow-up: when ``output_frames`` is enabled, the processed
    frames are written as individual images instead of going through
    the video encode pipeline.
    """

    def __init__(self, out_dir: str, prefix: str = "frame", ext: str = ".png",
                 start_index: int = 0):
        self._dir = Path(out_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._prefix = prefix
        self._ext = ext
        self._idx = max(0, int(start_index))

    def write(self, frame) -> None:
        name = f"{self._prefix}_{self._idx:06d}{self._ext}"
        target = self._dir / name
        # RM-139: the writer reports failure by returning False (full disk,
        # permissions, unsupported depth). Swallowing that would advance the
        # frame index and the resume checkpoint past a frame that is not on
        # disk, so fail closed before the index moves.
        ok = safe_imwrite(target, frame)
        if not ok:
            raise MediaWriteError(
                "A processed frame could not be written to disk, so the "
                "output is incomplete. Check free space and folder "
                "permissions, then run the job again.",
                reason="frame_write_failed",
                path=str(target),
                detail=f"the image writer returned False for {target}",
            )
        self._idx += 1

    def release(self) -> None:
        pass
