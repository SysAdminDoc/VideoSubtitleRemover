"""Configuration, settings I/O, and preset library."""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from backend.i18n import N_, normalise_locale_tag, tr
from backend.config_schema import (
    CONFIG_SCHEMA_VERSION,
    GUI_SETTINGS_FORMAT,
    gui_config_kwargs,
    migrate_gui_settings,
    serialize_dataclass_config,
)
from backend.failure_reason import normalize_failure_reason
from backend.region_keyframes import normalize_region_keyframe_tracks
from backend.mask_corrections import normalize_mask_correction_list
from backend.platform_paths import app_data_dir, migrate_legacy_home_data_dir
from gui.state_lock import state_file_lock
from gui.theme import Theme, normalize_text_scale_percent

logger = logging.getLogger(__name__)

_settings_load_notice: Optional[str] = None
_preset_import_notice: Optional[str] = None


def _set_settings_load_notice(message: str):
    global _settings_load_notice
    _settings_load_notice = message


# -- Persistence outcomes ---------------------------------------------------


PERSIST_SETTINGS = "settings"
PERSIST_QUEUE = "queue"
PERSIST_PRESETS = "presets"

_PERSIST_LABELS = {
    PERSIST_SETTINGS: "settings",
    PERSIST_QUEUE: "queue state",
    PERSIST_PRESETS: "presets",
}


@dataclass(frozen=True)
class PersistenceResult:
    """Typed outcome of a user-state write.

    RM-144: settings, queue, and preset writes used to be swallowed, so a full
    disk or a locked profile directory looked identical to a successful save.
    Every save now reports what happened with actionable retry guidance.
    """

    ok: bool
    kind: str
    path: str = ""
    error: str = ""
    read_only: bool = False

    def __bool__(self) -> bool:
        return self.ok

    def message(self) -> str:
        label = _PERSIST_LABELS.get(self.kind, self.kind)
        if self.ok:
            return f"Saved {label}."
        if self.read_only:
            return (
                f"Your {label} file was written by a newer version, so it is "
                "open read-only and was not overwritten. Use Export a copy to "
                "save a file this version can write."
            )
        detail = f" ({self.error})" if self.error else ""
        return (
            f"Could not save {label}{detail}. Check free disk space and that "
            f"{self.path or 'the profile folder'} is writable, then try again."
        )


_persistence_observer: Optional[Callable[["PersistenceResult"], None]] = None


def set_persistence_observer(
    callback: Optional[Callable[["PersistenceResult"], None]],
) -> None:
    """Register a UI sink for failed user-state writes."""
    global _persistence_observer
    _persistence_observer = callback


def _report_persistence(result: "PersistenceResult") -> "PersistenceResult":
    if result.ok:
        return result
    observer = _persistence_observer
    if observer is not None:
        try:
            observer(result)
        except Exception:
            logger.warning("Persistence observer raised", exc_info=True)
    return result


def consume_settings_load_notice() -> Optional[str]:
    """Return and clear the last settings-load notice for startup UI."""
    global _settings_load_notice
    notice = _settings_load_notice
    _settings_load_notice = None
    return notice


def _set_preset_import_notice(message: Optional[str]):
    global _preset_import_notice
    _preset_import_notice = message


def consume_preset_import_notice() -> Optional[str]:
    """Return and clear the last preset-import notice for GUI feedback."""
    global _preset_import_notice
    notice = _preset_import_notice
    _preset_import_notice = None
    return notice

# -- App identity -----------------------------------------------------------

APP_NAME = "Video Subtitle Remover Pro"
APP_VERSION = "3.42.0"
APP_AUTHOR = "SysAdminDoc"

migrate_legacy_home_data_dir()
LOG_DIR = app_data_dir()
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "vsr_pro.log"
SETTINGS_FILE = LOG_DIR / "settings.json"
QUEUE_STATE_FILE = LOG_DIR / "queue_state.json"
MAX_JSON_OBJECT_BYTES = 1 * 1024 * 1024
QUEUE_STATE_SCHEMA = 5
_queue_state_io_lock = threading.RLock()
# RM-314: every process that persists shared user state takes this
# cross-process lock first. The thread lock above only orders writers
# inside one process; a second GUI or a CLI run is a different one.
STATE_LOCK_FILE = LOG_DIR / "state.lock"


def shared_state_lock(timeout: float = 10.0):
    """Serialize a shared-state read-modify-write across processes."""
    return state_file_lock(STATE_LOCK_FILE, timeout=timeout)

# Bump VSR_SETTINGS_FORMAT whenever settings.json keys are renamed or
# semantics change. _migrate_settings() must learn the upgrade path so
# users never silently lose state on an in-place upgrade.
# Format 1 -> 2 (B-1, v3.13 GUI wiring pass): added loudnorm_target,
# multi_audio_passthrough, decode_hw_accel, prefetch_decode,
# prefetch_queue_size, input_fps, quality_report_sheet,
# remove_subtitles, remove_chyrons, chyron_min_hits, karaoke_grouping,
# karaoke_x_gap_px, karaoke_y_overlap. All have backend-default values
# so a missing key in a format-1 file resolves to the same behaviour
# users saw before the bump -- no field-rename migration needed.
# Format 2 -> 3: added subtitle_region_spans for time-ranged manual masks.
# Format 3 -> 4: added rife_fast_stride for opt-in keyframe interpolation.
# Format 4 -> 5: payloads are tied to the canonical backend config schema.
# Format 5 -> 6: work_directory becomes an end-to-end backend storage policy.
# Format 6 -> 7: added interpolated moving-region keyframe tracks.
# Format 7 -> 8: added persisted 100-200 percent interface text scaling.
# Format 8 -> 9: added persisted System/English/catalog locale preference.
# Format 9 -> 10: added ordered add/subtract mask-correction semantics.
# Format 10 -> 11: added lossless matte export/import interchange settings.
VSR_SETTINGS_FORMAT = GUI_SETTINGS_FORMAT

# -- Enums ------------------------------------------------------------------


class InpaintMode(Enum):
    AUTO = "Auto"
    STTN = "STTN"
    LAMA = "LAMA"
    PROPAINTER = "ProPainter"


class ProcessingStatus(Enum):
    IDLE = "idle"
    LOADING = "loading"
    DETECTING = "detecting"
    PROCESSING = "processing"
    MERGING = "merging"
    COMPLETE = "complete"
    ERROR = "error"
    PAUSED = "paused"
    CANCELLED = "cancelled"


STATUS_UI = None  # legacy name; use status_ui() instead

_STATUS_LABELS = {
    ProcessingStatus.IDLE: N_("Ready"),
    ProcessingStatus.LOADING: N_("Loading"),
    ProcessingStatus.DETECTING: N_("Scanning"),
    ProcessingStatus.PROCESSING: N_("Removing"),
    ProcessingStatus.MERGING: N_("Finishing"),
    ProcessingStatus.COMPLETE: N_("Complete"),
    ProcessingStatus.ERROR: N_("Needs attention"),
    ProcessingStatus.PAUSED: N_("Paused"),
    ProcessingStatus.CANCELLED: N_("Stopped"),
}

_STATUS_THEME_KEYS = {
    ProcessingStatus.IDLE: ("TEXT_SECONDARY", "BG_TERTIARY"),
    ProcessingStatus.LOADING: ("INFO", "INFO_BG"),
    ProcessingStatus.DETECTING: ("INFO", "INFO_BG"),
    ProcessingStatus.PROCESSING: ("SUCCESS", "SUCCESS_BG"),
    ProcessingStatus.MERGING: ("WARNING", "WARNING_BG"),
    ProcessingStatus.COMPLETE: ("SUCCESS", "SUCCESS_BG"),
    ProcessingStatus.ERROR: ("ERROR", "ERROR_BG"),
    ProcessingStatus.PAUSED: ("WARNING", "WARNING_BG"),
    ProcessingStatus.CANCELLED: ("TEXT_MUTED", "BG_TERTIARY"),
}

# -- Coercion helpers -------------------------------------------------------


def _coerce_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off", ""}:
            return False
    return default


def _coerce_int(value, default: int, min_value: Optional[int] = None,
                max_value: Optional[int] = None) -> int:
    try:
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError("non-finite float")
        coerced = int(fv)
    except (TypeError, ValueError):
        coerced = default
    if min_value is not None:
        coerced = max(min_value, coerced)
    if max_value is not None:
        coerced = min(max_value, coerced)
    return coerced


def _coerce_float(value, default: float, min_value: Optional[float] = None,
                  max_value: Optional[float] = None) -> float:
    try:
        coerced = float(value)
        if not math.isfinite(coerced):
            raise ValueError("non-finite float")
    except (TypeError, ValueError):
        coerced = default
    if min_value is not None:
        coerced = max(min_value, coerced)
    if max_value is not None:
        coerced = min(max_value, coerced)
    return coerced


def _coerce_text(value, default: str, max_length: int = 256) -> str:
    if isinstance(value, str):
        text = value.strip()
        if len(text) > max_length:
            text = text[:max_length]
        return text
    return default


def _coerce_rect(value, *, label: Optional[str] = None,
                 warn_invalid: bool = False) -> Optional[Tuple[int, int, int, int]]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        if warn_invalid:
            logger.warning("Discarding invalid %s rectangle: %r",
                           label or "region", value)
        return None
    try:
        x1, y1, x2, y2 = [int(float(v)) for v in value]
    except (TypeError, ValueError):
        if warn_invalid:
            logger.warning("Discarding invalid %s rectangle: %r",
                           label or "region", value)
        return None
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = max(0, x2), max(0, y2)
    if x2 <= x1 or y2 <= y1:
        if warn_invalid:
            logger.warning("Discarding invalid %s rectangle: %r",
                           label or "region", value)
        return None
    return (x1, y1, x2, y2)


def _coerce_rect_list(value, *, label: Optional[str] = None,
                      warn_invalid: bool = False) -> Optional[List[Tuple[int, int, int, int]]]:
    if not isinstance(value, (list, tuple)):
        if warn_invalid:
            logger.warning("Discarding invalid %s rectangle list: %r",
                           label or "regions", value)
        return None
    rects = []
    for index, item in enumerate(value):
        item_label = f"{label or 'regions'}[{index}]"
        rect = _coerce_rect(item, label=item_label, warn_invalid=warn_invalid)
        if rect:
            rects.append(rect)
    return rects or None


def _coerce_region_span(value, *, label: Optional[str] = None,
                        warn_invalid: bool = False) -> Optional[dict]:
    rect_source = None
    start = 0.0
    end = 0.0
    clean_reference = None
    if isinstance(value, dict):
        rect_source = (
            value.get("rect")
            or value.get("region")
            or value.get("box")
        )
        if rect_source is None and all(k in value for k in ("x1", "y1", "x2", "y2")):
            rect_source = [value.get("x1"), value.get("y1"),
                           value.get("x2"), value.get("y2")]
        start = value.get("start", value.get("start_seconds", 0.0))
        end = value.get("end", value.get("end_seconds", 0.0))
        from backend.reference_fill import normalize_clean_reference
        clean_reference = normalize_clean_reference(
            value.get("clean_reference", value.get("cleanReference")))
    elif isinstance(value, (list, tuple)):
        if len(value) == 4:
            rect_source = value
        elif len(value) == 6:
            rect_source = value[:4]
            start = value[4]
            end = value[5]
        elif len(value) == 3:
            rect_source = value[0]
            start = value[1]
            end = value[2]
    rect = _coerce_rect(rect_source, label=label, warn_invalid=warn_invalid)
    if rect is None:
        return None
    start_s = _coerce_float(start, 0.0, 0.0)
    end_s = _coerce_float(end, 0.0, 0.0)
    if end_s and end_s <= start_s:
        end_s = 0.0
    result = {"rect": rect, "start": start_s, "end": end_s}
    if clean_reference is not None:
        result["clean_reference"] = clean_reference
    return result


def _coerce_region_span_list(value, *, label: Optional[str] = None,
                             warn_invalid: bool = False) -> Optional[List[dict]]:
    if not isinstance(value, (list, tuple)):
        if warn_invalid:
            logger.warning("Discarding invalid %s span list: %r",
                           label or "region spans", value)
        return None
    spans = []
    for index, item in enumerate(value):
        item_label = f"{label or 'region_spans'}[{index}]"
        span = _coerce_region_span(
            item, label=item_label, warn_invalid=warn_invalid)
        if span:
            spans.append(span)
    return spans or None


_GUI_MODE_MAP = {
    "auto": InpaintMode.AUTO,
    "sttn": InpaintMode.STTN,
    "lama": InpaintMode.LAMA,
    "propainter": InpaintMode.PROPAINTER,
    "pro painter": InpaintMode.PROPAINTER,
}


MODE_KIND_GUI = "gui"
MODE_KIND_BACKEND_ONLY = "backend-only"
MODE_KIND_UNKNOWN = "unknown"


def classify_inpaint_mode(value) -> str:
    """Return whether a mode value is a GUI mode, backend-only, or invalid.

    RM-143: an unknown value used to fall through to STTN, so an import or
    preset apply could report success while the effective algorithm silently
    diverged from what the user asked for.
    """
    if isinstance(value, InpaintMode):
        return MODE_KIND_GUI
    if not isinstance(value, str):
        return MODE_KIND_UNKNOWN
    normalized = value.strip().casefold()
    if not normalized:
        return MODE_KIND_UNKNOWN
    if normalized in _GUI_MODE_MAP:
        return MODE_KIND_GUI
    try:
        from backend.config import is_known_backend_mode
    except Exception:
        return MODE_KIND_UNKNOWN
    return (
        MODE_KIND_BACKEND_ONLY if is_known_backend_mode(value)
        else MODE_KIND_UNKNOWN
    )


def _unknown_mode_message(value, *, kept: str) -> str:
    shown = value if isinstance(value, str) and value.strip() else repr(value)
    return (
        f"Inpaint mode '{shown}' is not a recognised mode. It was rejected and "
        f"{kept} was kept. Choose a mode in the app or pass a valid --mode."
    )


def _coerce_gui_mode(value, default: InpaintMode = InpaintMode.STTN) -> InpaintMode:
    if isinstance(value, InpaintMode):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in _GUI_MODE_MAP:
            return _GUI_MODE_MAP[normalized]
    return default


def _notice_for_inpaint_mode(value) -> bool:
    """Surface how a loaded settings mode was handled.

    Returns ``True`` when the value must be quarantined (dropped) instead of
    loaded. A backend-only mode keeps its existing compatibility notice and is
    still coerced to STTN for the session; an unknown value is rejected.
    """
    kind = classify_inpaint_mode(value)
    if kind == MODE_KIND_GUI:
        return False
    if kind == MODE_KIND_BACKEND_ONLY:
        _set_settings_load_notice(
            f"Inpaint mode '{value}' runs only from the command line; the app "
            "is using STTN this session. Run it with --mode to keep that mode."
        )
        return False
    if value is None:
        return False
    _set_settings_load_notice(
        _unknown_mode_message(value, kept="the previous mode"))
    return True


# -- ProcessingConfig -------------------------------------------------------


@dataclass
class ProcessingConfig:
    """Configuration for subtitle removal processing."""
    mode: InpaintMode = InpaintMode.STTN
    use_gpu: bool = True
    gpu_id: int = 0
    # Accelerator family of the selected GPU. DirectML devices are
    # driven by the ONNX Runtime DirectML EP and must reach the
    # backend as device="directml", never as "cuda:N" -- probing
    # CUDA for a DirectML adapter fails and silently lands on CPU.
    gpu_backend: str = ""

    # Legacy field name retained for settings compatibility. The fixed mask is
    # engine-independent and applies to Auto, STTN, LaMa, and ProPainter.
    sttn_skip_detection: bool = False
    sttn_neighbor_stride: int = 10
    sttn_reference_length: int = 10
    sttn_max_load_num: int = 30

    lama_super_fast: bool = False

    subtitle_area: Optional[Tuple[int, int, int, int]] = None
    detection_lang: str = "en"
    detection_engine: str = "auto"
    rapidocr_variant: str = "v6"
    paddleocr_variant: str = "mobile"
    language_mask_filter: bool = False
    detection_threshold: float = 0.5
    detection_vertical: bool = False
    whisper_fallback: bool = False
    whisper_backend: str = "faster-whisper"
    whisper_model_size: str = "tiny"
    whisper_model_path: str = ""
    whisper_queue_seconds: float = 3.0
    whisper_vad_model: str = ""
    whisper_vad_threshold: float = 0.5
    whisper_min_speech_duration: float = 0.0
    upscale_factor: int = 0
    film_grain_strength: float = 0.0
    swinir_restore: bool = False
    seedvr2_restore: bool = False
    preserve_color_metadata: bool = True
    watermark_image: str = ""
    watermark_position: str = "bottom-right"
    watermark_opacity: float = 1.0
    watermark_margin: int = 16
    restyle_subtitle: str = ""
    restyle_style: str = ""
    translation_enabled: bool = False
    translation_srt: str = ""
    translation_source_srt: str = ""
    translation_provider: str = "command"
    translation_source_lang: str = "auto"
    translation_target_lang: str = ""
    translation_command: str = ""
    translation_style: str = ""
    translation_timeout_seconds: float = 300.0
    nle_sidecar: str = "off"

    time_start: float = 0.0
    time_end: float = 0.0

    detection_frame_skip: int = 0
    mask_dilate_px: int = 8
    auto_dilate_enable: bool = False
    mask_feather_px: int = 4
    confidence_weighted_dilation: bool = False
    confidence_dilation_scale: float = 1.5
    lama_tile_size: int = 512
    lama_tile_overlap: int = 64
    temporal_smooth_radius: int = 0

    tbe_enable: bool = True
    tbe_min_coverage: int = 3
    tbe_use_median: bool = True

    tbe_flow_warp: bool = False
    tbe_flow_estimator: str = "dis"
    tbe_global_motion_align: bool = True
    poisson_seam_enable: bool = False
    translucency_enable: bool = True
    tbe_scene_cut_split: bool = True
    tbe_scene_cut_threshold: float = 0.35
    tbe_scene_cut_use_pyscenedetect: bool = False
    tbe_scene_cut_use_transnetv2: bool = False
    detection_denoise: bool = False
    sam2_refine: bool = False
    matanyone_refine: bool = False
    cotracker_propagate: bool = False
    rife_fast_stride: int = 0
    edge_ring_px: int = 2

    subtitle_areas: Optional[List[Tuple[int, int, int, int]]] = None
    subtitle_region_spans: Optional[List[dict]] = None
    subtitle_region_keyframes: Optional[List[dict]] = None
    manual_mask_corrections: Optional[List[dict]] = None
    auto_band: bool = False
    export_srt: bool = False
    ocr_fix_enable: bool = False
    export_mask_video: bool = False
    mask_export_format: str = "ffv1"
    mask_import_path: str = ""
    mask_import_mode: str = "replace"
    # RM-153: an approved matte frozen as this item's authoritative mask.
    # Per-item by nature -- it names one source file and one frame range --
    # so it lives on the item's config snapshot, not the global defaults.
    frozen_matte: dict = field(default_factory=dict)
    # RM-155: run each job in a child process so a fatal native fault kills
    # only that item. Off by default: isolation costs a process start and
    # a model reload per item, which the in-process cached remover avoids,
    # so the trade is the user's to make rather than ours to assume.
    job_isolation: bool = False
    adaptive_batch: bool = True
    gpu_oom_recovery: bool = True
    temporal_mask_union: bool = False
    temporal_mask_window: int = 3
    mask_fade_in_frames: int = 0
    mask_fade_out_frames: int = 0
    batch_max_retries: int = 0
    batch_retry_backoff_seconds: float = 5.0

    auto_exposure_threshold: float = 0.55
    deinterlace: bool = False
    deinterlace_auto: bool = True
    keyframe_detection: bool = False
    quality_report: bool = False

    kalman_tracking: bool = True
    kalman_iou_threshold: float = 0.3
    kalman_max_age: int = 2
    phash_skip_enable: bool = True
    phash_skip_distance: int = 4
    colour_tune_enable: bool = False
    colour_tune_tolerance: int = 25

    output_format: str = "mp4"
    preserve_audio: bool = True
    output_quality: int = 23
    use_hw_encode: bool = True
    d3d12_accel: bool = False
    output_codec: str = "h264"

    loudnorm_target: float = 0.0
    multi_audio_passthrough: bool = True
    decode_hw_accel: str = "off"
    prefetch_decode: bool = True
    prefetch_queue_size: int = 0
    input_fps: float = 24.0
    quality_report_sheet: bool = False
    # RM-325: re-run the detector over the repaired region and report
    # what survived. On by default; the CLI can skip it.
    verify_removal: bool = True
    remove_subtitles: bool = True
    remove_chyrons: bool = True
    chyron_min_hits: int = 90
    karaoke_grouping: bool = False
    karaoke_x_gap_px: int = 20
    karaoke_y_overlap: float = 0.5

    # UI state (persisted across sessions)
    window_geometry: str = ""
    # RM-340: geometry alone loses a maximized window, which reopens as
    # the restored size it had before it was maximized.
    window_maximized: bool = False
    adv_panel_open: bool = False
    log_panel_open: bool = False
    onboarding_seen: bool = False
    high_contrast: bool = False
    text_scale_percent: int = 100
    ui_locale: str = "system"
    rtl_layout: bool = False
    update_check: bool = False
    json_log_enabled: bool = False
    notify_on_completion: bool = True
    output_frames: bool = False
    work_directory: str = ""

    def to_dict(self) -> dict:
        payload = serialize_dataclass_config(self)
        payload["vsr_settings_format"] = VSR_SETTINGS_FORMAT
        payload["config_schema_version"] = CONFIG_SCHEMA_VERSION
        return payload

    def normalized(self) -> "ProcessingConfig":
        self.mode = _coerce_gui_mode(self.mode)
        self.use_gpu = _coerce_bool(self.use_gpu, True)
        self.gpu_id = max(0, _coerce_int(self.gpu_id, 0))
        self.gpu_backend = _coerce_text(self.gpu_backend, "", 32).lower()
        self.sttn_skip_detection = _coerce_bool(self.sttn_skip_detection, False)
        self.sttn_neighbor_stride = _coerce_int(self.sttn_neighbor_stride, 10, 5, 30)
        self.sttn_reference_length = _coerce_int(self.sttn_reference_length, 10, 5, 30)
        self.sttn_max_load_num = _coerce_int(self.sttn_max_load_num, 30, 10, 100)
        self.lama_super_fast = _coerce_bool(self.lama_super_fast, False)
        self.subtitle_area = _coerce_rect(self.subtitle_area)
        self.subtitle_areas = _coerce_rect_list(self.subtitle_areas)
        self.subtitle_region_spans = _coerce_region_span_list(
            self.subtitle_region_spans)
        self.subtitle_region_keyframes = normalize_region_keyframe_tracks(
            self.subtitle_region_keyframes)
        self.manual_mask_corrections = normalize_mask_correction_list(
            self.manual_mask_corrections)
        self.detection_lang = _coerce_text(self.detection_lang, "en", 24).lower()
        self.detection_engine = _coerce_text(
            self.detection_engine, "auto", 24).lower()
        if self.detection_engine not in {
            "auto", "rapidocr", "opencv-dnn", "paddleocr",
            "opencv", "surya", "vlm-florence2", "vlm-qwen25vl",
            "vlm-paddleocr-vl", "vlm-paddleocr-vl-llama",
        }:
            # RM-332: an unknown engine still coerces, because a settings file
            # from a newer build must not stop this one starting. A retired
            # engine is different: the user chose it, so say what happened
            # instead of resetting in silence.
            from backend.detection import RETIRED_OCR_ENGINES

            retired = RETIRED_OCR_ENGINES.get(self.detection_engine)
            if retired:
                _set_settings_load_notice(
                    f"The {self.detection_engine} detector was retired: "
                    f"{retired} Detection is set to Automatic."
                )
            self.detection_engine = "auto"
        self.rapidocr_variant = _coerce_text(
            self.rapidocr_variant, "v6", 16).lower()
        if self.rapidocr_variant in {"5", "pp-ocrv5", "ppocrv5"}:
            self.rapidocr_variant = "v5"
        elif self.rapidocr_variant not in {"v5", "v6"}:
            self.rapidocr_variant = "v6"
        # PP-OCRv5 families plus the PP-OCRv6 tiers added in paddleocr 3.7.0.
        # The canonical v6 form is "v6-<tier>"; see backend.ocr_variants.
        # Imported here rather than at module scope to keep the translated
        # string line references in this file stable.
        from backend.ocr_variants import normalize_paddleocr_variant

        self.paddleocr_variant = normalize_paddleocr_variant(
            _coerce_text(self.paddleocr_variant, "mobile", 24)
        )
        self.language_mask_filter = _coerce_bool(
            self.language_mask_filter, False)
        self.detection_threshold = _coerce_float(self.detection_threshold, 0.5, 0.1, 0.9)
        self.detection_vertical = _coerce_bool(self.detection_vertical, False)
        self.whisper_fallback = _coerce_bool(self.whisper_fallback, False)
        wb = _coerce_text(self.whisper_backend, "faster-whisper", 32).lower()
        if wb in {"faster", "faster_whisper"}:
            wb = "faster-whisper"
        if wb not in {"faster-whisper", "ffmpeg"}:
            wb = "faster-whisper"
        self.whisper_backend = wb
        wm = _coerce_text(self.whisper_model_size, "tiny", 16).lower()
        if wm not in {"tiny", "base", "small", "medium", "large",
                       "large-v2", "large-v3"}:
            wm = "tiny"
        self.whisper_model_size = wm
        self.whisper_model_path = _coerce_text(self.whisper_model_path, "", 512)
        self.whisper_queue_seconds = _coerce_float(
            self.whisper_queue_seconds, 3.0, 0.02, 3600.0)
        upscale = _coerce_int(self.upscale_factor, 0, 0, 4)
        if upscale not in (0, 2, 3, 4):
            upscale = 0
        self.upscale_factor = upscale
        self.film_grain_strength = _coerce_float(
            self.film_grain_strength, 0.0, 0.0, 0.5)
        self.swinir_restore = _coerce_bool(self.swinir_restore, False)
        self.seedvr2_restore = _coerce_bool(self.seedvr2_restore, False)
        self.preserve_color_metadata = _coerce_bool(
            self.preserve_color_metadata, True)
        self.watermark_image = _coerce_text(self.watermark_image, "", 1024)
        wm_pos = _coerce_text(
            self.watermark_position, "bottom-right", 32).lower()
        if wm_pos not in {
            "top-left", "top-right", "bottom-left", "bottom-right", "center",
        }:
            wm_pos = "bottom-right"
        self.watermark_position = wm_pos
        self.watermark_opacity = _coerce_float(
            self.watermark_opacity, 1.0, 0.0, 1.0)
        self.watermark_margin = _coerce_int(
            self.watermark_margin, 16, 0, 500)
        self.restyle_subtitle = _coerce_text(
            self.restyle_subtitle, "", 1024)
        self.restyle_style = _coerce_text(self.restyle_style, "", 512)
        from backend.subtitle_translation import (
            normalize_language_tag,
            normalize_provider_name,
        )
        self.translation_enabled = _coerce_bool(
            self.translation_enabled, False)
        self.translation_srt = _coerce_text(
            self.translation_srt, "", 2048)
        self.translation_source_srt = _coerce_text(
            self.translation_source_srt, "", 2048)
        self.translation_provider = normalize_provider_name(
            self.translation_provider)
        self.translation_source_lang = normalize_language_tag(
            self.translation_source_lang, "auto")
        self.translation_target_lang = normalize_language_tag(
            self.translation_target_lang)
        self.translation_command = _coerce_text(
            self.translation_command, "", 2048)
        self.translation_style = _coerce_text(
            self.translation_style, "", 512)
        self.translation_timeout_seconds = _coerce_float(
            self.translation_timeout_seconds, 300.0, 5.0, 3600.0)
        sidecar = _coerce_text(self.nle_sidecar, "off", 16).lower()
        if sidecar not in {"off", "edl", "fcpxml"}:
            sidecar = "off"
        self.nle_sidecar = sidecar
        self.time_start = max(0.0, _coerce_float(self.time_start, 0.0))
        self.time_end = max(0.0, _coerce_float(self.time_end, 0.0))
        if self.time_end and self.time_end < self.time_start:
            self.time_end = 0.0
        self.detection_frame_skip = _coerce_int(
            self.detection_frame_skip, 0, 0, 10)
        self.mask_dilate_px = _coerce_int(self.mask_dilate_px, 8, 0, 20)
        self.auto_dilate_enable = _coerce_bool(
            getattr(self, "auto_dilate_enable", False), False)
        self.mask_feather_px = _coerce_int(self.mask_feather_px, 4, 0, 15)
        self.tbe_enable = _coerce_bool(self.tbe_enable, True)
        self.tbe_min_coverage = _coerce_int(self.tbe_min_coverage, 3, 1, 10)
        self.tbe_use_median = _coerce_bool(self.tbe_use_median, True)
        self.tbe_flow_warp = _coerce_bool(self.tbe_flow_warp, False)
        self.tbe_flow_estimator = _coerce_text(
            self.tbe_flow_estimator, "dis", 16).lower()
        if self.tbe_flow_estimator not in {"dis", "farneback"}:
            self.tbe_flow_estimator = "dis"
        self.tbe_global_motion_align = _coerce_bool(
            self.tbe_global_motion_align, True)
        self.poisson_seam_enable = _coerce_bool(
            self.poisson_seam_enable, False)
        self.translucency_enable = _coerce_bool(
            getattr(self, "translucency_enable", True), True)
        self.tbe_scene_cut_split = _coerce_bool(self.tbe_scene_cut_split, True)
        self.tbe_scene_cut_threshold = _coerce_float(
            self.tbe_scene_cut_threshold, 0.35, 0.0, 1.0)
        self.tbe_scene_cut_use_pyscenedetect = _coerce_bool(
            self.tbe_scene_cut_use_pyscenedetect, False)
        self.tbe_scene_cut_use_transnetv2 = _coerce_bool(
            self.tbe_scene_cut_use_transnetv2, False)
        self.detection_denoise = _coerce_bool(self.detection_denoise, False)
        self.sam2_refine = _coerce_bool(self.sam2_refine, False)
        self.matanyone_refine = _coerce_bool(self.matanyone_refine, False)
        self.cotracker_propagate = _coerce_bool(self.cotracker_propagate, False)
        self.rife_fast_stride = _coerce_int(self.rife_fast_stride, 0, 0, 60)
        self.edge_ring_px = _coerce_int(self.edge_ring_px, 2, 0, 20)
        self.auto_band = _coerce_bool(self.auto_band, False)
        self.export_srt = _coerce_bool(self.export_srt, False)
        self.ocr_fix_enable = _coerce_bool(self.ocr_fix_enable, False)
        self.export_mask_video = _coerce_bool(self.export_mask_video, False)
        from backend.matte_interchange import (
            normalize_mask_export_format,
            normalize_mask_import_mode,
        )
        self.mask_export_format = normalize_mask_export_format(
            self.mask_export_format)
        self.mask_import_path = _coerce_text(
            self.mask_import_path, "", 2048)
        self.mask_import_mode = normalize_mask_import_mode(
            self.mask_import_mode)
        from backend.frozen_matte import normalize_frozen_matte
        # An unreadable freeze normalizes to {}, so the job re-derives its
        # mask instead of silently trusting a half-parsed record.
        self.frozen_matte = normalize_frozen_matte(self.frozen_matte)
        self.job_isolation = _coerce_bool(self.job_isolation, False)
        self.adaptive_batch = _coerce_bool(self.adaptive_batch, True)
        self.gpu_oom_recovery = _coerce_bool(self.gpu_oom_recovery, True)
        self.temporal_mask_union = _coerce_bool(self.temporal_mask_union, False)
        self.temporal_mask_window = _coerce_int(
            self.temporal_mask_window, 3, 1, 15)
        self.mask_fade_in_frames = _coerce_int(
            self.mask_fade_in_frames, 0, 0, 15)
        self.mask_fade_out_frames = _coerce_int(
            self.mask_fade_out_frames, 0, 0, 15)
        self.batch_max_retries = _coerce_int(self.batch_max_retries, 0, 0, 10)
        self.batch_retry_backoff_seconds = _coerce_float(
            self.batch_retry_backoff_seconds, 5.0, 0.0, 600.0)
        self.auto_exposure_threshold = _coerce_float(
            self.auto_exposure_threshold, 0.55, 0.0, 1.0)
        self.deinterlace = _coerce_bool(self.deinterlace, False)
        self.deinterlace_auto = _coerce_bool(self.deinterlace_auto, True)
        self.keyframe_detection = _coerce_bool(self.keyframe_detection, False)
        self.quality_report = _coerce_bool(self.quality_report, False)
        self.kalman_tracking = _coerce_bool(self.kalman_tracking, True)
        self.kalman_iou_threshold = _coerce_float(
            self.kalman_iou_threshold, 0.3, 0.01, 0.9)
        self.kalman_max_age = _coerce_int(self.kalman_max_age, 2, 1, 30)
        self.phash_skip_enable = _coerce_bool(self.phash_skip_enable, True)
        self.phash_skip_distance = _coerce_int(
            self.phash_skip_distance, 4, 0, 64)
        self.colour_tune_enable = _coerce_bool(self.colour_tune_enable, False)
        self.colour_tune_tolerance = _coerce_int(
            self.colour_tune_tolerance, 25, 1, 100)
        self.output_format = _coerce_text(
            self.output_format, "mp4", 8).lower()
        self.preserve_audio = _coerce_bool(self.preserve_audio, True)
        self.output_quality = _coerce_int(self.output_quality, 23, 15, 35)
        self.use_hw_encode = _coerce_bool(self.use_hw_encode, True)
        self.d3d12_accel = _coerce_bool(self.d3d12_accel, False)
        codec = _coerce_text(self.output_codec, "h264", 16).lower()
        if codec in {"hevc", "h.265"}:
            codec = "h265"
        if codec in {"h266", "h.266"}:
            codec = "vvc"
        if codec not in {"h264", "h265", "av1", "vvc"}:
            codec = "h264"
        self.output_codec = codec
        # Match backend semantics: 0.0 disables; anything outside the
        # LUFS range ffmpeg's loudnorm accepts (-70..-5) resets to 0.0
        # rather than clamping to a target the user never asked for.
        target = _coerce_float(self.loudnorm_target, 0.0)
        if target == 0.0 or -70.0 <= target <= -5.0:
            self.loudnorm_target = target
        else:
            self.loudnorm_target = 0.0
        self.multi_audio_passthrough = _coerce_bool(
            self.multi_audio_passthrough, True)
        accel = _coerce_text(self.decode_hw_accel, "off", 16).lower()
        if accel not in {
            "off", "auto", "any", "d3d11", "vaapi", "mfx", "pynv", "nvdec",
        }:
            accel = "off"
        self.decode_hw_accel = accel
        self.prefetch_decode = _coerce_bool(self.prefetch_decode, True)
        self.prefetch_queue_size = _coerce_int(
            self.prefetch_queue_size, 0, 0, 256)
        self.input_fps = _coerce_float(self.input_fps, 24.0, 1.0, 120.0)
        self.quality_report_sheet = _coerce_bool(
            self.quality_report_sheet, False)
        if self.quality_report_sheet:
            self.quality_report = True
        self.verify_removal = _coerce_bool(
            getattr(self, "verify_removal", True), True)
        self.remove_subtitles = _coerce_bool(self.remove_subtitles, True)
        self.remove_chyrons = _coerce_bool(self.remove_chyrons, True)
        self.chyron_min_hits = _coerce_int(self.chyron_min_hits, 90, 1, 9000)
        self.karaoke_grouping = _coerce_bool(self.karaoke_grouping, False)
        self.karaoke_x_gap_px = _coerce_int(
            self.karaoke_x_gap_px, 20, 0, 200)
        self.karaoke_y_overlap = _coerce_float(
            self.karaoke_y_overlap, 0.5, 0.0, 1.0)
        self.window_geometry = _coerce_text(self.window_geometry, "", 64)
        self.window_maximized = _coerce_bool(
            self.window_maximized, False)
        self.adv_panel_open = _coerce_bool(self.adv_panel_open, False)
        self.log_panel_open = _coerce_bool(self.log_panel_open, False)
        self.onboarding_seen = _coerce_bool(self.onboarding_seen, False)
        self.high_contrast = _coerce_bool(self.high_contrast, False)
        self.text_scale_percent = normalize_text_scale_percent(
            self.text_scale_percent)
        locale_choice = _coerce_text(self.ui_locale, "system", 32)
        if locale_choice.lower() == "system":
            self.ui_locale = "system"
        elif locale_choice.lower() in {"en", "english"}:
            self.ui_locale = "en"
        else:
            self.ui_locale = normalise_locale_tag(locale_choice) or "system"
        self.rtl_layout = _coerce_bool(self.rtl_layout, False)
        self.update_check = _coerce_bool(self.update_check, False)
        self.json_log_enabled = _coerce_bool(self.json_log_enabled, False)
        self.output_frames = _coerce_bool(self.output_frames, False)
        self.notify_on_completion = _coerce_bool(
            self.notify_on_completion, True)
        self.confidence_weighted_dilation = _coerce_bool(
            self.confidence_weighted_dilation, False)
        self.confidence_dilation_scale = _coerce_float(
            self.confidence_dilation_scale, 1.5, 0.1, 10.0)
        self.whisper_vad_model = _coerce_text(
            self.whisper_vad_model, "", 256)
        self.whisper_vad_threshold = _coerce_float(
            self.whisper_vad_threshold, 0.5, 0.0, 1.0)
        self.whisper_min_speech_duration = _coerce_float(
            self.whisper_min_speech_duration, 0.0, 0.0, 30.0)
        self.temporal_smooth_radius = _coerce_int(
            self.temporal_smooth_radius, 0, 0, 10)
        self.work_directory = _coerce_text(self.work_directory, "", 512)
        return self

    @classmethod
    def from_dict(cls, data: dict) -> "ProcessingConfig":
        kwargs = gui_config_kwargs(cls, data)
        # Retain actionable load diagnostics while the registry owns field
        # selection and normalization owns the final runtime shape.
        if "subtitle_area" in kwargs:
            raw = kwargs["subtitle_area"]
            kwargs["subtitle_area"] = _coerce_rect(
                raw, label="subtitle_area", warn_invalid=raw is not None)
        if "subtitle_areas" in kwargs:
            raw = kwargs["subtitle_areas"]
            kwargs["subtitle_areas"] = _coerce_rect_list(
                raw, label="subtitle_areas", warn_invalid=raw is not None)
        if "subtitle_region_spans" in kwargs:
            raw = kwargs["subtitle_region_spans"]
            kwargs["subtitle_region_spans"] = _coerce_region_span_list(
                raw, label="subtitle_region_spans", warn_invalid=raw is not None)
        if "subtitle_region_keyframes" in kwargs:
            kwargs["subtitle_region_keyframes"] = normalize_region_keyframe_tracks(
                kwargs["subtitle_region_keyframes"])
        return cls(**kwargs).normalized()


# -- QueueItem --------------------------------------------------------------


@dataclass
class QueueItem:
    """Represents an item in the processing queue."""
    id: str
    file_path: str
    output_path: str
    config: ProcessingConfig
    output_path_locked: bool = False
    status: ProcessingStatus = ProcessingStatus.IDLE
    progress: float = 0.0
    message: str = ""
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    # RM-279: closed-set classification of the last failure. Blank while the
    # item has not failed; see backend.failure_reason for the vocabulary.
    failure_reason: str = ""
    quality_report: Optional[dict] = None
    stage_timings: dict = field(default_factory=dict)
    detection_stats: dict = field(default_factory=dict)
    pause_checkpoint_path: str = ""
    soft_subtitle_streams: List[dict] = field(default_factory=list)
    soft_subtitle_probe_done: bool = False
    soft_subtitle_action: str = "burned_in"
    cancel_requested: bool = False
    retry_config: Optional[dict] = None
    retry_attempts: int = 0
    retry_errors: List[str] = field(default_factory=list)
    mask_export: dict = field(default_factory=dict)
    mask_import: dict = field(default_factory=dict)
    timing_report: dict = field(default_factory=dict)
    output_contract_report: dict = field(default_factory=dict)
    correction_retry: Optional[dict] = None
    selective_rerun: dict = field(default_factory=dict)
    # RM-147: requested vs. effective device/engine/backend and throughput.
    execution_provenance: dict = field(default_factory=dict)


# -- Helpers ----------------------------------------------------------------


def status_ui(status: ProcessingStatus) -> dict:
    keys = _STATUS_THEME_KEYS.get(status)
    if keys is None:
        return {
            "label": tr(status.value.title()),
            "color": getattr(Theme, "TEXT_MUTED"),
            "bg": getattr(Theme, "BG_TERTIARY"),
        }
    color_key, bg_key = keys
    return {
        "label": tr(_STATUS_LABELS.get(status, status.value.title())),
        "color": getattr(Theme, color_key),
        "bg": getattr(Theme, bg_key),
    }


# -- Settings I/O -----------------------------------------------------------


def _read_json_object(path: Path, label: str) -> Optional[dict]:
    try:
        size = path.stat().st_size
        if size > MAX_JSON_OBJECT_BYTES:
            logger.warning(
                f"Ignoring {label} at {path}: file is too large "
                f"({size} bytes > {MAX_JSON_OBJECT_BYTES} bytes)"
            )
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Could not read {label} from {path}: {exc}")
        return None
    if not isinstance(payload, dict):
        logger.warning(
            f"Ignoring {label} at {path}: expected a JSON object")
        return None
    return payload


def _write_json_atomic(path: Path, payload: dict):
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
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


_settings_read_only_version: Optional[int] = None


def settings_read_only_version() -> Optional[int]:
    """Schema version that put settings into read-only compatibility mode."""
    return _settings_read_only_version


def allow_settings_overwrite() -> None:
    """Deliberately leave read-only mode (the user chose to overwrite)."""
    global _settings_read_only_version
    _settings_read_only_version = None


def _migrate_settings(data: dict) -> dict:
    global _settings_read_only_version
    migrated = migrate_gui_settings(data)
    version = migrated.get("vsr_settings_format")
    if isinstance(data, dict) and isinstance(version, int) and version > VSR_SETTINGS_FORMAT:
        # RM-144: this build cannot represent the newer schema's fields, so
        # writing it back would silently erase them. Open read-only instead.
        _settings_read_only_version = version
        logger.info(
            f"settings.json reports vsr_settings_format={version} "
            f"(this build understands up to {VSR_SETTINGS_FORMAT}); "
            f"opening read-only so newer keys are not erased."
        )
        _set_settings_load_notice(
            f"settings.json was written by a newer version (format {version}; "
            f"this build supports {VSR_SETTINGS_FORMAT}). It is open read-only "
            "and will not be overwritten. Use Export settings copy to save a "
            "file this version can write."
        )
    return migrated


_DEFAULT_SETTINGS_FILE = SETTINGS_FILE


def _settings_path() -> Path:
    """Resolve the settings file at call time.

    The monolith-era contract lets callers (tests, user scripts) rebind
    ``VideoSubtitleRemover.SETTINGS_FILE`` to redirect settings I/O.
    After the RM-114 extraction that name is a separate binding from
    this module's global, so honour an override on either module:
    a patched ``gui.config.SETTINGS_FILE`` wins, then a rebound
    entry-point attribute, then the default.
    """
    if SETTINGS_FILE != _DEFAULT_SETTINGS_FILE:
        return Path(SETTINGS_FILE)
    mod = sys.modules.get("VideoSubtitleRemover")
    override = getattr(mod, "SETTINGS_FILE", None) if mod is not None else None
    if override is not None:
        return Path(override)
    return Path(SETTINGS_FILE)


def _corrupt_settings_notice(settings_file: Path) -> str:
    # RM-144: only claim a backup exists once the copy actually succeeded.
    if _backup_corrupt_settings(settings_file):
        return (
            "Settings were corrupted and reset to defaults."
            " A backup was saved as settings.json.bak."
        )
    return (
        "Settings were corrupted and reset to defaults. The backup copy could"
        " not be written, so the original file was left in place --"
        f" copy {settings_file} aside before changing settings if you need it."
    )


# RM-341: a reset has to restore processing defaults without throwing away
# the things a user set up separately. Presets are their own library, the
# output location is a place on disk they chose, the queue is work in
# progress, and the interface preferences are not part of "the cleanup
# settings went wrong".
RESET_PRESERVED_FIELDS = (
    "onboarding_seen",
    "high_contrast",
    "text_scale_percent",
    "ui_locale",
    "rtl_layout",
    "update_check_enabled",
    "work_directory",
    "subtitle_area",
    "subtitle_areas",
    "subtitle_region_spans",
    "subtitle_region_keyframes",
)


def processing_defaults(current: ProcessingConfig) -> ProcessingConfig:
    """Return `current` with every processing field back at its default.

    The preserved fields above keep their current value, so a reset fixes a
    broken cleanup configuration without undoing the user's interface
    choices, their saved region, or where their output goes.
    """
    fresh = ProcessingConfig()
    for name in RESET_PRESERVED_FIELDS:
        if hasattr(current, name) and hasattr(fresh, name):
            setattr(fresh, name, getattr(current, name))
    return fresh.normalized() if hasattr(fresh, "normalized") else fresh


def reset_summary(current: ProcessingConfig) -> list:
    """Name every field a reset would change, for the confirmation."""
    fresh = processing_defaults(current)
    changed = []
    for name in sorted(vars(fresh)):
        if name.startswith("_") or name in RESET_PRESERVED_FIELDS:
            continue
        before = getattr(current, name, None)
        after = getattr(fresh, name, None)
        if before != after:
            changed.append(name)
    return changed


def load_settings() -> ProcessingConfig:
    global _settings_read_only_version
    _settings_read_only_version = None
    settings_file = _settings_path()
    try:
        if settings_file.exists():
            data = _read_json_object(settings_file, "settings")
            if data is None:
                _set_settings_load_notice(
                    _corrupt_settings_notice(settings_file))
                return ProcessingConfig()
            data = _migrate_settings(data)
            if "mode" in data and _notice_for_inpaint_mode(data.get("mode")):
                # Quarantine the invalid value so it cannot be silently
                # reinterpreted as STTN.
                data = {k: v for k, v in data.items() if k != "mode"}
            logger.info(f"Settings loaded from {settings_file}")
            return ProcessingConfig.from_dict(data)
    except Exception as e:
        logger.warning(f"Could not load settings: {e}")
        _set_settings_load_notice(_corrupt_settings_notice(settings_file))
    return ProcessingConfig()


def _backup_corrupt_settings(settings_file: Path) -> bool:
    """Copy an unreadable settings file aside. Returns True only on success."""
    try:
        if not settings_file.exists():
            return False
        bak = settings_file.with_suffix(".json.bak")
        import shutil
        shutil.copy2(str(settings_file), str(bak))
        logger.info(f"Corrupt settings backed up to {bak}")
        return bak.exists()
    except Exception as exc:
        logger.warning(f"Could not back up corrupt settings: {exc}")
        return False


def save_settings(config: ProcessingConfig) -> PersistenceResult:
    settings_file = _settings_path()
    if _settings_read_only_version is not None:
        return _report_persistence(PersistenceResult(
            ok=False,
            kind=PERSIST_SETTINGS,
            path=str(settings_file),
            error=(
                f"file uses settings format {_settings_read_only_version}, "
                f"newer than {VSR_SETTINGS_FORMAT}"
            ),
            read_only=True,
        ))
    try:
        with shared_state_lock():
            _write_json_atomic(settings_file, config.normalized().to_dict())
        logger.info(f"Settings saved to {settings_file}")
    except Exception as e:
        logger.warning(f"Could not save settings: {e}")
        return _report_persistence(PersistenceResult(
            ok=False,
            kind=PERSIST_SETTINGS,
            path=str(settings_file),
            error=str(e),
        ))
    return PersistenceResult(
        ok=True, kind=PERSIST_SETTINGS, path=str(settings_file))


def export_settings_copy(
    config: ProcessingConfig,
    path: str | Path,
) -> PersistenceResult:
    """Write a deliberate current-format copy, even in read-only mode."""
    target = Path(path)
    try:
        _write_json_atomic(target, config.normalized().to_dict())
    except Exception as exc:
        return _report_persistence(PersistenceResult(
            ok=False,
            kind=PERSIST_SETTINGS,
            path=str(target),
            error=str(exc),
        ))
    return PersistenceResult(
        ok=True, kind=PERSIST_SETTINGS, path=str(target))


# -- Queue state persistence ------------------------------------------------


def save_queue_state(queue_items):
    """Persist every incomplete queue item in display order atomically.

    In-flight states are serialized as resumable states: a job with a pause
    checkpoint becomes paused, otherwise it becomes idle.  This prevents a
    process crash or normal close from restoring an item into a state the
    scheduler will skip forever.
    """
    try:
        with _queue_state_io_lock, shared_state_lock():
            records = []
            for item in list(queue_items):
                if item.status == ProcessingStatus.COMPLETE:
                    continue
                status = item.status
                message = item.message
                if status in (
                    ProcessingStatus.LOADING,
                    ProcessingStatus.DETECTING,
                    ProcessingStatus.PROCESSING,
                    ProcessingStatus.MERGING,
                ):
                    if getattr(item, "pause_checkpoint_path", ""):
                        status = ProcessingStatus.PAUSED
                        message = "Recovered from an interrupted session"
                    else:
                        status = ProcessingStatus.IDLE
                        message = "Ready to resume after an interrupted session"
                records.append({
                    "id": str(item.id),
                    "file_path": item.file_path,
                    "output_path": item.output_path,
                    "output_path_locked": bool(item.output_path_locked),
                    "config": item.config.to_dict() if item.config else {},
                    "status": status.value,
                    "progress": item.progress,
                    "message": message,
                    "error": (
                        str(item.error) if item.error is not None else None),
                    "failure_reason": normalize_failure_reason(
                        getattr(item, "failure_reason", "")),
                    "stage_timings": dict(
                        getattr(item, "stage_timings", {}) or {}),
                    "detection_stats": dict(
                        getattr(item, "detection_stats", {}) or {}),
                    "pause_checkpoint_path": getattr(
                        item, "pause_checkpoint_path", ""),
                    "soft_subtitle_streams": list(
                        getattr(item, "soft_subtitle_streams", []) or []),
                    "soft_subtitle_probe_done": bool(
                        getattr(item, "soft_subtitle_probe_done", False)),
                    "soft_subtitle_action": str(
                        getattr(item, "soft_subtitle_action", "burned_in")),
                    "retry_config": (
                        item.retry_config
                        if isinstance(
                            getattr(item, "retry_config", None), dict)
                        else None
                    ),
                    "retry_attempts": int(
                        getattr(item, "retry_attempts", 0) or 0),
                    "retry_errors": list(
                        getattr(item, "retry_errors", []) or []),
                    "mask_export": dict(
                        getattr(item, "mask_export", {}) or {}),
                    "mask_import": dict(
                        getattr(item, "mask_import", {}) or {}),
                    "timing_report": dict(
                        getattr(item, "timing_report", {}) or {}),
                    "output_contract_report": dict(
                        getattr(item, "output_contract_report", {}) or {}),
                    "correction_retry": (
                        dict(item.correction_retry)
                        if isinstance(
                            getattr(item, "correction_retry", None), dict)
                        else None
                    ),
                    "selective_rerun": dict(
                        getattr(item, "selective_rerun", {}) or {}),
                    "execution_provenance": dict(
                        getattr(item, "execution_provenance", {}) or {}),
                })
            if not records:
                if QUEUE_STATE_FILE.exists():
                    QUEUE_STATE_FILE.unlink()
                return PersistenceResult(
                    ok=True, kind=PERSIST_QUEUE, path=str(QUEUE_STATE_FILE))
            _write_json_atomic(QUEUE_STATE_FILE, {
                "schema": QUEUE_STATE_SCHEMA,
                "items": records,
            })
    except Exception as exc:
        logger.warning(f"Queue state save failed: {exc}", exc_info=True)
        return _report_persistence(PersistenceResult(
            ok=False,
            kind=PERSIST_QUEUE,
            path=str(QUEUE_STATE_FILE),
            error=str(exc),
        ))
    return PersistenceResult(
        ok=True, kind=PERSIST_QUEUE, path=str(QUEUE_STATE_FILE))


def _quarantine_queue_state(reason: str) -> Optional[Path]:
    """Move unreadable queue state aside so startup cannot loop on it."""
    try:
        if not QUEUE_STATE_FILE.exists():
            return None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        quarantine = QUEUE_STATE_FILE.with_name(
            f"{QUEUE_STATE_FILE.stem}.corrupt-{stamp}-{uuid.uuid4().hex[:8]}"
            f"{QUEUE_STATE_FILE.suffix}"
        )
        os.replace(QUEUE_STATE_FILE, quarantine)
        logger.warning(
            "Quarantined invalid queue state at %s: %s", quarantine, reason)
        return quarantine
    except OSError as exc:
        logger.warning("Could not quarantine invalid queue state: %s", exc)
        return None


def load_queue_state():
    """Load saved queue state. Returns a list of dicts or None."""
    with _queue_state_io_lock, shared_state_lock():
        try:
            if not QUEUE_STATE_FILE.exists():
                return None
            data = _read_json_object(QUEUE_STATE_FILE, "queue_state")
            if data is None:
                _quarantine_queue_state("unreadable JSON object")
                return None
            schema = data.get("schema")
            if schema not in (1, 2, 3, 4, QUEUE_STATE_SCHEMA):
                _quarantine_queue_state(f"unsupported schema {schema!r}")
                return None
            items = data.get("items")
            if not isinstance(items, list):
                _quarantine_queue_state("items is not a list")
                return None
            if len(items) > 500:
                _quarantine_queue_state("item count exceeds 500")
                return None
            for record in items:
                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("file_path"), str)
                    or not isinstance(record.get("output_path"), str)
                    or not isinstance(record.get("config", {}), dict)
                ):
                    _quarantine_queue_state("item record is malformed")
                    return None
                if (
                    not isinstance(record.get("soft_subtitle_streams", []), list)
                    or not isinstance(record.get("retry_errors", []), list)
                    or not isinstance(record.get("stage_timings", {}), dict)
                    or not isinstance(record.get("mask_export", {}), dict)
                    or not isinstance(record.get("mask_import", {}), dict)
                    or not isinstance(record.get("timing_report", {}), dict)
                    or not isinstance(
                        record.get("output_contract_report", {}), dict)
                    or not isinstance(record.get("selective_rerun", {}), dict)
                    or not isinstance(
                        record.get("execution_provenance", {}), dict)
                    or (
                        record.get("correction_retry") is not None
                        and not isinstance(record.get("correction_retry"), dict)
                    )
                ):
                    _quarantine_queue_state("item evidence fields are malformed")
                    return None
                try:
                    float(record.get("progress") or 0.0)
                    int(record.get("retry_attempts") or 0)
                except (TypeError, ValueError):
                    _quarantine_queue_state("item numeric fields are malformed")
                    return None
            if not items:
                return None
            if schema == 1:
                # Schema 1 persisted an exact output path but not whether it
                # was user-locked. Lock it during migration so later settings
                # refreshes cannot silently rewrite a restored destination.
                items = [dict(record, output_path_locked=True) for record in items]
            return items
        except Exception as exc:
            logger.debug(f"Queue state load failed: {exc}")
            _quarantine_queue_state(str(exc))
            return None


def clear_queue_state():
    """Remove the saved queue state file."""
    try:
        with _queue_state_io_lock, shared_state_lock():
            if QUEUE_STATE_FILE.exists():
                QUEUE_STATE_FILE.unlink()
    except Exception:
        pass


# -- Preset library ---------------------------------------------------------

PRESETS_FILE = LOG_DIR / "presets.json"

from backend.presets import BUILTIN_PRESETS  # noqa: E402

SAFE_PRESET_FIELDS = frozenset({
    "mode",
    "detection_threshold",
    "detection_vertical",
    "detection_frame_skip",
    "rapidocr_variant",
    "paddleocr_variant",
    "mask_dilate_px",
    "auto_dilate_enable",
    "mask_feather_px",
    "confidence_weighted_dilation",
    "confidence_dilation_scale",
    "lama_tile_size",
    "lama_tile_overlap",
    "temporal_smooth_radius",
    "tbe_enable",
    "tbe_min_coverage",
    "tbe_use_median",
    "tbe_flow_warp",
    "tbe_flow_estimator",
    "tbe_global_motion_align",
    "poisson_seam_enable",
    "translucency_enable",
    "tbe_scene_cut_split",
    "tbe_scene_cut_threshold",
    "tbe_scene_cut_use_pyscenedetect",
    "tbe_scene_cut_use_transnetv2",
    "detection_denoise",
    "sam2_refine",
    "matanyone_refine",
    "cotracker_propagate",
    "rife_fast_stride",
    "edge_ring_px",
    "auto_band",
    "adaptive_batch",
    "temporal_mask_union",
    "temporal_mask_window",
    "mask_fade_in_frames",
    "mask_fade_out_frames",
    "batch_max_retries",
    "batch_retry_backoff_seconds",
    "auto_exposure_threshold",
    "deinterlace",
    "deinterlace_auto",
    "keyframe_detection",
    "kalman_tracking",
    "kalman_iou_threshold",
    "kalman_max_age",
    "phash_skip_enable",
    "phash_skip_distance",
    "colour_tune_enable",
    "colour_tune_tolerance",
    "subtitle_region_spans",
    "subtitle_region_keyframes",
    "manual_mask_corrections",
    "remove_subtitles",
    "remove_chyrons",
    "chyron_min_hits",
    "karaoke_grouping",
    "karaoke_x_gap_px",
    "karaoke_y_overlap",
})

# Widget variable <-> config field pairs that are a plain, uncoerced
# assignment in both directions. ONE table drives both `_sync_config_from_ui`
# (var -> config) and `_on_preset_applied` (config -> var); keeping two
# hand-maintained lists is what let a preset write a field that the next
# sync silently overwrote from a stale widget -- "Logo / Watermark removal"
# set remove_subtitles=False and starting the batch flipped it back to True.
# Fields needing coercion (text scale, locale tag, loudnorm, GPU choice)
# stay bespoke in their respective methods and are deliberately absent here.
SETTINGS_VAR_FIELDS = (
    ("auto_band_var", "auto_band"),
    ("rapidocr_variant_var", "rapidocr_variant"),
    ("flow_warp_var", "tbe_flow_warp"),
    ("global_motion_var", "tbe_global_motion_align"),
    ("scene_split_var", "tbe_scene_cut_split"),
    ("adaptive_batch_var", "adaptive_batch"),
    ("temporal_mask_union_var", "temporal_mask_union"),
    ("export_srt_var", "export_srt"),
    ("export_mask_var", "export_mask_video"),
    ("mask_export_format_var", "mask_export_format"),
    ("mask_import_mode_var", "mask_import_mode"),
    ("language_filter_var", "language_mask_filter"),
    ("kalman_var", "kalman_tracking"),
    ("phash_var", "phash_skip_enable"),
    ("colour_tune_var", "colour_tune_enable"),
    ("deinterlace_var", "deinterlace_auto"),
    ("keyframe_var", "keyframe_detection"),
    ("quality_report_var", "quality_report"),
    ("quality_sheet_var", "quality_report_sheet"),
    ("multi_audio_var", "multi_audio_passthrough"),
    ("decode_accel_var", "decode_hw_accel"),
    ("prefetch_var", "prefetch_decode"),
    ("remove_subs_var", "remove_subtitles"),
    ("remove_chyrons_var", "remove_chyrons"),
    ("karaoke_grouping_var", "karaoke_grouping"),
    ("output_codec_var", "output_codec"),
    ("vertical_text_var", "detection_vertical"),
    ("high_contrast_var", "high_contrast"),
    ("rtl_layout_var", "rtl_layout"),
    ("job_isolation_var", "job_isolation"),
    ("update_check_var", "update_check"),
    ("json_log_var", "json_log_enabled"),
    ("conf_dilate_var", "confidence_weighted_dilation"),
    ("auto_dilate_var", "auto_dilate_enable"),
    ("d3d12_accel_var", "d3d12_accel"),
)

DEFAULT_PRESET_FIELDS = [
    "mode", "detection_threshold", "mask_dilate_px", "auto_dilate_enable",
    "mask_feather_px", "edge_ring_px", "rapidocr_variant",
    "paddleocr_variant",
    "tbe_flow_warp",
    "tbe_flow_estimator",
    "tbe_global_motion_align",
    "poisson_seam_enable",
    "tbe_scene_cut_split", "colour_tune_enable",
    "colour_tune_tolerance", "kalman_tracking",
    "phash_skip_enable", "phash_skip_distance", "auto_band",
]


def _load_user_presets() -> dict:
    if PRESETS_FILE.exists():
        payload = _read_json_object(PRESETS_FILE, "user presets")
        if payload is not None:
            return payload
    return {}


def _save_user_presets(presets: dict) -> PersistenceResult:
    try:
        with shared_state_lock():
            _write_json_atomic(PRESETS_FILE, presets)
    except Exception as exc:
        logger.warning(f"Could not save user presets: {exc}")
        return _report_persistence(PersistenceResult(
            ok=False,
            kind=PERSIST_PRESETS,
            path=str(PRESETS_FILE),
            error=str(exc),
        ))
    return PersistenceResult(
        ok=True, kind=PERSIST_PRESETS, path=str(PRESETS_FILE))


def _format_rejected_preset_fields(fields: List[str]) -> str:
    if not fields:
        return ""
    preview = fields[:6]
    suffix = "" if len(fields) <= 6 else f" and {len(fields) - 6} more"
    return ", ".join(preview) + suffix


def _filter_preset_fields(fields: dict, source: str) -> Tuple[dict, List[str]]:
    accepted = {}
    rejected = []
    for raw_key, value in fields.items():
        if not isinstance(raw_key, str):
            rejected.append(_coerce_text(str(raw_key), "unknown", 40))
            continue
        key = raw_key.strip()
        if key in SAFE_PRESET_FIELDS:
            accepted[key] = value
        else:
            rejected.append(key or "empty")
    rejected = sorted(set(rejected))
    if rejected:
        logger.warning(
            "Ignored unsupported preset fields in %s: %s",
            source,
            ", ".join(rejected),
        )
    return accepted, rejected


def list_presets() -> List[Tuple[str, str]]:
    items = [
        (n, p.get("description", ""))
        for n, p in BUILTIN_PRESETS.items()
    ]
    for name, payload in _load_user_presets().items():
        if isinstance(payload, dict):
            items.append((
                name,
                _coerce_text(
                    payload.get("description", "User preset"),
                    "User preset", 120),
            ))
    return items


def apply_preset(config: ProcessingConfig, name: str) -> bool:
    preset = BUILTIN_PRESETS.get(name)
    if preset is None:
        preset = _load_user_presets().get(name)
    if not isinstance(preset, dict):
        return False
    fields = preset.get("fields", {})
    if not isinstance(fields, dict):
        return False
    fields, _rejected = _filter_preset_fields(fields, name)
    # RM-143: validate before mutating so a bad mode cannot leave the config
    # half-applied with a silently downgraded algorithm.
    if "mode" in fields and classify_inpaint_mode(
            fields["mode"]) == MODE_KIND_UNKNOWN:
        _set_preset_import_notice(_unknown_mode_message(
            fields["mode"], kept=f"the current mode ({config.mode.value})"))
        logger.warning(
            "Preset %r names an unknown inpaint mode %r; not applied",
            name, fields["mode"])
        return False
    for k, v in fields.items():
        if k == "mode":
            config.mode = _coerce_gui_mode(v, config.mode)
            continue
        if hasattr(config, k):
            setattr(config, k, v)
    config.normalized()
    return True


def save_user_preset(name: str, description: str,
                     config: ProcessingConfig,
                     fields: Optional[List[str]] = None) -> bool:
    name = _coerce_text(name, "", 80)
    description = (
        _coerce_text(description, "User preset", 160) or "User preset"
    )
    if not name:
        return False
    if name in BUILTIN_PRESETS:
        return False
    fields = fields or DEFAULT_PRESET_FIELDS
    config = config.normalized()
    snap = {}
    for k in fields:
        if k not in SAFE_PRESET_FIELDS:
            logger.warning(
                "Ignoring unsupported field '%s' while saving preset '%s'",
                k,
                name,
            )
            continue
        v = getattr(config, k, None)
        if k == "mode" and hasattr(v, "value"):
            v = v.value
        if v is not None:
            snap[k] = v
    # RM-314: read and write inside one cross-process lock. Holding it only
    # for the write keeps the file valid but still drops a peer's preset that
    # landed between this process's read and its write.
    with shared_state_lock():
        user = _load_user_presets()
        user[name] = {"description": description, "fields": snap}
        # RM-144: a preset that never reached disk is not a saved preset.
        return bool(_save_user_presets(user))


def delete_user_preset(name: str) -> bool:
    if name in BUILTIN_PRESETS:
        return False
    with shared_state_lock():
        user = _load_user_presets()
        if name not in user:
            return False
        del user[name]
        return bool(_save_user_presets(user))


def export_preset(name: str, path: str) -> bool:
    preset = BUILTIN_PRESETS.get(name) or _load_user_presets().get(name)
    if not preset:
        return False
    fields = preset.get("fields", {})
    if not isinstance(fields, dict):
        return False
    fields, _rejected = _filter_preset_fields(fields, name)
    payload = {
        "name": name,
        "description": preset.get("description", ""),
        "fields": fields,
        "vsr_preset_format": 1,
    }
    try:
        _write_json_atomic(Path(path), payload)
        return True
    except Exception as exc:
        logger.warning(
            f"Could not export preset '{name}' to {path}: {exc}")
        return False


def import_preset(path: str) -> Optional[str]:
    _set_preset_import_notice(None)
    payload = _read_json_object(Path(path), "preset import")
    if payload is None:
        return None
    if payload.get("vsr_preset_format") != 1:
        logger.warning(f"Not a v1 VSR preset: {path}")
        return None
    name = _coerce_text(payload.get("name", ""), "", 80)
    fields = payload.get("fields", {})
    description = _coerce_text(
        payload.get("description", "Imported preset"),
        "Imported preset", 160,
    )
    if not name or not isinstance(fields, dict):
        return None
    fields, rejected = _filter_preset_fields(fields, str(path))
    # RM-143: an unknown mode fails the whole import instead of being stored
    # and later reinterpreted as STTN.
    if "mode" in fields and classify_inpaint_mode(
            fields["mode"]) == MODE_KIND_UNKNOWN:
        _set_preset_import_notice(_unknown_mode_message(
            fields["mode"], kept="nothing"))
        logger.warning(
            "Rejected preset import with unknown inpaint mode %r: %s",
            fields["mode"], path)
        return None
    if not fields:
        logger.warning("Preset import contained no supported fields: %s", path)
        return None
    if rejected:
        _set_preset_import_notice(
            "Skipped unsupported preset fields: "
            + _format_rejected_preset_fields(rejected)
        )
    if name in BUILTIN_PRESETS:
        name = f"{name} (imported)"
    with shared_state_lock():
        user = _load_user_presets()
        user[name] = {"description": description, "fields": fields}
        saved = _save_user_presets(user)
    if not saved:
        _set_preset_import_notice(saved.message())
        return None
    return name
