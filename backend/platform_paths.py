"""Per-user data location and desktop hand-offs that differ by platform.

Windows keeps everything under ``%APPDATA%\\VideoSubtitleRemoverPro``. Every
other platform uses ``~/.config/VideoSubtitleRemoverPro``, which is where the
backend's model caches, presets, checkpoints and support bundle already
looked. The GUI used to write its settings and log to
``~/VideoSubtitleRemoverPro`` instead, so on macOS and Linux the support
bundle never found the log and the per-user locale and model folders were
skipped. Everything that needs the folder asks this module.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Mapping, Optional, Union

APP_DIR_NAME = "VideoSubtitleRemoverPro"

PathLike = Union[str, "os.PathLike[str]"]


def _home(source: Mapping[str, str]) -> Path:
    value = str(source.get("USERPROFILE") or source.get("HOME") or "").strip()
    return Path(value) if value else Path.home()


def app_data_dir(env: Optional[Mapping[str, str]] = None) -> Path:
    """Return the per-user application folder (not created)."""
    source = os.environ if env is None else env
    appdata = str(source.get("APPDATA") or "").strip()
    if appdata:
        return Path(appdata) / APP_DIR_NAME
    return _home(source) / ".config" / APP_DIR_NAME


def legacy_home_data_dir(env: Optional[Mapping[str, str]] = None) -> Path:
    """Where the GUI kept settings off Windows in 3.42 and earlier."""
    source = os.environ if env is None else env
    return _home(source) / APP_DIR_NAME


def migrate_legacy_home_data_dir(
    env: Optional[Mapping[str, str]] = None,
) -> Optional[Path]:
    """Move a 3.42-era ``~/VideoSubtitleRemoverPro`` folder into place.

    Runs only when APPDATA is unset (so never on a normal Windows profile),
    the old folder exists, and the new one does not, so it can never merge
    two histories. Returns the new folder when it moved something.
    """
    source = os.environ if env is None else env
    if str(source.get("APPDATA") or "").strip():
        return None
    legacy = legacy_home_data_dir(source)
    target = app_data_dir(source)
    try:
        if not legacy.is_dir() or target.exists():
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(legacy), str(target))
    except OSError:
        return None
    return target


def opener_command(path: PathLike, platform: Optional[str] = None) -> list:
    """Return the command that opens ``path`` in the desktop's default app.

    Empty on Windows, where ``os.startfile`` does the job without a child
    process.
    """
    platform = platform or sys.platform
    target = os.fspath(path)
    if platform == "win32":
        return []
    if platform == "darwin":
        return ["open", target]
    return ["xdg-open", target]


def open_path(path: PathLike) -> None:
    """Open a file or folder the way a double-click in the file manager would.

    ``os.startfile`` exists only on Windows; macOS uses ``open`` and other
    platforms ``xdg-open``. Raises ``OSError`` when nothing can open it, so
    callers keep their own status message.
    """
    command = opener_command(path)
    if not command:
        os.startfile(os.fspath(path))  # type: ignore[attr-defined]
        return
    from backend.subprocess_policy import popen_process

    process = popen_process(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Reap the short-lived opener so it does not linger as a zombie.
    threading.Thread(target=process.wait, daemon=True).start()
