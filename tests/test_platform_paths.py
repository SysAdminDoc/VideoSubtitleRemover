"""macOS and Linux get one per-user folder, a working opener and right-click.

Before this, the GUI kept its settings and log in ``~/VideoSubtitleRemoverPro``
off Windows while the support bundle, model caches and presets used
``~/.config/VideoSubtitleRemoverPro``, so a support bundle on a Mac never
contained the log. ``os.startfile`` raised AttributeError on every "open"
button, and a Button-3 binding never fires on Aqua Tk 8.6, where the
secondary button is Button-2.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend import platform_paths
from gui import utils as gui_utils

ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, sys
import gui.config as config
from backend.support_bundle import default_appdata_root
from backend.i18n import _candidate_locale_dirs
from backend.model_hashes import candidate_weight_dirs
print(json.dumps({
    "log_dir": str(config.LOG_DIR),
    "settings_file": str(config.SETTINGS_FILE),
    "bundle_root": str(default_appdata_root()),
    "locale_dirs": [str(p) for p in _candidate_locale_dirs()],
    "weight_dirs": [str(p) for p in candidate_weight_dirs()],
}))
"""


def _run_without_appdata(home: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k.upper() != "APPDATA"}
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr[-2000:])
    return json.loads(result.stdout.strip().splitlines()[-1])


class NoAppdataProfileTests(unittest.TestCase):
    """What a Mac or Linux user gets: no APPDATA in the environment."""

    def test_gui_settings_live_where_the_support_bundle_looks(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            expected = home / ".config" / "VideoSubtitleRemoverPro"
            (expected / "locale").mkdir(parents=True)
            (expected / "models").mkdir()
            facts = _run_without_appdata(home)
            self.assertEqual(Path(facts["log_dir"]), expected)
            self.assertEqual(Path(facts["bundle_root"]), expected)
            self.assertEqual(
                Path(facts["settings_file"]), expected / "settings.json")
            self.assertIn(str(expected / "locale"), facts["locale_dirs"])
            self.assertIn(str(expected / "models"), facts["weight_dirs"])
            self.assertFalse((home / "VideoSubtitleRemoverPro").exists())

    def test_settings_from_the_old_home_folder_move_over(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            legacy = home / "VideoSubtitleRemoverPro"
            legacy.mkdir()
            (legacy / "settings.json").write_text(
                json.dumps({"crf": 17}), encoding="utf-8")
            facts = _run_without_appdata(home)
            moved = Path(facts["settings_file"])
            self.assertEqual(
                moved, home / ".config" / "VideoSubtitleRemoverPro"
                / "settings.json")
            self.assertEqual(
                json.loads(moved.read_text(encoding="utf-8")), {"crf": 17})
            self.assertFalse(legacy.exists())


class MigrationGuardTests(unittest.TestCase):
    def test_never_merges_into_an_existing_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            legacy = home / "VideoSubtitleRemoverPro"
            current = home / ".config" / "VideoSubtitleRemoverPro"
            legacy.mkdir()
            current.mkdir(parents=True)
            (legacy / "settings.json").write_text("{}", encoding="utf-8")
            moved = platform_paths.migrate_legacy_home_data_dir(
                {"HOME": str(home)})
            self.assertIsNone(moved)
            self.assertTrue((legacy / "settings.json").exists())
            self.assertFalse((current / "settings.json").exists())

    def test_windows_profile_is_left_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "VideoSubtitleRemoverPro").mkdir()
            env = {"HOME": str(home), "APPDATA": str(home / "Roaming")}
            self.assertIsNone(platform_paths.migrate_legacy_home_data_dir(env))
            self.assertTrue((home / "VideoSubtitleRemoverPro").exists())
            self.assertEqual(
                platform_paths.app_data_dir(env),
                home / "Roaming" / "VideoSubtitleRemoverPro")


class OpenPathTests(unittest.TestCase):
    def test_macos_uses_open_and_linux_xdg_open(self):
        target = Path("/tmp/out folder")
        for platform, opener in (("darwin", "open"), ("linux", "xdg-open")):
            with self.subTest(platform=platform), \
                    mock.patch.object(sys, "platform", platform), \
                    mock.patch(
                        "backend.subprocess_policy.popen_process") as popen:
                popen.return_value.wait.return_value = 0
                platform_paths.open_path(target)
            command = popen.call_args.args[0]
            self.assertEqual(command, [opener, os.fspath(target)])

    def test_windows_hands_the_path_to_startfile(self):
        with mock.patch.object(sys, "platform", "win32"), \
                mock.patch.object(os, "startfile", create=True) as startfile, \
                mock.patch("backend.subprocess_policy.popen_process") as popen:
            platform_paths.open_path(Path("C:/out"))
        startfile.assert_called_once_with(os.fspath(Path("C:/out")))
        popen.assert_not_called()


class ContextMenuBindingTests(unittest.TestCase):
    class _Recorder:
        def __init__(self):
            self.calls = []

        def bind(self, sequence, callback, add=None):
            self.calls.append((sequence, callback, add))

    def _bound(self, platform, tk_version):
        widget = self._Recorder()
        callback = object()
        with mock.patch.object(sys, "platform", platform), \
                mock.patch.object(gui_utils.tk, "TkVersion", tk_version):
            gui_utils.bind_context_menu(widget, callback, add="+")
        self.assertTrue(all(c[1] is callback and c[2] == "+"
                            for c in widget.calls))
        return [c[0] for c in widget.calls]

    def test_aqua_tk_86_right_click_is_button_2(self):
        self.assertEqual(self._bound("darwin", 8.6),
                         ["<Button-2>", "<Control-Button-1>"])

    def test_aqua_tk_9_right_click_is_button_3(self):
        self.assertEqual(self._bound("darwin", 9.0),
                         ["<Button-3>", "<Control-Button-1>"])

    def test_windows_and_linux_keep_button_3(self):
        self.assertEqual(self._bound("win32", 8.6), ["<Button-3>"])
        self.assertEqual(self._bound("linux", 8.6), ["<Button-3>"])


if __name__ == "__main__":
    unittest.main()
