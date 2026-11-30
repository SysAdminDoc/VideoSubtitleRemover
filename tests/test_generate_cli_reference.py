"""The README reference generator keeps the README's own line endings."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_cli_reference", ROOT / "scripts" / "generate_cli_reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load_generator()

PAYLOAD = {
    "schema": "vsr.cli_reference.v1",
    "categories": ["General"],
    "options": [
        {
            "flags": ["-h", "--help"],
            "description": "show this help message and exit",
            "default": None,
            "range": "",
            "deprecated": False,
            "internal": False,
            "category": "General",
        }
    ],
}


def _readme(newline: str) -> str:
    lines = [
        "# Title",
        "",
        GEN.CLI_BEGIN,
        "stale",
        GEN.CLI_END,
        "",
        GEN.CONFIG_BEGIN,
        "stale",
        GEN.CONFIG_END,
        "",
    ]
    return newline.join(lines)


class GenerateCliReferenceTests(unittest.TestCase):
    def setUp(self):
        original = GEN._cli_payload
        GEN._cli_payload = lambda: PAYLOAD
        self.addCleanup(setattr, GEN, "_cli_payload", original)

    def test_crlf_readme_stays_crlf_and_settles(self):
        rendered = GEN.render_readme(_readme("\r\n"))
        self.assertEqual(rendered.count("\n"), rendered.count("\r\n"))
        self.assertIn("| `-h`, `--help` |", rendered)
        self.assertEqual(GEN.render_readme(rendered), rendered)

    def test_lf_readme_stays_lf(self):
        rendered = GEN.render_readme(_readme("\n"))
        self.assertNotIn("\r", rendered)
        self.assertEqual(GEN.render_readme(rendered), rendered)


if __name__ == "__main__":
    unittest.main()
