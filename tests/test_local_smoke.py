import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend import dependency_caps


ROOT = Path(__file__).resolve().parents[1]


def _load_local_smoke_module():
    spec = importlib.util.spec_from_file_location(
        "vsr_local_smoke_for_tests", ROOT / "tools" / "local_smoke.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


local_smoke = _load_local_smoke_module()


class LocalSmokeTests(unittest.TestCase):
    def test_local_smoke_runs_generated_image_cli_path(self):
        result = subprocess.run(
            [sys.executable, "tools/local_smoke.py", "--skip-self-test"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('[runtime] {"available":', result.stdout)
        self.assertIn('"providers":', result.stdout)
        self.assertIn('"version":', result.stdout)
        self.assertIn("[ok] local CPU smoke output:", result.stdout)

    def test_dockerfile_is_a_cpu_cli_runtime_with_build_smoke(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("-r requirements.txt", dockerfile)
        self.assertIn("rapidocr", (ROOT / "requirements.txt").read_text(encoding="utf-8"))
        self.assertIn(
            f'"onnxruntime>={dependency_caps.ONNXRUNTIME_SECURITY_MIN}"',
            dockerfile,
        )
        self.assertNotIn('"onnxruntime>=1.21.0"', dockerfile)
        self.assertIn("tools/local_smoke.py --skip-self-test", dockerfile)
        self.assertIn('ENTRYPOINT ["python", "-m", "backend.cli"]', dockerfile)
        self.assertIn('CMD ["--help"]', dockerfile)
        self.assertIn(
            "FROM python:3.12-slim@sha256:2c941e860699f878900b0edc2403613c234d4b32eda3cc9fa7036991a2a63c4a",
            dockerfile,
        )
        self.assertIn("ARG FFMPEG_VERSION=9.0.1", dockerfile)
        self.assertIn(
            "ARG FFMPEG_SHA256=cf38e0e28c7e5605942c4a77755349b0145804a397af37eb1fb4c77cb237f635",
            dockerfile,
        )
        self.assertIn("ffmpeg -version | grep -q", dockerfile)
        self.assertIn("ffprobe -version | grep -q", dockerfile)
        self.assertNotIn("apt-get install -y --no-install-recommends \\\n        ffmpeg", dockerfile)
        self.assertNotIn('CMD ["python", "tools/local_smoke.py"]', dockerfile)
        self.assertNotIn("github", dockerfile.lower())

        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("--input /in/movie.mp4", readme)
        self.assertIn("--entrypoint python vsr-pro tools/local_smoke.py", readme)

    def test_container_ffmpeg_has_the_basic_profile_encoders(self):
        # The image's FFmpeg was configured without libx264, so the CLI's
        # default software encode stopped on "Unknown encoder 'libx264'".
        # Both stages must fail the build if the encoder goes missing.
        from backend import ffmpeg_profiles

        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        build_stage, runtime_stage = dockerfile.split("\nFROM ", 1)
        encoders = ffmpeg_profiles._PROFILE_DEFS["basic"]["encoders"]
        self.assertTrue(encoders)
        self.assertIn("--enable-gpl", build_stage)
        for encoder in encoders:
            self.assertIn(f"--enable-{encoder}", build_stage)
            for stage in (build_stage, runtime_stage):
                self.assertIn(f'-encoders | grep -q " {encoder} "', stage)
        self.assertIn("libx264-164", runtime_stage)

    def test_runtime_facts_record_resolved_version_and_providers(self):
        fake_ort = SimpleNamespace(
            __version__="1.25.0",
            get_available_providers=lambda: ["CPUExecutionProvider"],
        )
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            facts = local_smoke._onnxruntime_facts()

        self.assertTrue(facts["available"])
        self.assertEqual(facts["version"], "1.25.0")
        self.assertEqual(facts["providers"], ["CPUExecutionProvider"])


if __name__ == "__main__":
    unittest.main()
