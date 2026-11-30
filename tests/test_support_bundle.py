import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest import mock

from backend.support_bundle import create_support_bundle
from backend import ffmpeg_profiles

ROOT = Path(__file__).resolve().parents[1]


class SupportBundleTests(unittest.TestCase):
    def test_bundle_redacts_settings_logs_and_batch_report_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = root / "settings.json"
            settings.write_text(
                json.dumps({
                    "output_codec": "vvc",
                    "whisper_model_path": "C:/Users/example/models/ggml.bin",
                    "window_geometry": "1800x1200+0+0",
                }),
                encoding="utf-8",
            )
            log = root / "vsr_pro.log"
            log.write_text(
                "failed at C:/Users/example/Videos/source.mp4\n",
                encoding="utf-8",
            )
            report = root / "vsr-batch-summary.json"
            report.write_text(
                json.dumps({
                    "stage_summary": {
                        "slowest_stage": {"name": "ocr", "seconds": 3.0},
                        "stage_totals": {"ocr": 3.0, "mux": 0.2},
                    },
                    "files": [{
                        "input": "C:/Users/example/Videos/source.mp4",
                        "output": "D:/Exports/source_clean.mp4",
                        "input_name": "source.mp4",
                        "status": "failed",
                        "stage_timings": {"ocr": 3.0, "mux": 0.2},
                        "dominant_stage": {"name": "ocr", "seconds": 3.0},
                    }],
                }),
                encoding="utf-8",
            )
            out = root / "support.zip"

            created = create_support_bundle(
                out,
                settings_path=settings,
                log_path=log,
                batch_report_paths=[report],
                app_version="9.9.9",
                extra_facts={
                    "settings_file": str(settings),
                    "ffmpeg_ready": True,
                },
            )

            self.assertEqual(created, out)
            with zipfile.ZipFile(out) as bundle:
                names = set(bundle.namelist())
                self.assertIn("support.json", names)
                self.assertIn("settings.redacted.json", names)
                self.assertIn("vsr_pro.redacted.log", names)
                self.assertIn("batch-report-1.redacted.json", names)

                support = json.loads(bundle.read("support.json"))
                self.assertEqual(support["schema"], "vsr.support_bundle.v1")
                self.assertEqual(support["app_version"], "9.9.9")
                self.assertIn("ffmpeg", support["tools"])
                self.assertIn("ffprobe", support["tools"])
                self.assertEqual(
                    support["ffmpeg_profiles"]["schema"],
                    "vsr.ffmpeg_profiles.v1",
                )
                self.assertEqual(
                    support["backend_status"]["schema"],
                    "vsr.backend_status.v1",
                )
                self.assertIn("summary", support["backend_status"])
                self.assertEqual(
                    support["dependency_diagnostics"]["opencv"]["schema"],
                    "vsr.opencv_wheels.v1",
                )
                self.assertEqual(
                    support["dependency_diagnostics"]["onnxruntime"]["schema"],
                    "vsr.onnxruntime_providers.v1",
                )
                self.assertIn(
                    "preloadStatus",
                    support["dependency_diagnostics"]["onnxruntime"]["cuda"],
                )
                self.assertEqual(
                    support["model_cache"]["schema"],
                    "vsr.model_cache_status.v1",
                )
                self.assertIn("opencv_libpng", support["security"])
                self.assertEqual(
                    support["security"]["opencv_libpng"]["fixed_version"],
                    "1.6.54",
                )
                self.assertEqual(support["facts"]["settings_file"], "<redacted>")
                self.assertTrue(support["facts"]["ffmpeg_ready"])

                redacted_settings = json.loads(
                    bundle.read("settings.redacted.json")
                )
                self.assertEqual(redacted_settings["output_codec"], "vvc")
                self.assertEqual(
                    redacted_settings["whisper_model_path"],
                    "<redacted>",
                )
                self.assertEqual(
                    redacted_settings["window_geometry"],
                    "<redacted>",
                )

                redacted_log = bundle.read("vsr_pro.redacted.log").decode()
                self.assertNotIn("C:/Users/example", redacted_log)
                self.assertIn("source.mp4", redacted_log)

                redacted_report = json.loads(
                    bundle.read("batch-report-1.redacted.json")
                )
                record = redacted_report["files"][0]
                self.assertEqual(record["input"], "<redacted>")
                self.assertEqual(record["output"], "<redacted>")
                self.assertEqual(record["input_name"], "source.mp4")
                self.assertEqual(record["stage_timings"]["ocr"], 3.0)
                self.assertEqual(record["dominant_stage"]["name"], "ocr")
                self.assertEqual(
                    redacted_report["stage_summary"]["slowest_stage"]["name"],
                    "ocr",
                )

    def test_bundle_adds_zip_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            created = create_support_bundle(
                Path(tmp) / "support",
                app_version="1.0",
            )

            self.assertEqual(created.suffix, ".zip")
            self.assertTrue(created.exists())

    def test_bundle_records_model_identity_but_redacts_cache_path(self):
        from backend.adapter_manifest import write_adapter_provenance

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                "APPDATA": str(root),
                "HOME": str(root),
                "USERPROFILE": str(root),
                "VSR_VACE_AUTO_FETCH": "0",
                "VSR_ALLOW_UNVERIFIED_MODELS": "false",
            }
            cache_path = root / "private-user" / "models" / "vace"
            payload = {
                "schema": "vsr.model_provenance.v1",
                "repository": "Wan-AI/Wan2.1-VACE-1.3B",
                "commit": "a" * 40,
                "files": [{
                    "path": "weights.safetensors",
                    "expectedSha256": "b" * 64,
                    "actualSha256": "b" * 64,
                    "hashStatus": "verified",
                }],
                "cachePath": str(cache_path),
                "verified": True,
                "unsafeOverride": False,
            }
            write_adapter_provenance("vace-wan13b", payload, env)
            out = root / "support.zip"
            with mock.patch.dict(os.environ, env, clear=False):
                create_support_bundle(out, app_version="9.9.9")

            with zipfile.ZipFile(out) as bundle:
                support = json.loads(bundle.read("support.json"))

        recorded = support["model_provenance"]["vace-wan13b"]
        self.assertEqual(recorded["commit"], "a" * 40)
        self.assertEqual(recorded["files"][0]["actualSha256"], "b" * 64)
        self.assertEqual(recorded["cachePath"], "<redacted>")
        self.assertFalse(support["env_flags"]["VSR_VACE_AUTO_FETCH"])
        self.assertFalse(support["env_flags"]["VSR_ALLOW_UNVERIFIED_MODELS"])
        self.assertTrue(any(
            item["name"] == "Wan2.1-VACE-1.3B"
            for item in support["optional_outbound_models"]
        ))

    def test_cli_support_bundle_entrypoint_is_dependency_light(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "support.zip"

            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "backend.cli",
                    "--support-bundle",
                    str(out),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                # This asserts dependency weight, not speed. A 30 s budget
                # made it flaky inside the full suite on a loaded machine
                # while passing in isolation, which trains people to re-run
                # instead of reading failures.
                timeout=180,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(out.exists())
            self.assertIn("[support] wrote", result.stdout)

    def test_bug_report_form_requests_support_bundle(self):
        form = (
            ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml"
        ).read_text(encoding="utf-8")

        self.assertIn("Support bundle", form)
        self.assertIn("python -m backend.cli --support-bundle", form)


class FfmpegProfileTests(unittest.TestCase):
    def _profiles(self, *, filters="", encoders="", ffmpeg=True, ffprobe=True):
        def which(name):
            if name == "ffmpeg" and ffmpeg:
                return "ffmpeg"
            if name == "ffprobe" and ffprobe:
                return "ffprobe"
            return None

        def run_text(command, timeout):
            if "-filters" in command:
                return filters, ""
            if "-encoders" in command:
                return encoders, ""
            return "ffmpeg version test", ""

        with mock.patch.object(ffmpeg_profiles.shutil, "which", which):
            with mock.patch.object(ffmpeg_profiles, "_run_ffmpeg_text", run_text):
                return ffmpeg_profiles.collect_ffmpeg_capability_profiles()

    def test_profiles_report_exact_missing_filters_and_encoder_groups(self):
        payload = self._profiles(
            filters=(
                " ..C loudnorm         A->A       EBU R128 loudness\n"
                " ..C whisper          A->A       Whisper filter\n"
            ),
            encoders=(
                " V..... libx264       H.264\n"
                " V..... libx265       H.265\n"
                " V..... libsvtav1     AV1\n"
            ),
        )
        by_name = {entry["name"]: entry for entry in payload["profiles"]}

        self.assertFalse(by_name["advanced_quality"]["available"])
        self.assertEqual(
            by_name["advanced_quality"]["missing"]["filters"],
            ["libvmaf"],
        )
        self.assertFalse(by_name["modern_codec"]["available"])
        self.assertEqual(
            by_name["modern_codec"]["missing"]["encoder_groups"][0]["name"],
            "vvc",
        )
        self.assertIn("libvvenc", by_name["modern_codec"]["reason"])

    def test_d3d12_profile_is_advertised_evidence_not_runtime_claim(self):
        payload = ffmpeg_profiles.d3d12_advertised_capabilities(
            version_text="ffmpeg version 8.1.1-full_build",
            filters={"scale_d3d12", "deinterlace_d3d12"},
            encoders={"h264_d3d12va", "av1_d3d12va"},
            hwaccels={"d3d12va"},
        )

        self.assertTrue(payload["available"])
        self.assertTrue(payload["runtime_smoke_required"])
        self.assertIn("h264_d3d12va", payload["advertised_encoders"])

        missing = ffmpeg_profiles.d3d12_advertised_capabilities(
            version_text="ffmpeg version 7.1",
            filters=set(),
            encoders=set(),
            hwaccels=set(),
        )
        self.assertFalse(missing["available"])
        self.assertIn("8.1", missing["reason"])

    def test_unreadable_version_is_not_reported_as_too_old(self):
        # A loaded machine timed out `ffmpeg -version` on a 9.0.1 build and
        # the D3D12 opt-in was skipped with "FFmpeg 8.1 or newer is
        # required". Fail closed, but name the real reason.
        from backend import encoder

        listings = {
            "-filters": " .. scale_d3d12 V->V x\n .. deinterlace_d3d12 V->V x\n",
            "-encoders": " V....D h264_d3d12va D3D12VA h264 encoder\n",
            "-hwaccels": "Hardware acceleration methods:\nd3d12va\n",
        }

        def run(command, **kwargs):
            if command[-1] == "-version":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            return subprocess.CompletedProcess(
                command, 0, listings[command[-1]], "")

        with mock.patch.object(
            ffmpeg_profiles.shutil, "which", lambda name: name,
        ), mock.patch.object(
            ffmpeg_profiles, "run_process", side_effect=run,
        ), mock.patch.object(encoder.sys, "platform", "win32"):
            report = encoder.probe_d3d12_encoder("h264")

        features = report["advertised_features"]
        self.assertFalse(report["available"])
        self.assertFalse(report["smoke_attempted"])
        self.assertIn("could not be read", report["reason"])
        self.assertNotIn("8.1 or newer is required", report["reason"])
        self.assertIn("timed out", features["version_error"])
        self.assertEqual(features["advertised_encoders"], ["h264_d3d12va"])

    def test_config_preflight_is_scoped_to_selected_options(self):
        payload = self._profiles(
            filters=" ..C loudnorm         A->A       EBU R128 loudness\n",
            encoders=(
                " V..... libx264       H.264\n"
                " V..... libx265       H.265\n"
            ),
        )
        from backend.config import ProcessingConfig

        h265 = ProcessingConfig(output_codec="h265", preserve_audio=False)
        self.assertEqual(
            ffmpeg_profiles.missing_profile_requirements_for_config(h265, payload),
            [],
        )
        vvc = ProcessingConfig(output_codec="vvc", preserve_audio=False)
        missing = ffmpeg_profiles.missing_profile_requirements_for_config(
            vvc,
            payload,
        )
        self.assertEqual(missing[0]["profile"], "modern_codec")
        self.assertIn("libvvenc", missing[0]["reason"])

    def test_self_test_entries_include_four_profiles(self):
        payload = self._profiles(filters="", encoders="", ffmpeg=False, ffprobe=False)
        entries = ffmpeg_profiles.ffmpeg_profile_entries(payload)

        self.assertEqual(
            [entry["name"] for entry in entries],
            ["basic", "advanced_quality", "speech_fallback", "modern_codec"],
        )
        self.assertIn("ffmpeg", entries[0]["reason"])

    def test_inference_smoke_records_real_execution(self):
        import numpy as np
        from backend import support_bundle

        class FakeDetector:
            def __init__(self, *a, **k):
                self._engine_name = "RapidOCR"

            def detect(self, image, threshold):
                return [(10, 10, 50, 30)]

        class FakeLama:
            def __init__(self, *a, **k):
                self._backend_name = "ONNX (CPUExecutionProvider)"

            def inpaint(self, frames, masks):
                return [f.copy() for f in frames]

        with mock.patch("backend.detection.SubtitleDetector", FakeDetector), \
                mock.patch("backend.inpainters.LAMAInpainter", FakeLama):
            result = support_bundle.run_inference_smoke(device="cpu")

        self.assertEqual(result["schema"], support_bundle.INFERENCE_SMOKE_SCHEMA)
        ocr = result["ocr"][0]
        self.assertTrue(ocr["ran"] and ocr["passed"])
        self.assertEqual(ocr["provider"], "RapidOCR")
        lama = [e for e in result["inpaint"] if e["name"] == "lama"][0]
        self.assertTrue(lama["ran"] and lama["passed"])
        self.assertIn("CPUExecutionProvider", lama["provider"])
        self.assertIsInstance(lama["ms"], float)

    def test_inference_smoke_reports_backend_failure(self):
        from backend import support_bundle

        class BrokenLama:
            def __init__(self, *a, **k):
                pass

            def inpaint(self, frames, masks):
                raise RuntimeError("model file missing")

        with mock.patch("backend.inpainters.LAMAInpainter", BrokenLama):
            result = support_bundle.run_inference_smoke(device="cpu")

        lama = [e for e in result["inpaint"] if e["name"] == "lama"][0]
        self.assertFalse(lama["ran"])
        self.assertFalse(lama["passed"])
        self.assertIn("model file missing", lama["reason"])

    def test_self_test_flags_vulnerable_ffmpeg_runtime(self):
        from backend import support_bundle

        with mock.patch.object(
            support_bundle,
            "probe_ffmpeg_security",
            return_value={
                "available": True,
                "version": "8.1.1",
                "vulnerable": True,
                "fixed_in": "8.1.2",
                "reason": "FFmpeg 8.1.1 predates 8.1.2 security backports",
            },
        ):
            results = support_bundle.run_self_test()

        security = {entry["name"]: entry for entry in results.get("security", [])}
        self.assertIn("FFmpeg runtime CVE floor", security)
        self.assertFalse(security["FFmpeg runtime CVE floor"]["available"])
        self.assertIn("8.1.2", security["FFmpeg runtime CVE floor"]["reason"])
        self.assertIn("VLM endpoint privacy", security)
        self.assertTrue(security["VLM endpoint privacy"]["available"])
        self.assertIn(
            "Frame pixels stay",
            security["VLM endpoint privacy"]["reason"],
        )

    def test_self_test_flags_unclassified_ffmpeg_runtime(self):
        from backend import support_bundle

        with mock.patch.object(
            support_bundle,
            "probe_ffmpeg_security",
            return_value={
                "available": True,
                "version": "9.0.0",
                "classification": "unknown",
                "safe": False,
                "vulnerable": False,
                "reason": "FFmpeg 9.0.0 is on an unclassified release branch",
            },
        ):
            results = support_bundle.run_self_test()

        security = {entry["name"]: entry for entry in results.get("security", [])}
        check = security["FFmpeg runtime CVE floor"]
        self.assertFalse(check["available"])
        self.assertIn("unclassified", check["reason"])


if __name__ == "__main__":
    unittest.main()


class SupportPayloadRedactionTests(unittest.TestCase):
    """RM-168: support.json was the one bundle artifact written unredacted.

    Settings, logs and reports all went through the scrubber, but the largest
    file did not -- and it embeds the OpenCV wheel diagnostics, whose
    `imported.file` is `cv2.__file__`: an absolute path carrying the user's
    Windows account name and directory layout. Users are told to attach this
    archive to bug reports.
    """

    def test_support_json_carries_no_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "support.zip"
            create_support_bundle(str(out), app_version="9.9.9")
            with zipfile.ZipFile(out) as bundle:
                raw = bundle.read("support.json").decode("utf-8", "replace")

        lowered = raw.lower()
        for probe in ("c:\\users", "c:/users", "site-packages", "appdata"):
            with self.subTest(probe=probe):
                self.assertNotIn(probe, lowered)
        self.assertNotIn(str(Path.home()), raw)
        self.assertNotRegex(raw, r"[A-Za-z]:\\")

    def test_opencv_wheel_diagnostics_are_scrubbed_not_dropped(self):
        # The diagnostics must survive redaction -- they are the reason the
        # bundle exists -- with only the directory tree removed.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "support.zip"
            create_support_bundle(str(out), app_version="9.9.9")
            with zipfile.ZipFile(out) as bundle:
                payload = json.loads(bundle.read("support.json"))

        diagnostics = payload.get("dependency_diagnostics", {})
        self.assertIn("opencv", diagnostics)
        imported = diagnostics["opencv"].get("imported", {})
        self.assertIn("file", imported)
        if imported["file"]:
            self.assertNotIn(":", imported["file"].replace("<path>", ""))
