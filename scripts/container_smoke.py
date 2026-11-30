"""Build the CPU container image and run one real removal inside it (RM-362).

    python scripts/container_smoke.py
    python scripts/container_smoke.py --engine podman --wsl-distro Ubuntu-24.04

The image is built from ``git archive HEAD``, so it holds exactly the
committed tree: never a local venv, a build folder or uncommitted work. The
script then asserts that the image's FFmpeg is a 9.0.1-or-newer release
build (a development snapshot has no parseable version), removes the
subtitles from ``tests/clips/static_dialogue.mkv`` inside the container,
checks the output with the image's own ffprobe and a full decode, and prints
a JSON summary that records the output's SHA-256.

``--wsl-distro`` runs the engine inside a WSL distribution, for Windows hosts
where Docker Desktop's engine is not running. ``--run-tests`` also runs the
CPU test suite inside the image with ``tests/`` mounted read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ffmpeg_profiles import parse_ffmpeg_version  # noqa: E402
from backend.subprocess_policy import popen_process, run_process  # noqa: E402

MINIMUM_FFMPEG = (9, 0, 1)
PYTEST_PIN = "pytest==9.1.1"


class SmokeError(RuntimeError):
    pass


class Engine:
    """docker or podman, run directly or inside a WSL distribution."""

    def __init__(self, engine: str, wsl_distro: str = "") -> None:
        self.engine = engine
        self.wsl_distro = wsl_distro

    def _prefix(self) -> List[str]:
        if self.wsl_distro:
            return ["wsl.exe", "-d", self.wsl_distro, "--"]
        return []

    def command(self, *args: str) -> List[str]:
        return [*self._prefix(), self.engine, *args]

    def host_command(self, *args: str) -> List[str]:
        """A command on the engine's host (the distro, or this machine)."""
        return [*self._prefix(), *args]

    def path(self, local: Path) -> str:
        """``local`` as the engine sees it."""
        if not self.wsl_distro:
            return str(local)
        result = run_process(
            self.host_command("wslpath", "-a", str(local)),
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode != 0 or not result.stdout.strip():
            raise SmokeError(f"wslpath failed for {local}: {result.stderr}")
        return result.stdout.strip()


def _captured(command: Sequence[str], timeout: float = 600.0) -> str:
    try:
        result = run_process(
            list(command), capture_output=True, text=True, timeout=timeout)
    except OSError as exc:
        raise SmokeError(f"cannot run {command[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise SmokeError(f"{' '.join(command)} timed out after {timeout:g} s") from exc
    if result.returncode != 0:
        raise SmokeError(
            f"{' '.join(command)} exited {result.returncode}: "
            f"{(result.stderr or result.stdout).strip()[-1500:]}")
    return result.stdout


def _streamed(command: Sequence[str]) -> str:
    """Run a long command, echoing its output; return the output's tail."""
    try:
        proc = popen_process(
            list(command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
    except OSError as exc:
        raise SmokeError(f"cannot run {command[0]}: {exc}") from exc
    tail: List[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail = (tail + [line])[-200:]
        returncode = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
    if returncode != 0:
        raise SmokeError(f"{' '.join(command)} exited {returncode}")
    return "".join(tail)


def stage_context(engine: Engine, ref: str, scratch: Path) -> str:
    """Extract ``git archive <ref>`` where the engine can build from it."""
    archive = scratch / "context.tar"
    _captured(["git", "-C", str(ROOT), "archive", "--format=tar",
               "-o", str(archive), ref])
    if engine.wsl_distro:
        # Extract inside the distro's own filesystem: building over /mnt/c
        # walks the context through the slow 9p bridge.
        script = 'set -e; d=$(mktemp -d); tar -xf "$1" -C "$d"; echo "$d"'
        out = _captured(engine.host_command(
            "sh", "-c", script, "sh", engine.path(archive)))
        return out.strip().splitlines()[-1]
    import tarfile

    target = scratch / "context"
    target.mkdir()
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    return str(target)


def check_ffmpeg(engine: Engine, tag: str) -> str:
    banner = _captured(engine.command(
        "run", "--rm", "--entrypoint", "ffmpeg", tag, "-version"))
    first = banner.splitlines()[0] if banner.splitlines() else ""
    version = parse_ffmpeg_version(first)
    if not version:
        raise SmokeError(f"image FFmpeg is not a release build: {first!r}")
    if version < MINIMUM_FFMPEG:
        raise SmokeError(f"image FFmpeg {version} is older than 9.0.1")
    return first


def probe_frames(engine: Engine, tag: str, mount: str, path: str) -> dict:
    out = _captured(engine.command(
        "run", "--rm", "--mount", mount, "--entrypoint", "ffprobe", tag,
        "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,profile,pix_fmt,width,height,nb_read_frames,"
        "color_space,color_range,color_primaries,color_transfer",
        "-of", "json", path,
    ))
    streams = json.loads(out).get("streams") or []
    if not streams:
        raise SmokeError(f"no video stream in {path}")
    return streams[0]


def run_tests(engine: Engine, tag: str, context: str) -> str:
    tests = (f"{context}/tests" if engine.wsl_distro
             else str(Path(context) / "tests"))
    mount = f"type=bind,source={tests},target=/app/tests,readonly"
    tail = _streamed(engine.command(
        "run", "--rm", "--mount", mount, "--entrypoint", "sh", tag, "-c",
        f"python -m pip install --no-cache-dir -q {PYTEST_PIN} "
        "&& python -m pytest tests -q -p no:cacheprovider -rs",
    ))
    summary = [line for line in tail.splitlines()
               if re.search(r"\d+ (passed|failed)", line)]
    return summary[-1].strip("= ") if summary else ""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", default="docker",
                        help="container CLI: docker (default) or podman")
    parser.add_argument("--wsl-distro", default="",
                        help="run the engine inside this WSL distribution")
    parser.add_argument("--tag", default="vsr-pro")
    parser.add_argument("--ref", default="HEAD",
                        help="git revision to build (default HEAD)")
    parser.add_argument("--clip", default="tests/clips/static_dialogue.mkv")
    parser.add_argument("--out-dir", default="output/container-smoke")
    parser.add_argument("--skip-build", action="store_true",
                        help="reuse an existing image with this tag")
    parser.add_argument("--run-tests", action="store_true",
                        help="also run the CPU test suite inside the image")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    engine = Engine(args.engine, args.wsl_distro)
    clip = (ROOT / args.clip).resolve()
    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{clip.stem}_no_sub.mp4"
    if output.exists():
        output.unlink()
    summary: dict = {"engine": args.engine, "wsl_distro": args.wsl_distro,
                     "tag": args.tag}
    context = ""
    with tempfile.TemporaryDirectory(prefix="vsr-container-") as scratch:
        try:
            _captured(engine.command("version"), timeout=60)
            if not args.skip_build or args.run_tests:
                context = stage_context(engine, args.ref, Path(scratch))
            if not args.skip_build:
                _streamed(engine.command("build", "-t", args.tag, context))
            summary["image_id"] = _captured(engine.command(
                "image", "inspect", "--format", "{{.Id}}", args.tag)).strip()
            summary["ffmpeg"] = check_ffmpeg(engine, args.tag)
            in_mount = (f"type=bind,source={engine.path(clip.parent)},"
                        "target=/in,readonly")
            out_mount = f"type=bind,source={engine.path(out_dir)},target=/out"
            _streamed(engine.command(
                "run", "--rm", "--mount", in_mount, "--mount", out_mount,
                args.tag, "--input", f"/in/{clip.name}",
                "--output", f"/out/{output.name}", "--gpu", "-1",
                "--no-audio", "--no-resume",
            ))
            if not output.is_file() or output.stat().st_size == 0:
                raise SmokeError(f"no output written at {output}")
            source = probe_frames(engine, args.tag, in_mount, f"/in/{clip.name}")
            result = probe_frames(engine, args.tag, out_mount, f"/out/{output.name}")
            if int(result["nb_read_frames"]) != int(source["nb_read_frames"]):
                raise SmokeError(
                    f"output has {result['nb_read_frames']} frames, source "
                    f"has {source['nb_read_frames']}")
            decode = run_process(engine.command(
                "run", "--rm", "--mount", out_mount, "--entrypoint", "ffmpeg",
                args.tag, "-v", "error", "-i", f"/out/{output.name}",
                "-f", "null", "-",
            ), capture_output=True, text=True, timeout=600)
            if decode.returncode != 0 or decode.stderr.strip():
                raise SmokeError(f"output does not decode cleanly: {decode.stderr}")
            summary.update({
                "source": source,
                "output": str(output),
                "output_stream": result,
                "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            })
            if args.run_tests:
                summary["tests"] = run_tests(engine, args.tag, context)
        except SmokeError as exc:
            summary["error"] = str(exc)
        finally:
            # Only ever the directory mktemp made inside the distro.
            if engine.wsl_distro and re.fullmatch(r"/tmp/tmp\.\w+", context):
                run_process(engine.host_command("rm", "-rf", context),
                            timeout=120)
    (out_dir / "container-smoke.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if "error" in summary else 0


if __name__ == "__main__":
    sys.exit(main())
