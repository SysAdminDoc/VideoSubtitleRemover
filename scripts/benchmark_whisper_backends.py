"""Compare the two Whisper fallback backends on clips with known transcripts.

Both backends in ``backend/whisper_fallback.py`` are driven through the same
functions the pipeline calls, so a failure here is a failure in the product,
not in a stand-in:

- ``run_whisper_segments`` (faster-whisper on the CPU), fed the 16 kHz mono
  PCM that ``extract_audio_to_temp`` writes for a real run;
- ``run_ffmpeg_whisper_segments`` (FFmpeg's whisper filter, whisper.cpp).

The corpus is rebuilt on demand into ``--corpus-dir``: three clips spoken by
the Windows SAPI voices from text written for this benchmark (no third-party
rights at all), and four LibriSpeech test-clean utterances (CC BY 4.0) fetched
from the Hugging Face datasets-server by row and checked against their ids.
Every clip's SHA-256 lands in the evidence, so a rerun shows whether it
measured the same audio.

    python scripts/benchmark_whisper_backends.py --corpus-dir <dir> \\
        --ggml-model <ggml-base.en.bin> --out docs/benchmarks/whisper-backends.json

faster-whisper is optional and not in requirements.txt; install it into the
interpreter that runs this script. FFmpeg must be a build with the whisper
filter (gyan.dev full builds since 8.0 carry it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import whisper_fallback as wf  # noqa: E402

SCHEMA = "vsr.whisper_backend_benchmark.v1"
LIBRISPEECH_ROWS = (
    "https://datasets-server.huggingface.co/rows?dataset=openslr%2Flibrispeech_asr"
    "&config=clean&split=test&offset={offset}&length=1"
)
LIBRISPEECH_LICENSE = {
    "license": "CC-BY-4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "attribution": (
        "LibriSpeech ASR corpus, Vassil Panayotov, Guoguo Chen, Daniel Povey "
        "and Sanjeev Khudanpur, from LibriVox public-domain audiobooks"
    ),
    "dataset_url": "https://www.openslr.org/12",
}
SYNTH_CLIPS = {
    "synth_ferry": ("Microsoft David Desktop", 0, (
        "The river crossing opened at dawn, and the ferry carried a dozen "
        "passengers, a few bicycles, and a crate of apples to the far bank "
        "before the fog lifted.")),
    "synth_export": ("Microsoft Zira Desktop", 0, (
        "Please check the left panel before you start the export. If the "
        "progress bar stops moving for more than a minute, cancel the job "
        "and try a smaller batch.")),
    "synth_library": ("Microsoft David Desktop", 1, (
        "Our library keeps old maps in a cool room downstairs. Visitors may "
        "look at them on Tuesday afternoons, but nobody is allowed to take "
        "photographs of the fragile ones.")),
}
# (row offset in the test split, expected utterance id)
LIBRISPEECH_CLIPS = (
    (1, "6930-75918-0001"),
    (19, "6930-75918-0019"),
    (1405, "7021-79730-0006"),
    (1407, "7021-79730-0008"),
)
_SAPI_SCRIPT = r"""
param([string]$TextFile, [string]$OutWav, [string]$Voice, [int]$Rate)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $s.SelectVoice($Voice)
    $s.Rate = $Rate
    $fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
    $s.SetOutputToWaveFile($OutWav, $fmt)
    $s.Speak([IO.File]::ReadAllText($TextFile))
    $s.SetOutputToNull()
} finally { $s.Dispose() }
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=60, check=True,
    ).stdout.strip()
    return float(out)


def _to_pcm16k(src: Path, dst: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
         "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(dst)],
        capture_output=True, timeout=120, check=True,
    )


def build_corpus(corpus_dir: Path) -> list[dict]:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict] = []
    env = {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}
    script = corpus_dir / "_sapi.ps1"
    for name, (voice, rate, text) in SYNTH_CLIPS.items():
        wav = corpus_dir / f"{name}.wav"
        if not wav.is_file():
            script.write_text(_SAPI_SCRIPT, encoding="ascii")
            text_file = corpus_dir / f"{name}.txt"
            text_file.write_text(text, encoding="utf-8")
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive",
                 "-ExecutionPolicy", "Bypass", "-File", str(script),
                 "-TextFile", str(text_file), "-OutWav", str(wav),
                 "-Voice", voice, "-Rate", str(rate)],
                capture_output=True, timeout=120, check=True, env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        clips.append({
            "id": name, "path": str(wav), "reference": text,
            "source": {
                "kind": "synthesized",
                "detail": f"Windows SAPI {voice}, rate {rate}, 16 kHz mono",
                "license": "MIT",
                "note": "Text written for this benchmark and spoken locally.",
            },
        })
    for offset, uid in LIBRISPEECH_CLIPS:
        flac = corpus_dir / f"{uid}.flac"
        meta_path = corpus_dir / f"{uid}.json"
        if not (flac.is_file() and meta_path.is_file()):
            url = LIBRISPEECH_ROWS.format(offset=offset)
            with urllib.request.urlopen(url, timeout=60) as resp:
                row = json.loads(resp.read().decode("utf-8"))["rows"][0]["row"]
            if row.get("id") != uid:
                raise SystemExit(f"row {offset} is {row.get('id')}, expected {uid}")
            src = row["audio"][0]["src"]
            revision = re.search(r"/--/([0-9a-f]{40})/--/", src)
            with urllib.request.urlopen(src, timeout=60) as resp:
                flac.write_bytes(resp.read())
            meta_path.write_text(json.dumps({
                "text": row["text"], "speaker_id": row["speaker_id"],
                "revision": revision.group(1) if revision else "",
            }), encoding="utf-8")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        clips.append({
            "id": uid, "path": str(flac), "reference": meta["text"],
            "source": dict(LIBRISPEECH_LICENSE, **{
                "kind": "librispeech-test-clean",
                "speaker_id": meta["speaker_id"],
                "hf_dataset": "openslr/librispeech_asr",
                "hf_revision": meta["revision"],
                "row_offset": offset,
            }),
        })
    for clip in clips:
        path = Path(clip["path"])
        clip["sha256"] = _sha256(path)
        clip["duration_s"] = round(_duration(path), 3)
        pcm = corpus_dir / "pcm16k" / f"{clip['id']}.wav"
        pcm.parent.mkdir(exist_ok=True)
        if not pcm.is_file():
            _to_pcm16k(path, pcm)
        clip["pcm16k"] = str(pcm)
    return clips


def _allowed_cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    if os.name == "nt":
        import ctypes
        process_mask = ctypes.c_size_t()
        system_mask = ctypes.c_size_t()
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        if kernel32.GetProcessAffinityMask(
                ctypes.c_void_p(kernel32.GetCurrentProcess()),
                ctypes.byref(process_mask), ctypes.byref(system_mask)):
            return bin(process_mask.value).count("1")
    return os.cpu_count()


class CpuClock:
    """CPU seconds used by this process and every child it starts.

    Wall time on a shared, core-capped host mostly measures who else is
    running. A Windows job object counts user and kernel time for every
    process in it, finished ones included, so the FFmpeg child is charged
    to the run that started it. Elsewhere getrusage covers this process and
    its reaped children.
    """

    def __init__(self):
        self.source = "time.process_time (this process only)"
        self._job = None
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _Accounting(ctypes.Structure):
                _fields_ = [
                    ("TotalUserTime", ctypes.c_int64),
                    ("TotalKernelTime", ctypes.c_int64),
                    ("ThisPeriodTotalUserTime", ctypes.c_int64),
                    ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                    ("TotalPageFaultCount", wintypes.DWORD),
                    ("TotalProcesses", wintypes.DWORD),
                    ("ActiveProcesses", wintypes.DWORD),
                    ("TotalTerminatedProcesses", wintypes.DWORD),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            kernel32.QueryInformationJobObject.argtypes = [
                wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                wintypes.DWORD, ctypes.c_void_p]
            job = kernel32.CreateJobObjectW(None, None)
            # Jobs nest on Windows 8 and later, so this works inside a
            # memory-capped job as well.
            if job and kernel32.AssignProcessToJobObject(
                    job, kernel32.GetCurrentProcess()):
                self._job = job
                self._kernel32 = kernel32
                self._accounting = _Accounting
                self.source = ("Windows job object accounting (this process "
                               "and every child it started)")
        else:
            try:
                import resource  # noqa: F401
                self.source = "getrusage (self plus reaped children)"
            except ImportError:
                pass

    def seconds(self) -> float:
        if self._job is not None:
            import ctypes
            info = self._accounting()
            if self._kernel32.QueryInformationJobObject(
                    self._job, 1, ctypes.byref(info), ctypes.sizeof(info), None):
                return (info.TotalUserTime + info.TotalKernelTime) / 1e7
        if self.source.startswith("getrusage"):
            import resource
            total = 0.0
            for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
                usage = resource.getrusage(who)
                total += usage.ru_utime + usage.ru_stime
            return total
        return time.process_time()


def normalize_words(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def word_errors(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, 1):
        current = [i] + [0] * len(hypothesis)
        for j, hyp_word in enumerate(hypothesis, 1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_word != hyp_word),
            )
        previous = current
    return previous[-1]


def _run(backend: dict, clip: dict, ggml_model: str, clock: CpuClock):
    cpu_start = clock.seconds()
    start = time.perf_counter()
    if backend["kind"] == "ffmpeg":
        segments = wf.run_ffmpeg_whisper_segments(
            clip["path"], ggml_model, language="en",
            queue_seconds=backend["queue_seconds"])
    else:
        segments = wf.run_whisper_segments(
            clip["pcm16k"], model_size=backend["model"], language="en")
    return (segments, time.perf_counter() - start,
            clock.seconds() - cpu_start)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True)
    parser.add_argument("--ggml-model", required=True)
    parser.add_argument("--ggml-model-source", default="")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="")
    parser.add_argument(
        "--corpus-only", action="store_true",
        help="build the corpus and exit; SAPI synthesis can stall inside a "
             "CPU- or memory-capped job, so build first, then benchmark")
    args = parser.parse_args(argv)

    clips = build_corpus(Path(args.corpus_dir))
    if args.corpus_only:
        for clip in clips:
            print(f"{clip['id']:<18} {clip['duration_s']:>7.3f}s {clip['sha256']}")
        return 0
    if not args.out:
        parser.error("--out is required unless --corpus-only is given")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # The product checks importability in a subprocess with a 20 s budget.
    # A loaded or capped host can miss that and disable the backend for the
    # whole process, which would read here as a 100% error rate. Import it
    # directly so the benchmark measures transcription, and record the cost.
    import_started = time.perf_counter()
    try:
        import faster_whisper  # noqa: F401
        import_seconds = round(time.perf_counter() - import_started, 3)
    except ImportError:
        import_seconds = None
    backends = [
        {"name": "faster-whisper tiny (app default)", "kind": "faster-whisper",
         "model": "tiny"},
        {"name": "faster-whisper base.en", "kind": "faster-whisper",
         "model": "base.en"},
        {"name": "ffmpeg whisper base.en queue 3 s (app default)",
         "kind": "ffmpeg", "queue_seconds": 3.0},
        {"name": "ffmpeg whisper base.en queue 30 s", "kind": "ffmpeg",
         "queue_seconds": 30.0},
    ]
    clock = CpuClock()
    results = []
    for backend in backends:
        _run(backend, clips[0], args.ggml_model, clock)  # warm the disk cache
        per_clip = []
        for clip in clips:
            times = []
            cpu_times = []
            segments = None
            for _ in range(max(1, args.repeats)):
                segments, elapsed, cpu = _run(
                    backend, clip, args.ggml_model, clock)
                times.append(elapsed)
                cpu_times.append(cpu)
            hypothesis = " ".join(text for _s, _e, text in (segments or []))
            ref_words = normalize_words(clip["reference"])
            errors = word_errors(ref_words, normalize_words(hypothesis))
            wall = statistics.median(times)
            per_clip.append({
                "clip": clip["id"],
                "ok": segments is not None,
                "segments": len(segments or []),
                "speech_span_s": (
                    [round(segments[0][0], 2), round(segments[-1][1], 2)]
                    if segments else None),
                "reference_words": len(ref_words),
                "word_errors": errors,
                "wer": round(errors / max(1, len(ref_words)), 4),
                "wall_s_median": round(wall, 3),
                "wall_s_runs": [round(t, 3) for t in times],
                "cpu_s_median": round(statistics.median(cpu_times), 3),
                "cpu_s_runs": [round(t, 3) for t in cpu_times],
                "real_time_factor": round(wall / clip["duration_s"], 3),
                "hypothesis": hypothesis,
            })
            print(f"{backend['name']:<50} {clip['id']:<18} "
                  f"wer {per_clip[-1]['wer']:.3f} wall {wall:.2f}s "
                  f"cpu {per_clip[-1]['cpu_s_median']:.2f}s", flush=True)
        total_ref = sum(item["reference_words"] for item in per_clip)
        total_err = sum(item["word_errors"] for item in per_clip)
        results.append({
            "backend": backend,
            "failed_clips": [i["clip"] for i in per_clip if not i["ok"]],
            "corpus_wer": round(total_err / max(1, total_ref), 4),
            "total_wall_s": round(sum(i["wall_s_median"] for i in per_clip), 3),
            "total_cpu_s": round(sum(i["cpu_s_median"] for i in per_clip), 3),
            "mean_real_time_factor": round(statistics.mean(
                i["real_time_factor"] for i in per_clip), 3),
            "clips": per_clip,
        })

    versions = {}
    for module in ("faster_whisper", "ctranslate2", "numpy"):
        try:
            versions[module] = __import__(module).__version__
        except Exception:
            versions[module] = "missing"
    ffmpeg_version = subprocess.run(
        ["ffmpeg", "-hide_banner", "-version"], capture_output=True,
        text=True, timeout=30).stdout.splitlines()[0]
    evidence = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": (
            "python scripts/benchmark_whisper_backends.py --corpus-dir <dir> "
            f"--ggml-model <{Path(args.ggml_model).name}> "
            f"--repeats {args.repeats} --out <file>"),
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus_allowed": _allowed_cpus(),
            "logical_cpus_total": os.cpu_count(),
        },
        "ffmpeg": ffmpeg_version,
        "python": platform.python_version(),
        "packages": versions,
        "faster_whisper_import_s": import_seconds,
        "ggml_model": {
            "file": Path(args.ggml_model).name,
            "sha256": _sha256(Path(args.ggml_model)),
            "source": args.ggml_model_source,
        },
        "wer_normalization": (
            "lowercase, hyphens to spaces, everything but a-z 0-9 and "
            "apostrophes dropped, word-level Levenshtein over the joined "
            "segment text"),
        "timing": (
            "median wall time of the backend call over the repeats, model "
            "load included, because the pipeline loads the model once per "
            "file; one discarded warm-up call per backend. CPU seconds are "
            "measured the same way and include the FFmpeg child; on a shared "
            "or core-capped host they compare the backends better than wall "
            "time does"),
        "cpu_clock": clock.source,
        "corpus": [
            {k: v for k, v in clip.items() if k not in ("path", "pcm16k")}
            for clip in clips
        ],
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8",
                   newline="\n")
    print(f"wrote {out}")
    return 0 if not any(r["failed_clips"] for r in results) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
