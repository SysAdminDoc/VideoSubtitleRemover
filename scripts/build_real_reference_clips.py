"""Build the real-footage reference clips in tests/clips from CC0 sources.

Each source is a Wikimedia Commons upload whose machine-readable licence
(extmetadata ``License``) is ``cc0`` with a single licence tag, checked when
the clip was added. A six-second excerpt is scaled to 640x360 and encoded
twice from one decode:

- ``real_<name>_clean.mkv``: the excerpt as it is, the ground truth;
- ``real_<name>.mkv``: the same frames with captions written for this
  corpus burned in by FFmpeg's drawtext.

Holding the clean frames is what lets the corpus score a removal against
what was really behind the text, not only against the subtitled input.
The caption rectangles and time spans the manifest needs are measured from
the difference between the two encodes, so they cover the text exactly.

    python scripts/build_real_reference_clips.py --source-dir <dir>

``--source-dir`` holds the downloaded originals named ``<name>.<ext>``. x264
output is not bit-identical across FFmpeg builds, so the committed files and
their manifest hashes are the record; this script documents how they were
made and can rebuild them for review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.subprocess_policy import run_process  # noqa: E402

CLIPS_DIR = ROOT / "tests" / "clips"
WIDTH, HEIGHT = 640, 360
SECONDS = 6.0
FONT = "C\\:/Windows/Fonts/arialbd.ttf"

SOURCES = {
    "stream": {
        "title": "File:Running Stream Of Water.webm",
        "start": 4.0,
        # Moving water is nearly incompressible; CRF 18 cost 4.8 MB a file.
        "crf": 24,
        "captions": [
            (0.4, 2.6, "Listen to the water over the stones."),
            (3.2, 5.6, "It never stops moving."),
        ],
    },
    "raindrops": {
        "title": "File:Raindrops against the window in the night city, Las Palmas.webm",
        "start": 3.0,
        "captions": [
            (0.4, 2.6, "It rained all night in the harbor town."),
            (3.2, 5.6, "Nobody went outside."),
        ],
    },
    "klosterneuburg": {
        "title": "File:Klosterneuburg-Korneuburg-Timelapse.webm",
        "start": 2.0,
        "captions": [
            (0.4, 2.6, "The clouds roll in over the river."),
            (3.2, 5.6, "By evening the town lights come on."),
        ],
    },
    "bigcity": {
        "title": "File:Big City Life.webm",
        "start": 1.0,
        "captions": [
            (0.4, 2.6, "The city wakes up before sunrise."),
            (3.2, 5.6, "Traffic builds by seven."),
        ],
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _drawtext(text: str, start: float, end: float) -> str:
    safe = text.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
    return (
        f"drawtext=fontfile='{FONT}':text='{safe}':fontsize=24:"
        "fontcolor=white:borderw=2:bordercolor=black:"
        "x=(w-text_w)/2:y=h-text_h-28:"
        f"enable='between(t,{start:g},{end:g})'"
    )


def _encode(src: Path, start: float, captions, clean_out: Path,
            burned_out: Path, crf: int = 18):
    # setparams relabels the scaled frames so the encoder does not insert a
    # second colour conversion (see the FFmpeg 9 note in the repo notes).
    base = (
        f"scale={WIDTH}:{HEIGHT}:flags=lanczos,"
        "setparams=colorspace=bt709:color_primaries=bt709:"
        "color_trc=bt709:range=tv,format=yuv420p"
    )
    burned = ",".join(_drawtext(t, s, e) for s, e, t in captions)
    graph = f"[0:v]{base},split=2[clean][b];[b]{burned}[burned]"
    common = ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
              "-pix_fmt", "yuv420p", "-colorspace", "bt709",
              "-color_primaries", "bt709", "-color_trc", "bt709",
              "-color_range", "tv", "-threads", "1", "-an"]
    run_process(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-ss", f"{start:g}", "-t", f"{SECONDS:g}", "-i", str(src),
         "-filter_complex", graph,
         "-map", "[clean]", *common, str(clean_out),
         "-map", "[burned]", *common, str(burned_out)],
        check=True, timeout=600,
    )


def _frames(path: Path) -> np.ndarray:
    raw = run_process(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        check=True, capture_output=True, timeout=600,
        max_output_bytes=512 * 1024 * 1024,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH)


def _caption_spans(clean: Path, burned: Path, captions, fps: float):
    """Measure each caption's rectangle from where the two encodes differ."""
    a = _frames(clean).astype(np.int16)
    b = _frames(burned).astype(np.int16)
    # The two encodes also differ wherever the footage moves hard (water,
    # rain), so only the caption band is searched and a pixel must differ in
    # most frames of the span: burned text holds still, encoder noise does not.
    band_top = HEIGHT - 90
    spans = []
    for start, end, _text in captions:
        lo, hi = int(round(start * fps)), int(round(end * fps))
        changed = np.abs(a[lo:hi, band_top:] - b[lo:hi, band_top:]) > 40
        persistent = changed.mean(axis=0) > 0.6
        ys, xs = np.nonzero(persistent)
        ys = ys + band_top
        pad = 6
        rect = [max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                min(WIDTH, int(xs.max()) + 1 + pad),
                min(HEIGHT, int(ys.max()) + 1 + pad)]
        spans.append({"rect": rect, "start": start, "end": end})
    return spans


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--out-dir", default=str(CLIPS_DIR))
    args = parser.parse_args(argv)
    source_dir, out_dir = Path(args.source_dir), Path(args.out_dir)
    report = {}
    for name, spec in SOURCES.items():
        matches = sorted(source_dir.glob(f"{name}.*"))
        if not matches:
            raise SystemExit(f"missing source for {name} in {source_dir}")
        src = matches[0]
        clean_out = out_dir / f"real_{name}_clean.mkv"
        burned_out = out_dir / f"real_{name}.mkv"
        _encode(src, spec["start"], spec["captions"], clean_out, burned_out,
                crf=int(spec.get("crf", 18)))
        fps_text = run_process(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0",
             str(clean_out)], check=True, capture_output=True, text=True,
            timeout=60,
        ).stdout.strip()
        num, den = (int(x) for x in fps_text.split("/"))
        report[name] = {
            "source_sha256": _sha256(src),
            "clean": {"file": clean_out.name, "sha256": _sha256(clean_out),
                      "bytes": clean_out.stat().st_size},
            "burned": {"file": burned_out.name, "sha256": _sha256(burned_out),
                       "bytes": burned_out.stat().st_size},
            "fps": num / den,
            "excerpt": {"start": spec["start"], "seconds": SECONDS},
            "x264_crf": int(spec.get("crf", 18)),
            "captions": [t for _s, _e, t in spec["captions"]],
            "subtitle_region_spans": _caption_spans(
                clean_out, burned_out, spec["captions"], num / den),
        }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
