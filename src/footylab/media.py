"""ffmpeg access: finding the binary, probing a video file, running a command.

footylab runs ffmpeg as a separate program and never links it. It uses, in order: $AFLCV_FFMPEG, an
`ffmpeg` on PATH, or the binary from the optional imageio-ffmpeg package (`pip install footylab[video]`).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from footylab.warehouse import MissingDataError

FONT_CANDIDATES = [
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]


def find_ffmpeg() -> str:
    if os.environ.get("AFLCV_FFMPEG"):
        return os.environ["AFLCV_FFMPEG"]
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg
    except ImportError:
        raise MissingDataError(
            "ffmpeg not found. Install it on PATH, set $AFLCV_FFMPEG, or `pip install footylab[video]`."
        ) from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def find_label_font() -> str | None:
    """A bold sans font file for on-video labels, or None (labels are then skipped)."""
    if os.environ.get("AFLCV_FONT"):
        return os.environ["AFLCV_FONT"]
    return next((path for path in FONT_CANDIDATES if Path(path).exists()), None)


@dataclass(frozen=True)
class VideoInfo:
    duration_s: float
    width: int
    height: int
    fps: float
    has_audio: bool


def parse_ffmpeg_info(stderr: str) -> VideoInfo:
    """Read duration, size, frame rate and audio presence from `ffmpeg -i` output."""
    duration = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    video = re.search(r"Stream #\S+.*Video: .*?(\d{2,5})x(\d{2,5}).*?(\d+(?:\.\d+)?) fps", stderr)
    if not duration or not video:
        raise ValueError("ffmpeg output has no duration or video stream")
    hours, minutes, seconds = duration.groups()
    return VideoInfo(
        duration_s=int(hours) * 3600 + int(minutes) * 60 + float(seconds),
        width=int(video.group(1)),
        height=int(video.group(2)),
        fps=float(video.group(3)),
        has_audio=re.search(r"Stream #\S+.*Audio: ", stderr) is not None,
    )


def probe(path: Path) -> VideoInfo:
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    # `ffmpeg -i` with no output exits 1 by design; the stream description is on stderr.
    completed = subprocess.run(
        [find_ffmpeg(), "-hide_banner", "-i", str(path)], check=False, capture_output=True, text=True
    )
    return parse_ffmpeg_info(completed.stderr)


def run_ffmpeg(arguments: list[str]) -> None:
    """Run ffmpeg quietly; raise RuntimeError with its last lines of output on failure."""
    command = [find_ffmpeg(), "-hide_banner", "-v", "error", "-y", *arguments]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        tail = "\n".join(completed.stderr.strip().splitlines()[-5:])
        raise RuntimeError(f"ffmpeg failed ({completed.returncode}): {tail}")


def escape_drawtext(text: str) -> str:
    """Escape text for ffmpeg's drawtext filter inside a filtergraph."""
    for character in ("\\", ":", "'", "%", ","):
        text = text.replace(character, "\\" + character)
    return text
