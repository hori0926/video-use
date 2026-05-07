"""Detect silence intervals in a source video via ffmpeg silencedetect.

ASR systems (e.g. ElevenLabs Scribe) often emit word.start / word.end
timestamps that absorb short silences within and around words: trailing
silence inside long-vowel words, onset delay before the audible attack,
and brief inter-phrase gaps below the model's smoothing threshold.

This helper exposes those silences directly from the audio waveform via
ffmpeg silencedetect, so the editor can make sub-100ms cut decisions
that transcript-derived silence (word-timestamp gaps) cannot resolve.

Complements `pack_transcripts.py` and `timeline_view.py.find_silences()`,
which derive silence from word-timestamp gaps; this helper reads the
audio waveform itself.

Output: <edit_dir>/silences/<video_stem>.json
Cached: skips work if the output file already exists.

Usage:
    python helpers/silence_detect.py <video_path> --edit-dir <dir>
    python helpers/silence_detect.py <video_path> --threshold-db -35 --min-duration 0.05
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


SILENCE_LINE_RE = re.compile(
    r"silence_(start|end): ([\d.]+)(?: \| silence_duration: ([\d.]+))?"
)


def run_silencedetect(
    video_path: Path,
    threshold_db: float,
    min_dur_s: float,
) -> list[dict]:
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(video_path),
        "-af", f"silencedetect=noise={threshold_db}dB:duration={min_dur_s}",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)

    silences: list[dict] = []
    cur_start: float | None = None
    for line in proc.stderr.splitlines():
        m = SILENCE_LINE_RE.search(line)
        if not m:
            continue
        kind, value, duration = m.group(1), float(m.group(2)), m.group(3)
        if kind == "start":
            cur_start = value
        elif kind == "end" and cur_start is not None:
            silences.append({
                "start": round(cur_start, 3),
                "end": round(value, 3),
                "duration": round(float(duration) if duration else value - cur_start, 3),
            })
            cur_start = None
    return silences


def detect_one(
    video: Path,
    edit_dir: Path,
    threshold_db: float = -30.0,
    min_dur_s: float = 0.04,
    verbose: bool = True,
) -> Path:
    out_dir = edit_dir / "silences"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video.stem}.json"

    if out_path.exists():
        if verbose:
            print(f"cached: {out_path.name}")
        return out_path

    if verbose:
        print(f"  silencedetect on {video.name} (threshold={threshold_db}dB, min={min_dur_s}s)", flush=True)

    silences = run_silencedetect(video, threshold_db, min_dur_s)

    payload = {
        "source": video.stem,
        "threshold_db": threshold_db,
        "min_dur_s": min_dur_s,
        "silences": silences,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    if verbose:
        print(f"  saved: {out_path.name} ({len(silences)} intervals)")

    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Detect silence intervals via ffmpeg silencedetect")
    ap.add_argument("video", type=Path, help="Path to video file")
    ap.add_argument("--edit-dir", type=Path, default=None,
                    help="Edit output directory (default: <video_parent>/edit)")
    ap.add_argument("--threshold-db", type=float, default=-30.0,
                    help="Silence threshold in dB (default: -30)")
    ap.add_argument("--min-duration", type=float, default=0.04,
                    help="Minimum silence duration in seconds (default: 0.04)")
    args = ap.parse_args()

    video = args.video.resolve()
    if not video.exists():
        sys.exit(f"video not found: {video}")

    edit_dir = (args.edit_dir or (video.parent / "edit")).resolve()
    detect_one(
        video=video,
        edit_dir=edit_dir,
        threshold_db=args.threshold_db,
        min_dur_s=args.min_duration,
    )


if __name__ == "__main__":
    main()
