"""FFmpeg helpers: probe, 16 kHz mono extraction, fixed-length chunks (same layout as the Colab notebook)."""
import json
import math
import shutil
import subprocess
from pathlib import Path

from app.config import settings
from app.pipeline import PipelineError

AUDIO_SR = 16000


def ffmpeg_bin() -> str:
    return shutil.which(settings.FFMPEG_BIN) or settings.FFMPEG_BIN


def ffprobe_bin() -> str:
    return shutil.which(settings.FFPROBE_BIN) or settings.FFPROBE_BIN


def ffmpeg_available() -> bool:
    return bool(shutil.which(settings.FFMPEG_BIN)) and bool(shutil.which(settings.FFPROBE_BIN))


def _run(cmd: list[str], timeout: int = 3600) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True,
                              encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise PipelineError(f"{Path(cmd[0]).name} was not found. Install FFmpeg and add it to PATH "
                            "(or set FFMPEG_BIN / FFPROBE_BIN in .env).") from None
    except subprocess.TimeoutExpired:
        raise PipelineError(f"{Path(cmd[0]).name} took too long.") from None
    except subprocess.CalledProcessError as exc:
        tail = (exc.stderr or "").strip().splitlines()[-1:] or [""]
        raise PipelineError(f"{Path(cmd[0]).name} failed: {tail[0][:200]}") from None


def probe(path: Path) -> dict:
    """Duration, whether there is an audio / a video stream, fps and size."""
    out = _run([ffprobe_bin(), "-v", "error", "-show_entries",
                "format=duration:stream=codec_type,avg_frame_rate,width,height", "-of", "json", str(path)],
               timeout=120).stdout
    try:
        data = json.loads(out or "{}")
    except ValueError:
        raise PipelineError("ffprobe returned something unreadable.") from None
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    try:
        duration = float((data.get("format") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    fps = 0.0
    if video and video.get("avg_frame_rate") and "/" in video["avg_frame_rate"]:
        num, den = video["avg_frame_rate"].split("/", 1)
        try:
            fps = float(num) / float(den) if float(den) else 0.0
        except ValueError:
            fps = 0.0
    return {"duration": duration, "has_audio": any(s.get("codec_type") == "audio" for s in streams),
            "has_video": video is not None, "fps": round(fps, 2),
            "width": int(video.get("width") or 0) if video else 0,
            "height": int(video.get("height") or 0) if video else 0}


def extract_audio(src: Path, wav: Path) -> None:
    wav.parent.mkdir(parents=True, exist_ok=True)
    _run([ffmpeg_bin(), "-y", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1",
          "-ar", str(AUDIO_SR), "-c:a", "pcm_s16le", str(wav)])


def chunk_plan(duration: float, chunk_sec: int) -> list[tuple[int, int, int]]:
    """[(idx, start_s, end_s)] covering the whole duration (notebook: ceil(duration) / CHUNK_SEC)."""
    total = math.ceil(max(0.0, duration))
    plan = []
    for i in range(math.ceil(total / chunk_sec) if total else 0):
        start = i * chunk_sec
        end = min(start + chunk_sec, total)
        if end > start:
            plan.append((i, start, end))
    return plan


def chunk_name(lecture_key: str, idx: int, start: int, end: int) -> str:
    return f"{lecture_key}_chunk_{idx + 1:04d}_{start:06d}-{end:06d}.wav"


def cut_chunk(wav: Path, dst: Path, start: float, end: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run([ffmpeg_bin(), "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
          "-i", str(wav), "-c", "copy", str(dst)], timeout=300)


def to_wav(src: Path, dst: Path) -> float:
    """Any audio/video blob (e.g. a browser webm chunk) -> 16 kHz mono wav. Returns its duration."""
    extract_audio(src, dst)
    try:
        return probe(dst)["duration"]
    except PipelineError:
        return 0.0


def concat_to_webm(parts: list[Path], dst: Path) -> None:
    """Join live audio parts into one playable audio-only .webm (Opus) for the library."""
    if not parts:
        raise PipelineError("No audio was recorded.")
    listing = dst.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    base = [ffmpeg_bin(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-vn"]
    try:
        try:
            _run(base + ["-c:a", "libopus", "-b:a", "48k", str(dst)])
        except PipelineError:   # FFmpeg build without libopus: use its built-in Opus encoder
            _run(base + ["-c:a", "opus", "-strict", "-2", "-ar", "48000", "-b:a", "48k", str(dst)])
    finally:
        listing.unlink(missing_ok=True)
