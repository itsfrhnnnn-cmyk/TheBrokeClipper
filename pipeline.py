#!/usr/bin/env python3
"""
Fault-tolerant, storage-safe automated vertical video clipping pipeline.

Processes one video URL at a time from urls.txt:
1. Downloads max 1080p MP4 via yt-dlp into ./temp_raw
2. Extracts lightweight 16kHz mono MP3
3. Transcribes locally with word-level timestamps via faster-whisper (base, int8, CPU, VAD)
4. Extracts viral 28-55s hooks via Google Gemini (gemini-2.5-flash, JSON mode)
5. Generates 3-word-pop .ass subtitles via pysubs2 into ./subs
6. Renders 1080x1920 9:16 clips into ./ready_to_post using h264_qsv (with libx264 fallback)
7. Deletes raw files in ./temp_raw before moving to the next URL
"""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pysubs2
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
TEMP_RAW_DIR = BASE_DIR / "temp_raw"
READY_DIR = BASE_DIR / "ready_to_post"
SUBS_DIR = BASE_DIR / "subs"
LOGS_DIR = BASE_DIR / "logs"
COMPLETED_URLS_FILE = LOGS_DIR / "completed_urls.txt"
DEFAULT_URLS_FILE = BASE_DIR / "urls.txt"
ENV_FILE = BASE_DIR / ".env"

WHISPER_MODEL_SIZE = "base"
GEMINI_MODEL = "gemini-2.5-flash"

MIN_CLIP_SEC = 28.0
MAX_CLIP_SEC = 55.0
TEST_CLIP_COUNT = 2


@dataclass
class WordToken:
    word: str
    start: float
    end: float


@dataclass
class ClipSpec:
    start: float
    end: float
    title: str
    hook_reason: str = ""


def setup_logging() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("clipper")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(LOGS_DIR / "pipeline.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def ensure_directories() -> None:
    for d in (TEMP_RAW_DIR, READY_DIR, SUBS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_env_file() -> None:
    """Load key=value pairs from .env if present."""
    if ENV_FILE.exists():
        load_dotenv(dotenv_path=ENV_FILE, override=False)


def find_binary(name: str) -> str:
    """Locate ffmpeg/ffprobe in PATH or common Windows WinGet install locations."""
    found = shutil.which(name)
    if found:
        return found

    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            Path(local_app) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe",
            Path("C:/ffmpeg/bin") / f"{name}.exe",
        ]
        winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.exists():
            for exe in winget_pkgs.glob(f"*FFmpeg*/**/bin/{name}.exe"):
                candidates.append(exe)
        for c in candidates:
            if c.exists():
                return str(c)

    raise FileNotFoundError(
        f"'{name}' not found in PATH. Install FFmpeg (e.g. `winget install Gyan.FFmpeg`) and restart your shell."
    )


def run_cmd(cmd: List[str], logger: logging.Logger, check: bool = True) -> subprocess.CompletedProcess:
    logger.debug("Running: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return proc


def check_qsv_support(ffmpeg_bin: str, logger: logging.Logger) -> bool:
    try:
        proc = run_cmd([ffmpeg_bin, "-hide_banner", "-encoders"], logger, check=True)
        supported = "h264_qsv" in proc.stdout
        logger.info("Hardware encoder h264_qsv available: %s", supported)
        return supported
    except Exception as exc:
        logger.warning("Could not query ffmpeg encoders: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Queue Management
# ---------------------------------------------------------------------------
def load_urls(urls_file: Path) -> List[str]:
    if not urls_file.exists():
        return []
    urls: List[str] = []
    for line in urls_file.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if cleaned and not cleaned.startswith("#"):
            urls.append(cleaned)
    return urls


def load_completed_urls() -> set:
    if not COMPLETED_URLS_FILE.exists():
        return set()
    return {
        line.strip()
        for line in COMPLETED_URLS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def mark_url_completed(url: str) -> None:
    with COMPLETED_URLS_FILE.open("a", encoding="utf-8") as f:
        f.write(url + "\n")


def safe_slug(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return slug[:max_len] or "clip"


def url_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]


# ---------------------------------------------------------------------------
# Stage 1: Download & Audio Extraction
# ---------------------------------------------------------------------------
def download_video(url: str, uid: str, ffmpeg_bin: str, test_mode: bool, logger: logging.Logger) -> Path:
    out_template = str(TEMP_RAW_DIR / f"{uid}.%(ext)s")
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--ffmpeg-location",
        str(Path(ffmpeg_bin).parent),
        "-f",
        "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best[height<=1080]",
        "--merge-output-format",
        "mp4",
        "-o",
        out_template,
    ]
    if test_mode:
        cmd.extend(["--download-sections", "*0:00-5:00"])
    cmd.append(url)

    logger.info("Downloading video (%s): %s", "first 5m test" if test_mode else "full max 1080p", url)
    run_cmd(cmd, logger, check=True)

    mp4_path = TEMP_RAW_DIR / f"{uid}.mp4"
    if mp4_path.exists():
        return mp4_path

    candidates = sorted(TEMP_RAW_DIR.glob(f"{uid}.*"))
    if not candidates:
        raise FileNotFoundError(f"yt-dlp did not produce an output file for {url}")
    return candidates[0]


def extract_audio(ffmpeg_bin: str, video_path: Path, uid: str, logger: logging.Logger) -> Path:
    """Extract lightweight 16kHz mono 24k MP3 for local faster-whisper."""
    audio_path = TEMP_RAW_DIR / f"{uid}.mp3"
    logger.info("Extracting lightweight 16kHz mono MP3...")
    run_cmd(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "24k",
            str(audio_path),
        ],
        logger,
        check=True,
    )
    logger.info("Extracted audio size: %.2f MB", audio_path.stat().st_size / (1024 * 1024))
    return audio_path


# ---------------------------------------------------------------------------
# Stage 2: Local faster-whisper Transcription
# ---------------------------------------------------------------------------
def load_audio_f32(ffmpeg_bin: str, audio_path: Path, logger: logging.Logger) -> np.ndarray:
    """Decode audio file to 16kHz mono float32 PCM via ffmpeg (avoids PyAV version issues)."""
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-acodec",
        "pcm_f32le",
        "-ar",
        "16000",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[-1000:]
        raise RuntimeError(f"ffmpeg audio decode failed ({proc.returncode}): {err}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def transcribe_local(
    whisper_model: WhisperModel, ffmpeg_bin: str, audio_path: Path, logger: logging.Logger
) -> List[WordToken]:
    logger.info("Transcribing locally with faster-whisper (%s, int8, vad_filter=True)...", WHISPER_MODEL_SIZE)
    t0 = time.time()
    audio_f32 = load_audio_f32(ffmpeg_bin, audio_path, logger)
    segments, info = whisper_model.transcribe(
        audio_f32,
        word_timestamps=True,
        vad_filter=True,
    )
    logger.info("Detected language: %s (prob=%.2f)", info.language, info.language_probability)

    all_words: List[WordToken] = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            text = w.word.strip()
            if not text:
                continue
            start = float(w.start)
            end = max(start + 0.05, float(w.end))
            all_words.append(WordToken(word=text, start=start, end=end))

    all_words.sort(key=lambda x: x.start)
    logger.info("Local transcription complete in %.1fs (%d words).", time.time() - t0, len(all_words))
    return all_words


# ---------------------------------------------------------------------------
# Stage 3: Gemini 2.5 Flash Viral Hook Extraction
# ---------------------------------------------------------------------------
def build_transcript_windows(
    words: List[WordToken], window_sec: float = 2400.0, overlap_sec: float = 60.0
) -> List[str]:
    if not words:
        return []
    total_end = words[-1].end
    windows: List[str] = []
    win_start = words[0].start

    while win_start < total_end:
        win_end = win_start + window_sec
        chunk_words = [w for w in words if win_start <= w.start <= win_end]
        if chunk_words:
            lines: List[str] = []
            cur_line: List[str] = []
            line_start = chunk_words[0].start
            for w in chunk_words:
                if w.start - line_start >= 10.0 and cur_line:
                    lines.append(f"[{line_start:.1f}s] " + " ".join(cur_line))
                    cur_line = []
                    line_start = w.start
                cur_line.append(w.word)
            if cur_line:
                lines.append(f"[{line_start:.1f}s] " + " ".join(cur_line))
            windows.append("\n".join(lines))

        if win_end >= total_end:
            break
        win_start = win_end - overlap_sec

    return windows


def extract_clips_from_window(
    client: genai.Client, window_text: str, target_count: int, logger: logging.Logger
) -> List[ClipSpec]:
    prompt = (
        "You are an expert viral short-form video editor for YouTube Shorts and Instagram Reels.\n"
        "Given the timestamped transcript below, extract standalone high-retention clips.\n"
        "Strict rules:\n"
        f"- Extract up to {target_count} clips from this segment.\n"
        f"- Each clip MUST be between {int(MIN_CLIP_SEC)} and {int(MAX_CLIP_SEC)} seconds long.\n"
        "- Every clip MUST start on a strong hook, bold claim, surprising fact, or compelling question with ZERO dead air.\n"
        "- Each clip must feel complete and self-contained.\n"
        "- Do not overlap clips.\n"
        '- Return ONLY valid JSON with key "clips", where each item has: '
        '{"start": <float seconds>, "end": <float seconds>, "title": "<short 3-6 word title>", "hook_reason": "<1 sentence>"}.\n\n'
        f"Transcript:\n{window_text}"
    )

    resp = None
    for attempt in range(1, 4):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3,
                ),
            )
            break
        except Exception as exc:
            if attempt == 3:
                raise
            wait_s = 3 * attempt
            logger.warning("Gemini attempt %d failed (%s); retrying in %ds...", attempt, exc, wait_s)
            time.sleep(wait_s)

    raw_content = (resp.text if resp and resp.text else "{}").strip()
    parsed = json.loads(raw_content)
    items = parsed.get("clips", []) if isinstance(parsed, dict) else parsed

    clips: List[ClipSpec] = []
    for item in items:
        try:
            start = float(item["start"])
            end = float(item["end"])
            title = str(item.get("title", "viral_clip")).strip()
            reason = str(item.get("hook_reason", "")).strip()
            clips.append(ClipSpec(start=start, end=end, title=title, hook_reason=reason))
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug("Skipping malformed clip item %s: %s", item, exc)
    return clips


def snap_and_deduplicate_clips(
    raw_clips: List[ClipSpec], words: List[WordToken], max_clips: int, logger: logging.Logger
) -> List[ClipSpec]:
    if not words:
        return []
    media_end = words[-1].end
    valid: List[ClipSpec] = []

    for c in raw_clips:
        start = max(0.0, c.start)
        end = min(media_end, c.end)
        # Snap start to the first word at or after start (removes leading dead air)
        first_word = next((w for w in words if w.end > start and w.start <= end), None)
        if first_word:
            start = first_word.start
        dur = end - start
        if dur < MIN_CLIP_SEC:
            end = min(media_end, start + MIN_CLIP_SEC)
            dur = end - start
        elif dur > MAX_CLIP_SEC:
            end = start + MAX_CLIP_SEC
            dur = end - start

        if MIN_CLIP_SEC - 1.0 <= dur <= MAX_CLIP_SEC + 1.0:
            valid.append(ClipSpec(start=round(start, 2), end=round(end, 2), title=c.title, hook_reason=c.hook_reason))

    valid.sort(key=lambda x: x.start)
    deduped: List[ClipSpec] = []
    for c in valid:
        overlaps = False
        for kept in deduped:
            overlap = min(c.end, kept.end) - max(c.start, kept.start)
            if overlap > 5.0:
                overlaps = True
                break
        if not overlaps:
            deduped.append(c)
        if len(deduped) >= max_clips:
            break

    logger.info("Selected %d non-overlapping viral clips.", len(deduped))
    return deduped


def select_viral_clips(
    client: genai.Client, words: List[WordToken], test_mode: bool, logger: logging.Logger
) -> List[ClipSpec]:
    if not words:
        return []

    total_duration = words[-1].end
    if test_mode:
        target_total = TEST_CLIP_COUNT
    else:
        hours = max(total_duration / 3600.0, 0.1)
        target_total = max(2, min(40, round(hours * 16)))

    windows = build_transcript_windows(words)
    per_window = max(2, (target_total + len(windows) - 1) // max(1, len(windows)))

    raw_clips: List[ClipSpec] = []
    for idx, win_text in enumerate(windows, start=1):
        logger.info("Extracting viral hooks from window %d/%d via %s...", idx, len(windows), GEMINI_MODEL)
        raw_clips.extend(extract_clips_from_window(client, win_text, per_window, logger))

    clips = snap_and_deduplicate_clips(raw_clips, words, target_total, logger)

    if test_mode and len(clips) == 0 and total_duration >= MIN_CLIP_SEC:
        logger.warning("Gemini returned 0 valid clips; creating fallback sample clip from start of video.")
        clips.append(ClipSpec(start=words[0].start, end=min(total_duration, words[0].start + 35.0), title="sample_clip"))

    return clips


# ---------------------------------------------------------------------------
# Stage 4: Dynamic .ass Subtitles (3-word pop) & 9:16 Render
# ---------------------------------------------------------------------------
def generate_ass_subtitles(
    words: List[WordToken], clip: ClipSpec, ass_path: Path, logger: logging.Logger
) -> Path:
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = "1080"
    subs.info["PlayResY"] = "1920"
    subs.info["ScaledBorderAndShadow"] = "yes"

    style = pysubs2.SSAStyle(
        fontname="Arial",
        fontsize=74,
        primarycolor=pysubs2.Color(255, 255, 255, 0),  # White
        outlinecolor=pysubs2.Color(0, 0, 0, 0),        # Black outline
        backcolor=pysubs2.Color(0, 0, 0, 128),
        bold=True,
        outline=4.0,
        shadow=1.5,
        alignment=5,  # Middle-Center
        marginl=60,
        marginr=60,
        marginv=100,
    )
    subs.styles["Default"] = style

    clip_words = [w for w in words if w.end > clip.start and w.start < clip.end]
    group_size = 3
    for i in range(0, len(clip_words), group_size):
        group = clip_words[i : i + group_size]
        rel_start = max(0.0, group[0].start - clip.start)
        rel_end = max(rel_start + 0.15, min(clip.end - clip.start, group[-1].end - clip.start))
        if i + group_size < len(clip_words):
            next_start = max(0.0, clip_words[i + group_size].start - clip.start)
            if rel_end > next_start:
                rel_end = max(rel_start + 0.08, next_start)

        text = " ".join(w.word for w in group).upper()
        event = pysubs2.SSAEvent(
            start=int(rel_start * 1000),
            end=int(rel_end * 1000),
            text=text,
        )
        subs.events.append(event)

    subs.save(str(ass_path), encoding="utf-8")
    logger.debug("Saved subtitle file: %s (%d events)", ass_path.name, len(subs.events))
    return ass_path


def render_clip(
    ffmpeg_bin: str,
    video_path: Path,
    ass_path: Path,
    out_path: Path,
    clip: ClipSpec,
    use_qsv: bool,
    logger: logging.Logger,
) -> str:
    rel_ass = ass_path.relative_to(BASE_DIR).as_posix()
    vf = f"crop=ih*9/16:ih,scale=1080:1920,ass='{rel_ass}'"
    duration = clip.end - clip.start

    def build_cmd(vcodec_args: List[str]) -> List[str]:
        return [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{clip.start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(video_path),
            "-vf",
            vf,
            *vcodec_args,
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(out_path),
        ]

    if use_qsv:
        try:
            run_cmd(build_cmd(["-c:v", "h264_qsv", "-global_quality", "23"]), logger, check=True)
            return "h264_qsv"
        except Exception as exc:
            logger.warning("h264_qsv failed for %s (%s); falling back to libx264...", out_path.name, exc)
            if out_path.exists():
                out_path.unlink(missing_ok=True)

    run_cmd(build_cmd(["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]), logger, check=True)
    return "libx264"


# ---------------------------------------------------------------------------
# Cleanup & Orchestration
# ---------------------------------------------------------------------------
def cleanup_temp_raw(uid: str, logger: logging.Logger) -> None:
    for f in TEMP_RAW_DIR.glob(f"{uid}*"):
        try:
            os.remove(f)
            logger.info("Deleted raw temp file: %s", f.name)
        except OSError as exc:
            logger.warning("Failed to delete %s: %s", f, exc)


def process_single_url(
    url: str,
    whisper_model: WhisperModel,
    gemini_client: genai.Client,
    ffmpeg_bin: str,
    use_qsv: bool,
    test_mode: bool,
    logger: logging.Logger,
) -> List[Path]:
    uid = url_id(url)
    rendered_paths: List[Path] = []
    try:
        video_path = download_video(url, uid, ffmpeg_bin, test_mode, logger)
        audio_path = extract_audio(ffmpeg_bin, video_path, uid, logger)
        words = transcribe_local(whisper_model, ffmpeg_bin, audio_path, logger)
        clips = select_viral_clips(gemini_client, words, test_mode, logger)

        for idx, clip in enumerate(clips, start=1):
            slug = safe_slug(clip.title)
            stem = f"{uid}_{idx:02d}_{slug}"
            ass_path = SUBS_DIR / f"{stem}.ass"
            out_path = READY_DIR / f"{stem}.mp4"

            generate_ass_subtitles(words, clip, ass_path, logger)
            encoder_used = render_clip(ffmpeg_bin, video_path, ass_path, out_path, clip, use_qsv, logger)
            logger.info(
                "Rendered %s (%.1fs -> %.1fs, encoder=%s)",
                out_path.name,
                clip.start,
                clip.end,
                encoder_used,
            )
            rendered_paths.append(out_path)

        return rendered_paths
    finally:
        cleanup_temp_raw(uid, logger)


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated 9:16 vertical video clipping pipeline")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="Process first 5 min of first URL and render 2 sample clips")
    mode.add_argument("--batch", action="store_true", help="Process all pending URLs in urls.txt sequentially")
    parser.add_argument("--urls-file", type=Path, default=DEFAULT_URLS_FILE, help="Path to urls.txt")
    parser.add_argument("--url", type=str, default=None, help="Optional single URL override")
    args = parser.parse_args()

    ensure_directories()
    load_env_file()
    logger = setup_logging()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        logger.error("GEMINI_API_KEY is missing. Set it in your environment or .env file.")
        return 1

    try:
        ffmpeg_bin = find_binary("ffmpeg")
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    use_qsv = check_qsv_support(ffmpeg_bin, logger)
    gemini_client = genai.Client(api_key=api_key)

    if args.url:
        urls = [args.url.strip()]
    else:
        urls = load_urls(args.urls_file)

    if not urls:
        logger.error("No URLs found in %s. Add at least one URL or pass --url.", args.urls_file)
        return 1

    logger.info("Loading local faster-whisper model (%s, cpu, int8)...", WHISPER_MODEL_SIZE)
    whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

    if args.test:
        target_url = urls[0]
        logger.info("=== RUNNING IN --test MODE (first 5 min, 2 clips) ===")
        rendered = process_single_url(
            target_url, whisper_model, gemini_client, ffmpeg_bin, use_qsv, True, logger
        )
        logger.info("=== TEST COMPLETE: %d clip(s) saved to %s ===", len(rendered), READY_DIR)
        return 0

    completed = load_completed_urls()
    pending = [u for u in urls if u not in completed]
    logger.info("Batch queue: %d total URLs, %d already completed, %d pending.", len(urls), len(completed), len(pending))

    for idx, url in enumerate(pending, start=1):
        logger.info("=== [%d/%d] Processing %s ===", idx, len(pending), url)
        try:
            rendered = process_single_url(
                url, whisper_model, gemini_client, ffmpeg_bin, use_qsv, False, logger
            )
            mark_url_completed(url)
            logger.info("Completed %s (%d clips rendered).", url, len(rendered))
        except Exception as exc:
            logger.exception("Failed processing %s: %s", url, exc)

    return 0


if __name__ == "__main__":
    sys.exit(main())
