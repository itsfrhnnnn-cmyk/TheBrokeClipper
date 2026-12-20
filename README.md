# TheBrokeClipper

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/downloads/)
[![FFmpeg QSV](https://img.shields.io/badge/FFmpeg-h264__qsv-0078D4.svg)](https://ffmpeg.org/)
[![Zero GPU Required](https://img.shields.io/badge/GPU-Zero%20Dedicated%20GPU%20Required-2EA44F.svg)](#hardware--storage-optimization-notes)

**Eliminate $30+/month SaaS clipping caps and cloud upload queues by running a fully automated vertical video factory on your own laptop. TheBrokeClipper pairs local `int8` CPU transcription, Gemini 2.5 Flash hook detection, and Intel Quick Sync (`h264_qsv`) hardware encoding to produce 100+ retention-ready `1080x1920` Shorts and Reels per day with zero dedicated GPU.**

---

## Why This Beats Cloud Clippers

| Feature | Paid SaaS Clippers | TheBrokeClipper |
| :--- | :--- | :--- |
| **Cost** | $30–$99/month | **$0 software cost** (local Whisper + Gemini API) |
| **Monthly Clip Limits** | Capped by upload minutes & credits | **Unlimited** (engineered for 100+ clips/day) |
| **GPU Requirement** | Cloud GPU instances | **None** — runs on integrated Intel UHD graphics (`h264_qsv`) |
| **Storage Safety** | Manual downloads / cloud bloat | **Auto-deletes raw VODs** in `./temp_raw` after every video |
| **Crash Recovery** | Restart failed jobs manually | **Resumable queue** via `./logs/completed_urls.txt` |

---

## System Architecture

`pipeline.py` executes a strict 4-stage sequential pipeline—processing **one URL at a time** and purging raw media in a `finally` block before touching the next video:

```text
  urls.txt (1 URL at a time, skips ./logs/completed_urls.txt)
     │
     ▼
  [1. Ingest] ──► yt-dlp (max 1080p MP4) + FFmpeg (16kHz mono 24k MP3 -> f32le PCM)
     │
     ▼
  [2. Local Transcribe] ──► faster-whisper ("base", cpu, int8, vad_filter=True)
     │                        └─► exact word-level {word, start, end} timestamps
     ▼
  [3. Hook Detection] ──► gemini-2.5-flash (JSON mode, 2,400s sliding windows)
     │                      └─► 15–18 clips/hr (28–55s), zero dead air, deduplicated
     ▼
  [4. Render & Cleanup] ──► pysubs2 (3-word-pop .ass) + FFmpeg (1080x1920 crop)
                              ├─► Primary:  h264_qsv (-global_quality 23, 128k AAC)
                              ├─► Fallback: libx264 (-preset veryfast -crf 23)
                              └─► finally:  os.remove(./temp_raw/*) ──► ready_to_post/
```

---

## Quickstart (Under 3 Minutes)

**Prerequisites:** Python `3.10+` and `ffmpeg` / `ffprobe` installed (on Windows: `winget install Gyan.FFmpeg`).

```bash
# 1. Clone the repository and install Python dependencies
git clone https://github.com/itsfrhnnnn-cmyk/TheBrokeClipper.git
cd TheBrokeClipper
pip install -r requirements.txt

# 2. Configure your Gemini API key (https://aistudio.google.com/apikey)
cp .env.example .env
# Open .env and set: GEMINI_API_KEY=your_key_here

# 3. Add YouTube URLs to urls.txt (one per line) and run a 5-minute dry test
python pipeline.py --test
```

### CLI Modes

| Command | Behavior |
| :--- | :--- |
| `python pipeline.py --test` | Downloads only the first 5 minutes (`*0:00-5:00`) of the first URL in `urls.txt` and renders **2 sample clips** to verify speed, `h264_qsv` encoding, and caption sync. |
| `python pipeline.py --batch` | Processes all pending URLs in `urls.txt` sequentially, appending each finished URL to `logs/completed_urls.txt` so interrupted runs resume cleanly without duplicates. |
| `python pipeline.py --test --url <URL>` | Overrides `urls.txt` to test a single URL directly. |
| `python pipeline.py --batch --urls-file <PATH>` | Uses a custom URL queue file instead of `./urls.txt`. |

---

## Hardware & Storage Optimization Notes

- **Zero-GPU Hardware Encoding (`h264_qsv`):** At startup, `pipeline.py` queries `ffmpeg -hide_banner -encoders` for `h264_qsv`. When available (standard on 12th Gen+ Intel Core i5 laptops with Intel UHD graphics), video rendering runs on the dedicated Quick Sync media engine (`-c:v h264_qsv -global_quality 23`), keeping CPU cores cool and free for `faster-whisper` (`int8`) inference. If QSV encounters a driver error on any individual clip, `render_clip()` automatically deletes the partial file and retries with `-c:v libx264 -preset veryfast -crf 23`.
- **Bounded ~3 GB Peak Disk Usage:** Long podcasts and 1080p VODs can quickly fill a 64 GB–256 GB laptop SSD. By processing one URL at a time and wrapping download, transcription, and rendering in a `try ... finally` block that runs `os.remove()` on `./temp_raw/<uid>*`, raw source MP4s and MP3s are deleted immediately after clips land in `./ready_to_post/`. Even during 100-clip batch runs, temporary raw storage never accumulates beyond a single source video (~3 GB).

---

## License

[MIT](LICENSE)
