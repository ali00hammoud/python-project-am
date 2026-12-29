# Project 1: Specialised Models Pipeline

Programming Languages for Data Science course project, Lebanese University (2026-2027).

Pipeline:
Apify scraping -> CAMeLBERT (Arabic sentiment + per-comment NER) -> YOLOv8 (objects + color/size/position attributes) -> Whisper speech transcription (Arabic audio from public Facebook videos/reels).

## Setup

Requires Python >= 3.11 and **ffmpeg**.

### ffmpeg

`ffmpeg` and `ffprobe` must be on your PATH. They are used to convert audio to 16 kHz mono WAV and to read audio duration.

Windows (winget):

```powershell
winget install Gyan.FFmpeg
ffmpeg -version
ffprobe -version
```

Linux: `sudo apt install ffmpeg`. macOS: `brew install ffmpeg`.

### Python packages and token

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
copy .env.example .env        # then add your real APIFY_TOKEN in .env
```

Never commit `.env`. It is ignored by git. `.env.example` has no real token.

## Run

1. Open `main.py`.
2. Paste your public Facebook post URL(s) in `URLS`.
3. Paste public Arabic Facebook video/reel links (30 s to 5 min) in `VIDEO_URLS`.
4. Run `python main.py` (or click Run in VS Code).

`SCRAPE_NEW_DATA = False` re-analyzes existing files in `data/` without using Apify credits. Set `SCRAPE_NEW_DATA = True` to scrape comments, images, and audio again. Set `DOWNLOAD_AUDIO = False` to keep existing audio files.

## Pipeline steps and outputs

1. **Comments** (`DataScraper.scrape`): Apify `apify/facebook-comments-scraper`.
   - Saves `data/comments_raw.csv` and `data/comments.csv`.
   - `post_id` comes from the post URL field Apify returns (`facebookUrl` / `postUrl` / `inputUrl`) because the actor has no `postId`.
2. **Speech** (`SpeechTranscriber`): Apify video actor gets audio links, downloads audio into `data/audio/`, converts it to 16 kHz mono WAV, and transcribes it with `openai-whisper` (model size `small`, `language="ar"`).
   - Outputs: `outputs/transcripts/<track_id>.txt` and `outputs/transcripts.csv` with columns `track_id, duration_s, detected_language, model_size, processing_time_s`.
   - Only tracks between 30 s and 300 s are transcribed.
3. **Arabic text** (`ArabicTextAnalyzer`): CAMeLBERT sentiment and NER with `aggregation_strategy="first"`.
   - Outputs: `outputs/text_results.csv` (entities stored as a JSON list) and `outputs/sentiment_distribution.png`.
4. **Top entities** (`TopEntitiesExtractor`): the 10 most frequent entities per type (PERS, LOC, ORG, and other types found).
   - Output: `outputs/top_entities.json`.
5. **Images** (`DataScraper.scrape_media` + `ImageObjectDetector`): Apify `apify/facebook-posts-scraper` downloads candidate images. YOLO checks each image and keeps only images with at least 3 distinct objects. Other images are rejected and replaced. The 3 most confident different objects per image are saved with color, size, and position.
   - Outputs: `data/images/`, `outputs/image_objects.json`, `outputs/annotated/`.
6. **Model versions**: `outputs/model_versions.json` records library and model versions, plus the fixed random seed.

## Inputs

- `data/comments.csv` - cleaned comments with `raw_text` and `text` columns.
- `data/audio/` - audio tracks (`.m4a`, `.wav`, `.mp3`, ...).
- `data/images/` - `.jpg` / `.jpeg` / `.png` / `.webp` images.

## Note on AI assistants

We used AI assistants (Freebuff coding agent) to help write and fix parts of this code. We ran the pipeline and checked the outputs ourselves.
