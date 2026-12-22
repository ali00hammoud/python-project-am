# Project 1: Specialised Models Pipeline

Programming Languages for Data Science course project, Lebanese University (2026-2027).

Pipeline: Apify scraping -> AraBERT (sentiment + NER) -> YOLO (objects + 3 attributes) -> Whisper (speech-to-text).

## Setup

Requires Python >= 3.10 and `ffmpeg` on PATH (for audio conversion).

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows, use source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
cp .env.example .env          # then put your APIFY_TOKEN in .env
```

## Run

Run the parts whose input is present in `data/`:

```bash
python main.py
```

Scrape public comments first, then run the whole pipeline:

```bash
python main.py --scrape "https://www.facebook.com/POST_URL" --max-comments 600
```

Use `--skip-text`, `--skip-images` or `--skip-speech` to skip a part.

Inputs:

- `data/comments.csv` - columns `comment_id`, `text` (more columns are allowed).
- `data/images/` - `.jpg` / `.png` / `.webp` images.
- `data/audio/` - `.mp3` / `.wav` / `.m4a` / `.ogg` / `.mp4` tracks.

Outputs:

- `outputs/text_results.csv` - `comment_id, text, sentiment, sentiment_score, entities`.
- `outputs/sentiment_distribution.png`, `outputs/top_entities.json`.
- `outputs/image_objects.json`, annotated images in `outputs/annotated/`.
- `outputs/transcripts/<track_id>.txt`, `outputs/transcripts.csv`.

## Data cleaning

`DataScraper.scrape` saves `data/comments_raw.csv`, then cleans the comments with
`clean_comments`:

- usernames become `user_001`, `user_002`, ... (anonymised),
- empty, URL-only, emoji-only and duplicate comments are removed,
- Arabic text is normalised (alef, alef maqsura, ta marbuta, diacritics, spaces).

The original text is kept in the column `raw_text`.

## Files

| File | Content |
|------|---------|
| `main.py` | command-line entry point |
| `models.py` | `DataScraper`, `clean_comments`, `ArabicTextAnalyzer`, `DetectedObject`, `make_class`, `ImageObjectDetector`, `SpeechTranscriber` |
| `text_model.py` | small test of a sentiment pipeline (XLM-RoBERTa) |

## Models

| Task | Model | Source |
|------|-------|--------|
| Sentiment | `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment` | Hugging Face |
| NER | `CAMeL-Lab/bert-base-arabic-camelbert-mix-ner` | Hugging Face |
| Objects | `yolov8n.pt` | Ultralytics |
| Speech | Whisper `base`, language `ar` | OpenAI Whisper |

## Notes

- API keys stay in `.env` and are never committed.
- Random seed is fixed to 42.
- AI assistants were used to help structure and improve parts of the code (edit this section to match your team's use).
