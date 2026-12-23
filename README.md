
# Project 1: Specialised Models Pipeline

Programming Languages for Data Science course project, Lebanese University (2026-2027).

Pipeline: Apify scraping -> CAMeLBERT (Arabic sentiment + per-comment NER) -> YOLOv8 (objects + color/size/position attributes).

## Setup

Requires Python >= 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
pip install -r requirements.txt
copy .env.example .env        # then add your real APIFY_TOKEN in .env
```

## Run

1. Open `main.py`.
2. Paste your public Facebook URL(s) inside `URLS = [...]`.
3. Click Run in VS Code (or run `python main.py` in PowerShell).

Set `SCRAPE_NEW_DATA = False` in `main.py` if you want to re-run analysis on existing files in `data/` without using Apify credits.

## Inputs

- `data/comments_raw.csv` - raw scraped comments (saved automatically).
- `data/comments.csv` - cleaned comments with `raw_text` and `text` columns.
- `data/images/` - `.jpg` / `.jpeg` / `.png` / `.webp` images.


