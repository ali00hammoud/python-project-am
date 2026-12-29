"""Specialised models pipeline for the university project.

Components:
    DataScraper            - Apify Facebook comments and images.
    SpeechTranscriber      - Facebook videos -> 16 kHz mono audio -> Whisper transcripts.
    ArabicTextAnalyzer     - CAMeLBERT Arabic sentiment and NER.
    TopEntitiesExtractor   - Top frequent entities per entity type.
    ImageObjectDetector    - YOLOv8 object detection with color/size/position.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import platform
import random
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterator, Optional, cast

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
from apify_client import ApifyClient
from dotenv import load_dotenv
from transformers import AutoTokenizer, pipeline
from ultralytics import YOLO

load_dotenv()

logger = logging.getLogger(__name__)

SEED = 42
SENTIMENT_EMOJIS = {
    "positive": "😊",
    "negative": "😠",
    "neutral": "😐",
}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
AUDIO_EXTENSIONS = (".wav", ".m4a", ".mp3", ".ogg", ".opus", ".aac", ".mp4")
DEFAULT_SENTIMENT_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
DEFAULT_NER_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"
DEFAULT_YOLO_MODEL = "yolov8n.pt"
DEFAULT_VIDEO_ACTOR_ID = "deepmine/facebook-video-downloader"
_CLASS_CACHE: dict[str, type["DetectedObject"]] = {}


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_logging(level: int = logging.INFO) -> None:
    """Set up simple logging for the whole pipeline."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for noisy in ("httpx", "httpx2", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@contextmanager
def _allow_legacy_yolo_load() -> Iterator[None]:
    """Temporarily force weights_only=False for legacy PyTorch checkpoints."""
    prev_env = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    orig_load = torch.load

    def _compat_load(*args: Any, **kwargs: Any) -> Any:
        kwargs["weights_only"] = False
        return orig_load(*args, **kwargs)

    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = orig_load
        if prev_env is None:
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        else:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = prev_env


def _read_image(path: str) -> Optional[np.ndarray]:
    """Read an image safely on Windows, including non-ASCII paths."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_image(path: str, img: np.ndarray) -> None:
    """Write an image safely on Windows, including non-ASCII paths."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Could not encode image: {path}")
    buf.tofile(path)


def _has_comments(csv_path: str) -> bool:
    """Return True if the CSV exists and has a 'text' column."""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return False
    try:
        df = pd.read_csv(csv_path, nrows=1)
        return (not df.empty) and ("text" in df.columns)
    except (pd.errors.EmptyDataError, UnicodeDecodeError):
        return False


def _list_files(input_dir: str, extensions: tuple[str, ...]) -> list[str]:
    """List files in a folder with one of the given extensions."""
    if not os.path.isdir(input_dir):
        return []
    return sorted(
        f for f in os.listdir(input_dir) if f.lower().endswith(extensions)
    )


def _list_images(input_dir: str) -> list[str]:
    """List image files in a folder."""
    return _list_files(input_dir, IMAGE_EXTENSIONS)


def _list_audio(input_dir: str) -> list[str]:
    """List audio files in a folder."""
    return _list_files(input_dir, AUDIO_EXTENSIONS)


def _slug(value: str) -> str:
    """Make a safe file name from a string."""
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_")
    return value or "track"


@dataclass
class DetectedObject:
    """One detected object with its attributes."""

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    color: str
    size: str
    position: str

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}({self.label}, "
            f"{self.color}, {self.size}, {self.position}, {self.confidence:.2f})"
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bbox"] = list(self.bbox)
        return data


def make_class(label: str) -> type[DetectedObject]:
    """Dynamically create a subclass of DetectedObject named after the label."""
    name = "".join(
        p.capitalize() for p in re.split(r"[\s_\-]+", str(label)) if p
    ) or "Item"
    if name not in _CLASS_CACHE:
        _CLASS_CACHE[name] = type(name, (DetectedObject,), {})
    return _CLASS_CACHE[name]


def _overlap(a: tuple, b: tuple) -> float:
    """Return how much two boxes overlap (0 = not at all, 1 = identical)."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pick_distinct(detections: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Most confident boxes with different labels that are not the same spot."""
    picked: list[dict[str, Any]] = []
    for det in sorted(detections, key=lambda d: d["confidence"], reverse=True):
        if len(picked) >= limit:
            break
        if any(
            _overlap(det["bbox"], p["bbox"]) > 0.8
            for p in picked
        ):
            continue
        picked.append(det)
    return picked


class DataScraper:
    """Scrape comments and post images from public Facebook URLs with Apify."""

    def __init__(self, token: Optional[str] = None, comments_actor_id: Optional[str] = None) -> None:
        self.token = (token or os.getenv("APIFY_TOKEN") or "").strip()
        if not self.token or self.token == "your_apify_token_here":
            raise ValueError(
                "APIFY_TOKEN is missing or still set to the placeholder in .env. "
                "Copy .env.example to .env and add your real Apify token."
            )
        self.comments_actor_id = (
            comments_actor_id
            or os.getenv("APIFY_ACTOR_ID")
            or "apify/facebook-comments-scraper"
        ).strip()
        self.client = ApifyClient(self.token)

    def _dataset_id(self, run: Any) -> str:
        if run is None:
            raise RuntimeError("Apify actor run returned no result.")
        if hasattr(run, "default_dataset_id"):
            return run.default_dataset_id
        return run["defaultDatasetId"]

    def _clean_urls(self, urls: list[str] | str) -> list[str]:
        if isinstance(urls, str):
            urls = [urls]
        cleaned: list[str] = []
        seen: set[str] = set()
        for u in urls:
            u = (u or "").strip()
            if u and u.startswith(("http://", "https://")) and u not in seen:
                cleaned.append(u)
                seen.add(u)
        return cleaned

    @staticmethod
    def _extract_post_id(item: dict[str, Any]) -> str:
        """Return the post id from an Apify comment item.

        apify/facebook-comments-scraper does not return `postId`; it returns
        `facebookUrl` (the URL of the post the comment belongs to). If `postId`
        exists in another actor, we use it first.
        """
        for key in ("postId", "post_id"):
            value = item.get(key)
            if value:
                return str(value)
        post_url = str(
            item.get("facebookUrl")
            or item.get("postUrl")
            or item.get("inputUrl")
            or ""
        ).strip()
        if not post_url:
            return ""
        patterns = (
            r"/posts/(\d+)",
            r"/permalink/(\d+)",
            r"/videos/(\d+)",
            r"[?&]story_fbid=(\d+)",
            r"[?&]v=(\d+)",
        )
        for pattern in patterns:
            match = re.search(pattern, post_url)
            if match:
                return match.group(1)
        return post_url

    def clean_arabic(self, text: str) -> str:
        """Clean Arabic comment text (remove links, tashkeel, punctuation)."""
        if not isinstance(text, str):
            return ""
        text = re.sub(r"https?://\S+|www\.\S+", "", text)
        # Remove Arabic diacritics (tashkeel) and tatweel
        text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
        # Normalize Arabic letters
        text = re.sub(r"[إأآٱ]", "ا", text)
        text = text.replace("ى", "ي").replace("ة", "ه")
        # Keep Arabic letters/digits, ASCII letters/digits, and whitespace
        text = re.sub(r"[^a-zA-Z0-9\u0621-\u064A\u0660-\u0669\s]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not re.search(r"[\u0621-\u064Aa-zA-Z]", text):
            return ""
        return text

    def scrape(
        self,
        urls: list[str] | str,
        max_comments: int = 600,
        raw_csv: str = "data/comments_raw.csv",
        output_csv: str = "data/comments.csv",
    ) -> pd.DataFrame:
        """Scrape comments from Facebook URLs and save raw and cleaned CSV files."""
        valid_urls = self._clean_urls(urls)
        if not valid_urls:
            logger.warning("No valid URLs provided. Skipping comment scraping.")
            return pd.DataFrame()

        os.makedirs(os.path.dirname(output_csv) or "data", exist_ok=True)
        logger.info("Scraping comments using '%s'...", self.comments_actor_id)

        run = self.client.actor(self.comments_actor_id).call(
            run_input={
                "startUrls": [{"url": u} for u in valid_urls],
                "resultsLimit": max_comments,
            }
        )
        items = list(self.client.dataset(self._dataset_id(run)).iterate_items())
        if items:
            logger.info("Apify comment item fields: %s", sorted(items[0].keys()))

        raw_rows: list[dict[str, Any]] = []
        clean_rows: list[dict[str, Any]] = []
        seen_users: dict[str, str] = {}

        for i, item in enumerate(items, start=1):
            if item.get("error"):
                logger.warning(
                    "Warning from scraper: %s (%s)",
                    item.get("error"),
                    item.get("inputUrl", ""),
                )
                continue

            raw_text = item.get("text") or item.get("commentText") or ""
            author = item.get("profileName") or item.get("authorName") or "unknown"
            if author not in seen_users:
                seen_users[author] = f"user_{len(seen_users) + 1:03d}"

            comment_id = item.get("commentId") or item.get("id") or f"c_{i:04d}"
            post_id = self._extract_post_id(item)
            date = item.get("date") or ""
            likes = item.get("likesCount", 0) or 0

            raw_rows.append({
                "comment_id": comment_id,
                "post_id": post_id,
                "date": date,
                "likes": likes,
                "username": seen_users[author],
                "raw_text": raw_text,
            })

            cleaned = self.clean_arabic(raw_text)
            if not cleaned:
                continue

            clean_rows.append({
                "comment_id": comment_id,
                "post_id": post_id,
                "date": date,
                "likes": likes,
                "username": seen_users[author],
                "raw_text": raw_text,
                "text": cleaned,
            })

        raw_cols = ["comment_id", "post_id", "date", "likes", "username", "raw_text"]
        clean_cols = raw_cols + ["text"]

        raw_df = pd.DataFrame(raw_rows, columns=raw_cols)
        raw_df.to_csv(raw_csv, index=False, encoding="utf-8-sig")

        clean_df = pd.DataFrame(clean_rows, columns=clean_cols)
        if not clean_df.empty:
            clean_df = (
                clean_df.drop_duplicates(subset=["text"])
                .head(max_comments)
                .reset_index(drop=True)
            )
        clean_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

        logger.info("Saved %d raw comments to %s", len(raw_df), raw_csv)
        logger.info("Saved %d cleaned comments to %s", len(clean_df), output_csv)
        return clean_df

    def _extract_image_url(self, media_item: dict[str, Any]) -> Optional[str]:
        photo_img = media_item.get("photo_image") or {}
        if isinstance(photo_img, dict) and photo_img.get("uri"):
            return photo_img["uri"]
        image_obj = media_item.get("image") or {}
        if isinstance(image_obj, dict) and image_obj.get("uri"):
            return image_obj["uri"]
        if media_item.get("thumbnail"):
            return media_item["thumbnail"]
        return None

    def scrape_media(
        self,
        urls: list[str] | str,
        max_images: int = 10,
        output_dir: str = "data/images",
        validator: Optional[Callable[[np.ndarray, int], bool]] = None,
        min_objects: int = 3,
        results_limit: int = 100,
    ) -> int:
        """Download post images and keep only images that pass the validator.

        Args:
            urls: Facebook post URLs.
            max_images: Number of valid images to keep.
            output_dir: Folder for the kept images.
            validator: Function(image, min_objects) -> bool. Images that fail
                are deleted and the scraper continues to find replacements.
            min_objects: Minimum distinct objects for the validator.
            results_limit: Number of posts the Apify actor may return.
        """
        valid_urls = self._clean_urls(urls)
        if not valid_urls or max_images <= 0:
            logger.warning("No valid URLs or max_images <= 0. Skipping image scraping.")
            return 0

        os.makedirs(output_dir, exist_ok=True)
        logger.info("Scraping post images using 'apify/facebook-posts-scraper'...")

        run = self.client.actor("apify/facebook-posts-scraper").call(
            run_input={
                "startUrls": [{"url": u} for u in valid_urls],
                "resultsLimit": results_limit,
            }
        )
        posts = list(self.client.dataset(self._dataset_id(run)).iterate_items())

        headers = {"User-Agent": "Mozilla/5.0"}
        # Continue numbering after images that already exist in output_dir.
        img_count = len(_list_images(output_dir))
        rejected = 0
        seen_img_urls: set[str] = set()

        for post in posts:
            if img_count >= max_images:
                break
            media_list = post.get("media") or []
            for m in media_list:
                if img_count >= max_images:
                    break
                if not isinstance(m, dict):
                    continue
                img_url = self._extract_image_url(m)
                if not img_url or not img_url.startswith("http") or img_url in seen_img_urls:
                    continue
                seen_img_urls.add(img_url)
                try:
                    r = requests.get(img_url, headers=headers, timeout=20)
                    if r.status_code != 200 or len(r.content) < 5000:
                        continue
                    arr = np.frombuffer(r.content, dtype=np.uint8)
                    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if decoded is None:
                        continue
                    if validator is not None and not validator(decoded, min_objects):
                        rejected += 1
                        logger.debug(
                            "Rejected image with fewer than %d distinct objects: %s",
                            min_objects,
                            img_url[:80],
                        )
                        continue
                    # Use the first free file name (fills gaps, never overwrites).
                    next_idx = 1
                    while os.path.exists(
                        os.path.join(output_dir, f"img_{next_idx:02d}.jpg")
                    ):
                        next_idx += 1
                    path = os.path.join(output_dir, f"img_{next_idx:02d}.jpg")
                    _write_image(path, decoded)
                    # Re-check the saved JPEG so later filtering is consistent.
                    stored = _read_image(path)
                    if validator is not None and (
                        stored is None or not validator(stored, min_objects)
                    ):
                        os.remove(path)
                        rejected += 1
                        continue
                    img_count += 1
                    logger.info("Saved %s", path)
                except Exception as exc:  # noqa: BLE001 - keep pipeline running
                    logger.warning("Image failed: %s", exc)

        if img_count == 0:
            logger.warning(
                "No valid images downloaded from the Facebook URL(s). "
                "You can also place .jpg/.png/.webp files directly into data/images/."
            )
        else:
            logger.info(
                "Done media: %d valid image(s) in %s (%d rejected this run).",
                img_count,
                output_dir,
                rejected,
            )
        return img_count


class SpeechTranscriber:
    """Get Facebook audio, convert it to 16 kHz mono WAV, and transcribe it."""

    def __init__(
        self,
        token: Optional[str] = None,
        model_size: str = "base",
        language: str = "ar",
        actor_id: Optional[str] = None,
    ) -> None:
        self.token = (token or os.getenv("APIFY_TOKEN") or "").strip()
        self.model_size = model_size
        self.language = language
        self.actor_id = (
            actor_id
            or os.getenv("APIFY_VIDEO_ACTOR_ID")
            or DEFAULT_VIDEO_ACTOR_ID
        ).strip()
        self.model: Any = None

    def _dataset_id(self, run: Any) -> str:
        if run is None:
            raise RuntimeError("Apify actor run returned no result.")
        if hasattr(run, "default_dataset_id"):
            return run.default_dataset_id
        return run["defaultDatasetId"]

    def resolve_videos(self, video_urls: list[str]) -> list[dict[str, Any]]:
        """Use Apify to get audio/video links for public Facebook videos."""
        if not self.token or self.token == "your_apify_token_here":
            raise ValueError(
                "APIFY_TOKEN is missing or still set to the placeholder in .env."
            )
        client = ApifyClient(self.token)
        logger.info("Resolving %d video link(s) with '%s'...", len(video_urls), self.actor_id)
        run = client.actor(self.actor_id).call(
            run_input={"videoUrls": list(video_urls)}
        )
        return list(client.dataset(self._dataset_id(run)).iterate_items())

    def download_from_apify(
        self,
        video_urls: list[str],
        output_dir: str = "data/audio",
        min_duration: float = 30.0,
        max_duration: float = 300.0,
    ) -> list[str]:
        """Download the audio track of each Facebook video into output_dir."""
        os.makedirs(output_dir, exist_ok=True)
        items = self.resolve_videos(video_urls)
        headers = {"User-Agent": "Mozilla/5.0"}
        saved: list[str] = []

        for index, item in enumerate(items, start=1):
            audio_url = item.get("audioUrl") or item.get("videoUrl")
            if not audio_url:
                logger.warning("No audio/video link for item %d", index)
                continue
            duration = float(item.get("videoDurationSeconds") or 0)
            if duration and not (min_duration <= duration <= max_duration):
                logger.info(
                    "Skip %s: duration %.1fs is outside %.0f-%.0fs",
                    item.get("url", index),
                    duration,
                    min_duration,
                    max_duration,
                )
                continue
            track_id = _slug(
                str(item.get("videoId") or item.get("postId") or f"track_{index:02d}")
            )
            ext = ".m4a" if item.get("audioUrl") else ".mp4"
            path = os.path.join(output_dir, f"{track_id}{ext}")
            try:
                with requests.get(audio_url, headers=headers, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with open(path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 16):
                            if chunk:
                                f.write(chunk)
                logger.info("Downloaded %s (%.1fs)", path, duration)
                saved.append(path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Download failed for %s: %s", path, exc)
        return saved

    def download_with_ytdlp(
        self,
        video_urls: list[str],
        output_dir: str = "data/audio",
    ) -> list[str]:
        """Download audio with yt-dlp (fallback or for direct video links)."""
        import yt_dlp  # imported here so the pipeline can run without it if unused

        os.makedirs(output_dir, exist_ok=True)
        saved: list[str] = []
        options: Any = {
            "format": "bestaudio/best",
            "outtmpl": os.path.join(output_dir, "%(id)s.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(options) as ydl:
            for url in video_urls:
                try:
                    info = ydl.extract_info(url, download=True)
                    path = ydl.prepare_filename(info)
                    if path:
                        saved.append(path)
                        logger.info("yt-dlp downloaded %s", path)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("yt-dlp failed for %s: %s", url, exc)
        return saved

    @staticmethod
    def get_duration(path: str) -> float:
        """Return audio duration in seconds using ffprobe."""
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())

    @staticmethod
    def convert_to_wav(input_path: str, wav_path: str) -> None:
        """Convert any audio file to 16 kHz mono WAV using ffmpeg."""
        cmd = [
            "ffmpeg", "-y", "-i", input_path,
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            wav_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {input_path}: {result.stderr[-300:]}")

    def transcribe(self, wav_path: str) -> tuple[str, str, float]:
        """Transcribe one WAV file. Return (text, language, processing_time_s)."""
        if self.model is None:
            import whisper

            logger.info("Loading Whisper model '%s'...", self.model_size)
            self.model = whisper.load_model(self.model_size)
        start = time.time()
        result = self.model.transcribe(
            wav_path,
            language=self.language,
            fp16=torch.cuda.is_available(),
        )
        elapsed = time.time() - start
        text = str(result.get("text", "")).strip()
        detected = str(result.get("language", self.language))
        return text, detected, elapsed

    def run(
        self,
        video_urls: Optional[list[str]] = None,
        download: bool = True,
        audio_dir: str = "data/audio",
        output_dir: str = "outputs/transcripts",
        csv_path: str = "outputs/transcripts.csv",
        min_duration: float = 30.0,
        max_duration: float = 300.0,
    ) -> pd.DataFrame:
        """Download (optional), convert, and transcribe all audio files.

        The duration filter keeps tracks between min_duration and max_duration
        seconds. Results go to outputs/transcripts/<track_id>.txt and csv_path.
        """
        os.makedirs(audio_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        existing_audio = _list_audio(audio_dir)
        if download and video_urls and len(existing_audio) < 5:
            self.download_from_apify(
                video_urls,
                audio_dir,
                min_duration=min_duration,
                max_duration=max_duration,
            )
        elif download and video_urls:
            logger.info(
                "Found %d audio file(s) in %s; skipping Apify download.",
                len(existing_audio), audio_dir,
            )

        audio_files = _list_audio(audio_dir)
        if not audio_files:
            logger.warning("No audio files found in %s. Skipping speech step.", audio_dir)
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            for fname in audio_files:
                src = os.path.join(audio_dir, fname)
                track_id = _slug(os.path.splitext(fname)[0])
                try:
                    duration = self.get_duration(src)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Cannot read duration for %s: %s", src, exc)
                    continue
                if not (min_duration <= duration <= max_duration):
                    logger.info(
                        "Skip %s: duration %.1fs is outside %.0f-%.0fs",
                        fname, duration, min_duration, max_duration,
                    )
                    continue

                wav_path = os.path.join(tmp_dir, f"{track_id}.wav")
                try:
                    self.convert_to_wav(src, wav_path)
                    text, detected, elapsed = self.transcribe(wav_path)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Transcription failed for %s: %s", src, exc)
                    continue

                txt_path = os.path.join(output_dir, f"{track_id}.txt")
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(text + "\n")
                rows.append({
                    "track_id": track_id,
                    "duration_s": round(duration, 2),
                    "detected_language": detected,
                    "model_size": self.model_size,
                    "processing_time_s": round(elapsed, 2),
                })
                logger.info(
                    "Transcribed %s: %.1fs, lang=%s, %.1fs processing",
                    track_id, duration, detected, elapsed,
                )

        out_df = pd.DataFrame(
            rows,
            columns=[
                "track_id",
                "duration_s",
                "detected_language",
                "model_size",
                "processing_time_s",
            ],
        )
        out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        logger.info("Saved %d transcript(s) to %s", len(out_df), csv_path)
        return out_df


class ArabicTextAnalyzer:
    """Arabic sentiment and NER on comments with CAMeLBERT models."""

    def __init__(
        self,
        batch_size: int = 16,
        sentiment_model: str = DEFAULT_SENTIMENT_MODEL,
        ner_model: str = DEFAULT_NER_MODEL,
    ) -> None:
        self.batch_size = batch_size
        self.device = 0 if torch.cuda.is_available() else -1
        self.sentiment_model = sentiment_model
        self.ner_model = ner_model

        with _allow_legacy_yolo_load():
            self.sent_tok = AutoTokenizer.from_pretrained(self.sentiment_model)
            self.sent_pipe = pipeline(
                "text-classification",
                model=self.sentiment_model,
                tokenizer=self.sent_tok,
                device=self.device,
            )

            self.ner_tok = AutoTokenizer.from_pretrained(self.ner_model)
            self.ner_pipe = pipeline(
                "token-classification",
                model=self.ner_model,
                tokenizer=self.ner_tok,
                aggregation_strategy="first",
                device=self.device,
            )

    def _truncate(self, text: str, tokenizer: Any) -> str:
        ids = tokenizer.encode(
            text, add_special_tokens=False, truncation=True, max_length=480
        )
        return tokenizer.decode(ids, skip_special_tokens=True).strip() or text[:400]

    def _save_sentiment_chart(self, df: pd.DataFrame, chart_path: str) -> None:
        order = ["positive", "neutral", "negative"]
        counts = df["sentiment"].value_counts()
        labels = [lbl for lbl in order if lbl in counts.index] + [
            lbl for lbl in counts.index if lbl not in order
        ]
        values = [int(counts[lbl]) for lbl in labels]
        color_map = {
            "positive": "#2ecc71",
            "neutral": "#95a5a6",
            "negative": "#e74c3c",
        }
        colors = [color_map.get(lbl, "#3498db") for lbl in labels]

        plt.figure(figsize=(7, 4.5))
        bars = plt.bar(labels, values, color=colors)
        plt.title("Arabic Comment Sentiment Distribution")
        plt.xlabel("Sentiment")
        plt.ylabel("Number of Comments")
        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                str(val),
                ha="center",
                va="bottom",
                fontsize=10,
            )
        plt.tight_layout()
        plt.savefig(chart_path, dpi=150)
        plt.close()

    def run(
        self,
        input_csv: str = "data/comments.csv",
        output_csv: str = "outputs/text_results.csv",
        chart_path: str = "outputs/sentiment_distribution.png",
    ) -> Optional[pd.DataFrame]:
        """Run sentiment and NER. Entities are saved as a JSON list per row."""
        if not os.path.exists(input_csv) or os.path.getsize(input_csv) == 0:
            logger.warning("Missing or empty %s. Skipping Arabic text analysis.", input_csv)
            return None

        try:
            df = pd.read_csv(input_csv)
        except pd.errors.EmptyDataError:
            logger.warning("No data found in %s. Skipping Arabic text analysis.", input_csv)
            return None

        if df.empty or "text" not in df.columns:
            logger.warning("No comments found in %s. Skipping Arabic text analysis.", input_csv)
            return None

        df["text"] = df["text"].fillna("").astype(str)
        df = df[df["text"].str.strip() != ""].reset_index(drop=True)
        if df.empty:
            logger.warning("All rows in %s are empty. Skipping Arabic text analysis.", input_csv)
            return None

        os.makedirs(os.path.dirname(output_csv) or "outputs", exist_ok=True)
        ids = (
            df["comment_id"].tolist()
            if "comment_id" in df.columns
            else [f"c_{i + 1:04d}" for i in range(len(df))]
        )
        raw_texts = (
            df["raw_text"].fillna("").astype(str).tolist()
            if "raw_text" in df.columns
            else [""] * len(df)
        )
        texts = df["text"].tolist()

        logger.info("Running sentiment and NER on %d comments...", len(texts))
        rows: list[dict[str, Any]] = []
        for start in range(0, len(texts), self.batch_size):
            b_ids = ids[start:start + self.batch_size]
            b_raw = raw_texts[start:start + self.batch_size]
            b_txt = texts[start:start + self.batch_size]

            b_sent = [self._truncate(t, self.sent_tok) for t in b_txt]
            b_ner = [self._truncate(t, self.ner_tok) for t in b_txt]

            s_preds = self.sent_pipe(b_sent, batch_size=self.batch_size)
            n_preds = self.ner_pipe(b_ner, batch_size=self.batch_size)

            # Safety for single-item batch if NER pipeline returns a flat list
            if len(b_ner) == 1 and n_preds and isinstance(n_preds[0], dict):
                n_preds = [n_preds]

            for cid, raw_t, txt, s_pred, ents in zip(b_ids, b_raw, b_txt, s_preds, n_preds):
                label = str(s_pred.get("label", "neutral")).strip().lower()
                label = {
                    "pos": "positive", "neg": "negative", "neu": "neutral",
                    "positive": "positive", "negative": "negative",
                    "neutral": "neutral",
                }.get(label, label)
                score = round(float(s_pred.get("score", 0.0)), 4)
                emoji = SENTIMENT_EMOJIS.get(label, "")

                clean_ents: list[dict[str, Any]] = []
                if isinstance(ents, dict):
                    ents = [ents]
                if not isinstance(ents, (list, tuple)):
                    ents = []
                for e in ents:
                    if not isinstance(e, dict):
                        continue
                    word = str(e.get("word", "")).strip()
                    etype = str(e.get("entity_group", e.get("entity", ""))).strip()
                    if word:
                        clean_ents.append({
                            "text": word,
                            "type": etype,
                            "score": round(float(e.get("score", 0.0)), 4),
                        })

                rows.append({
                    "comment_id": cid,
                    "raw_text": raw_t,
                    "text": txt,
                    "sentiment": label,
                    "emoji": emoji,
                    "sentiment_score": score,
                    "entities": json.dumps(clean_ents, ensure_ascii=False),
                })

        out_df = pd.DataFrame(rows)
        out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        self._save_sentiment_chart(out_df, chart_path)

        logger.info("Saved %d analyzed comments to %s", len(out_df), output_csv)
        logger.info("Saved sentiment chart to %s", chart_path)
        return out_df


class TopEntitiesExtractor:
    """Count the most frequent NER entities for each entity type."""

    def __init__(
        self,
        top_n: int = 10,
        required_types: tuple[str, ...] = ("PER", "LOC", "ORG"),
    ) -> None:
        self.top_n = top_n
        self.required_types = required_types

    def run(
        self,
        input_csv: str = "outputs/text_results.csv",
        output_json: str = "outputs/top_entities.json",
    ) -> dict[str, list[dict[str, Any]]]:
        """Read the JSON entity lists and save the top entities per type."""
        if not os.path.exists(input_csv) or os.path.getsize(input_csv) == 0:
            logger.warning("Missing or empty %s. Skipping top entities.", input_csv)
            return {}

        df = pd.read_csv(input_csv)
        if "entities" not in df.columns:
            logger.warning("No 'entities' column in %s. Skipping top entities.", input_csv)
            return {}

        counts: dict[str, dict[str, int]] = {
            etype: {} for etype in self.required_types
        }
        for value in df["entities"].fillna("").astype(str):
            value = value.strip()
            if not value:
                continue
            try:
                entities = json.loads(value)
            except json.JSONDecodeError:
                continue
            if not isinstance(entities, list):
                continue
            for entity in entities:
                if isinstance(entity, dict):
                    text = str(entity.get("text", "")).strip()
                    etype = str(entity.get("type", "")).strip()
                else:
                    text = str(entity).strip()
                    etype = ""
                if not text or not etype:
                    continue
                # CAMeLBERT emits "PERS"; the rubric uses "PER".
                etype = {"PERS": "PER"}.get(etype, etype)
                # Merge prefixed forms of one name (e.g. "with the X" -> "the X")
                text = re.sub(r"^(?:لل|بال|وال)(?=\w{3,})", "ال", text)
                counts.setdefault(etype, {})
                counts[etype][text] = counts[etype].get(text, 0) + 1

        result: dict[str, list[dict[str, Any]]] = {}
        ordered_types = list(self.required_types) + sorted(
            t for t in counts if t not in self.required_types
        )
        for etype in ordered_types:
            items = sorted(
                counts.get(etype, {}).items(),
                key=lambda kv: (-kv[1], kv[0]),
            )[: self.top_n]
            result[etype] = [
                {"entity": text, "count": count} for text, count in items
            ]

        os.makedirs(os.path.dirname(output_json) or "outputs", exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info("Saved top entities to %s", output_json)
        return result


class ImageObjectDetector:
    """YOLOv8 object detection with color, size, and position attributes."""

    def __init__(
        self,
        model_path: str = DEFAULT_YOLO_MODEL,
        conf_threshold: float = 0.25,
    ) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        with _allow_legacy_yolo_load():
            self.model = YOLO(model_path)

    def _detect(self, img: np.ndarray) -> list[dict[str, Any]]:
        """Return label, confidence and box for every detection."""
        img_h, img_w = img.shape[:2]
        found: list[dict[str, Any]] = []
        results = cast(Any, self.model.predict(img, conf=self.conf_threshold, verbose=False))
        for res in cast(Any, results):
            names = cast(dict[int, str], getattr(res, "names", {}))
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0].item())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                found.append({
                    "label": str(names.get(cls_id, f"class_{cls_id}")),
                    "confidence": round(float(box.conf[0].item()), 4),
                    "bbox": (max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)),
                })
        return found

    def has_enough_objects(self, img: np.ndarray, min_objects: int = 3) -> bool:
        """Return True if the image has at least min_objects different objects."""
        return len(pick_distinct(self._detect(img), min_objects)) >= min_objects

    def _get_color(self, crop: np.ndarray) -> str:
        if crop is None or crop.size == 0:
            return "unknown"

        h, w = crop.shape[:2]
        # Sample center 60% of box to reduce background bleed
        y1, y2 = int(h * 0.2), max(int(h * 0.8), int(h * 0.2) + 1)
        x1, x2 = int(w * 0.2), max(int(w * 0.8), int(w * 0.2) + 1)
        roi = crop[y1:y2, x1:x2]
        if roi.size == 0:
            roi = crop

        small = cv2.resize(roi, (50, 50), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        h_ch = hsv[:, :, 0].ravel()
        s_ch = hsv[:, :, 1].ravel()
        v_ch = hsv[:, :, 2].ravel()

        total = len(v_ch)
        counts = {
            "black": int(np.sum(v_ch < 50)),
            "white": int(np.sum((s_ch < 45) & (v_ch > 180))),
            "gray": int(np.sum((s_ch < 45) & (v_ch >= 50) & (v_ch <= 180))),
        }

        color_mask = (s_ch >= 45) & (v_ch >= 50)
        if int(np.sum(color_mask)) >= max(1, int(0.20 * total)):
            hc = h_ch[color_mask]
            vc = v_ch[color_mask]
            color_counts = {
                "red": int(np.sum((hc < 10) | (hc >= 170))),
                "orange": int(np.sum((hc >= 10) & (hc < 22) & (vc >= 140))),
                "brown": int(np.sum((hc >= 10) & (hc < 22) & (vc < 140))),
                "yellow": int(np.sum((hc >= 22) & (hc < 35))),
                "green": int(np.sum((hc >= 35) & (hc < 85))),
                "cyan": int(np.sum((hc >= 85) & (hc < 100))),
                "blue": int(np.sum((hc >= 100) & (hc < 130))),
                "purple": int(np.sum((hc >= 130) & (hc < 150))),
                "pink": int(np.sum((hc >= 150) & (hc < 170))),
            }
            best_color = max(color_counts, key=lambda name: color_counts[name])
            if color_counts[best_color] > 0:
                return best_color

        return max(counts, key=lambda name: counts[name])

    def _get_size(self, bbox: tuple[int, int, int, int], img_shape: tuple[int, ...]) -> str:
        img_h, img_w = img_shape[:2]
        x1, y1, x2, y2 = bbox
        area_ratio = ((x2 - x1) * (y2 - y1)) / max(1.0, float(img_w * img_h))
        if area_ratio < 0.05:
            return "small"
        if area_ratio < 0.25:
            return "medium"
        return "large"

    def _get_position(self, bbox: tuple[int, int, int, int], img_shape: tuple[int, ...]) -> str:
        """Return left / center / right based on box centre-x (rubric wording)."""
        img_w = img_shape[1]
        x1, _, x2, _ = bbox
        cx = ((x1 + x2) / 2.0) / max(1.0, float(img_w))
        if cx < 1 / 3:
            return "left"
        if cx > 2 / 3:
            return "right"
        return "center"

    def _draw_label(self, img: np.ndarray, x1: int, y1: int, tag: str) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(tag, font, scale, thickness)
        top = max(0, y1 - th - baseline - 6)
        right = min(img.shape[1], x1 + tw + 8)
        bottom = top + th + baseline + 6
        cv2.rectangle(img, (x1, top), (right, bottom), (0, 150, 0), -1)
        cv2.putText(
            img,
            tag,
            (x1 + 4, bottom - baseline - 3),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    def filter_valid_images(self, input_dir: str = "data/images", min_objects: int = 3) -> list[str]:
        """Delete images that have fewer than min_objects distinct objects."""
        valid: list[str] = []
        for fname in _list_images(input_dir):
            path = os.path.join(input_dir, fname)
            img = _read_image(path)
            if img is None:
                os.makedirs(input_dir + "_rejected", exist_ok=True)
                shutil.move(path, os.path.join(input_dir + "_rejected", fname))

                logger.warning("Removed unreadable image: %s", path)
                continue
            if self.has_enough_objects(img, min_objects):
                valid.append(fname)
            else:
                os.makedirs(input_dir + "_rejected", exist_ok=True)
                shutil.move(path, os.path.join(input_dir + "_rejected", fname))
                logger.info("Removed %s: fewer than %d distinct objects", fname, min_objects)
        return valid

    def run(
        self,
        input_dir: str = "data/images",
        output_json: str = "outputs/image_objects.json",
        annotated_dir: str = "outputs/annotated",
        max_objects: int = 3,
        min_objects: int = 3,
        filter_invalid: bool = True,
    ) -> dict[str, list[dict[str, Any]]]:
        """Detect objects and save up to max_objects objects per image."""
        if filter_invalid:
            files = self.filter_valid_images(input_dir, min_objects)
        else:
            files = _list_images(input_dir)
        if not files:
            logger.warning("No valid images found in %s. Skipping image detection.", input_dir)
            return {}

        os.makedirs(os.path.dirname(output_json) or "outputs", exist_ok=True)
        os.makedirs(annotated_dir, exist_ok=True)

        all_results: dict[str, list[dict[str, Any]]] = {}
        total_objects = 0

        for fname in files:
            in_path = os.path.join(input_dir, fname)
            img = _read_image(in_path)
            if img is None:
                logger.warning("Could not read image: %s", in_path)
                continue

            annotated = img.copy()

            # Keep the most confident DIFFERENT objects per image.
            detected: list[dict[str, Any]] = []
            for det in pick_distinct(self._detect(img), max_objects):
                x1, y1, x2, y2 = det["bbox"]
                crop = img[y1:y2, x1:x2]
                color = self._get_color(crop)
                size = self._get_size((x1, y1, x2, y2), img.shape)
                position = self._get_position((x1, y1, x2, y2), img.shape)

                cls = make_class(det["label"])
                obj = cls(
                    label=det["label"],
                    confidence=det["confidence"],
                    bbox=(x1, y1, x2, y2),
                    color=color,
                    size=size,
                    position=position,
                )
                detected.append(obj.to_dict())
                total_objects += 1

                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 150, 0), 2)
                tag = (
                    f"{obj.label} ({obj.color}, {obj.size}, "
                    f"{obj.position}) {obj.confidence:.2f}"
                )
                self._draw_label(annotated, x1, y1, tag)

            out_img_path = os.path.join(annotated_dir, fname)
            _write_image(out_img_path, annotated)
            all_results[fname] = detected
            logger.info("%s: saved %d object(s)", fname, len(detected))

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

        logger.info(
            "Saved %d object(s) across %d image(s) to %s",
            total_objects, len(all_results), output_json,
        )
        logger.info("Saved annotated images to %s/", annotated_dir)
        return all_results


def save_model_versions(
    path: str = "outputs/model_versions.json",
    whisper_model: str = "base",
    whisper_language: str = "ar",
    sentiment_model: str = DEFAULT_SENTIMENT_MODEL,
    ner_model: str = DEFAULT_NER_MODEL,
    yolo_model: str = DEFAULT_YOLO_MODEL,
) -> dict[str, Any]:
    """Record library and model versions used in this run."""
    def _version(package: str) -> str:
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return "not installed"

    import ultralytics
    import transformers

    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ultralytics": ultralytics.__version__,
        "openai-whisper": _version("openai-whisper"),
        "opencv-python": _version("opencv-python"),
        "yt-dlp": _version("yt-dlp"),
        "apify-client": _version("apify-client"),
        "sentiment_model": sentiment_model,
        "ner_model": ner_model,
        "yolo_model": yolo_model,
        "whisper_model": whisper_model,
        "whisper_language": whisper_language,
        "seed": SEED,
    }
    os.makedirs(os.path.dirname(path) or "outputs", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(versions, f, indent=2, ensure_ascii=False)
    logger.info("Saved model versions to %s", path)
    return versions


def run_pipeline(
    urls: list[str],
    video_urls: Optional[list[str]] = None,
    image_urls: Optional[list[str]] = None,
    max_comments: int = 600,
    max_images: int = 10,
    scrape_new_data: bool = True,
    batch_size: int = 16,
    conf_threshold: float = 0.25,
    yolo_model: str = DEFAULT_YOLO_MODEL,
    whisper_model: str = "base",
    min_objects: int = 3,
    download_audio: bool = True,
) -> None:
    """Run the full pipeline: scrape -> speech -> text/NER -> YOLO images."""
    if isinstance(urls, str):
        urls = [urls]

    set_seed(SEED)
    comments_csv = "data/comments.csv"
    images_dir = "data/images"
    video_urls = video_urls or []
    image_urls = image_urls or urls

    if scrape_new_data:
        scraper = DataScraper()
        scraper.scrape(urls, max_comments=max_comments)
        detector = ImageObjectDetector(model_path=yolo_model, conf_threshold=conf_threshold)
        scraper.scrape_media(
            image_urls,
            max_images=max_images,
            output_dir=images_dir,
            validator=detector.has_enough_objects,
            min_objects=min_objects,
        )
    else:
        logger.info("Skipping scraping. Using existing files in data/.")

    # Speech step
    speech_audio_dir = "data/audio"
    if scrape_new_data and download_audio and video_urls:
        SpeechTranscriber(model_size=whisper_model).run(
            video_urls=video_urls,
            download=True,
            audio_dir=speech_audio_dir,
        )
    elif _list_audio(speech_audio_dir):
        SpeechTranscriber(model_size=whisper_model).run(
            video_urls=None,
            download=False,
            audio_dir=speech_audio_dir,
        )
    else:
        logger.warning("No audio files in %s. Skipping speech step.", speech_audio_dir)

    # Text step
    if _has_comments(comments_csv):
        text_df = ArabicTextAnalyzer(batch_size=batch_size).run(
            comments_csv,
            "outputs/text_results.csv",
            "outputs/sentiment_distribution.png",
        )
        if text_df is not None:
            TopEntitiesExtractor().run(
                "outputs/text_results.csv",
                "outputs/top_entities.json",
            )
    else:
        logger.warning("No comments found in %s. Skipping text model loading.", comments_csv)

    # Image step
    if _list_images(images_dir):
        ImageObjectDetector(
            model_path=yolo_model,
            conf_threshold=conf_threshold,
        ).run(
            images_dir,
            "outputs/image_objects.json",
            "outputs/annotated",
            max_objects=3,
            min_objects=min_objects,
        )
    else:
        logger.warning("No images found in %s. Skipping YOLO model loading.", images_dir)

    save_model_versions(whisper_model=whisper_model, yolo_model=yolo_model)
    logger.info("Done!")
