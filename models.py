import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

np.random.seed(42)

SENTIMENT_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
NER_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"
YOLO_MODEL = "yolov8n.pt"
WHISPER_SIZE = "base"


EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\U0000FE0F"
    "]+",
    flags=re.UNICODE,
)
ARABIC_DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")


def clean_arabic_text(text):
    """Normalise Arabic text: remove URLs and diacritics, unify letters, collapse spaces."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = ARABIC_DIACRITICS_RE.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_emoji_only(text):
    """Return True when the text has no letters or digits (emoji or symbols only)."""
    return not re.search(r"\w", EMOJI_RE.sub("", text))


def anonymize_usernames(df, column="username"):
    """Replace usernames with user_001, user_002, ... in order of first appearance."""
    if column not in df.columns:
        return df
    mapping = {}

    def to_anon(value):
        if not isinstance(value, str) or not value.strip():
            return ""
        if value not in mapping:
            mapping[value] = f"user_{len(mapping) + 1:03d}"
        return mapping[value]

    df = df.copy()
    df[column] = df[column].map(to_anon)
    return df


def clean_comments(df, text_column="text"):
    """Clean scraped comments and anonymise usernames.

    Removes empty, URL-only, emoji-only and duplicate comments, normalises the
    Arabic text and keeps the original text in the column raw_text.
    """
    if text_column not in df.columns:
        raise ValueError(f"Missing text column: {text_column}")
    df = anonymize_usernames(df)
    df = df.copy()
    df["raw_text"] = df[text_column].fillna("").astype(str)
    df[text_column] = df["raw_text"].map(clean_arabic_text)
    df = df[df[text_column].str.len() > 0]
    df = df[~df[text_column].map(is_emoji_only)]
    df = df.drop_duplicates(subset=[text_column], keep="first")
    if "comment_id" not in df.columns:
        df.insert(0, "comment_id", [f"c_{i + 1:04d}" for i in range(len(df))])
    return df.reset_index(drop=True)


class DataScraper:
    """Scrape public comments with Apify from Python and clean them."""

    def __init__(self, data_dir="data", api_token=None, actor_id=None):
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        self.data_dir = data_dir
        self.api_token = api_token or os.getenv("APIFY_TOKEN")
        self.actor_id = actor_id or os.getenv("APIFY_ACTOR_ID", "apify/facebook-comments-scraper")
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(os.path.join(data_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "audio"), exist_ok=True)

    def scrape(self, post_urls, max_comments=100, output_csv=None):
        """Run the Apify actor, save raw comments and the cleaned data/comments.csv."""
        from apify_client import ApifyClient

        if not self.api_token:
            raise ValueError("Set your APIFY_TOKEN environment variable first.")

        client = ApifyClient(self.api_token)
        run_input = {
            "startUrls": [{"url": url} for url in post_urls],
            "resultsLimit": max_comments,
        }

        print(f"Running Apify actor {self.actor_id}...")
        run = client.actor(self.actor_id).call(run_input=run_input)

        rows = []
        for item in client.dataset(run["defaultDatasetId"]).iterate_items():
            text = item.get("text") or item.get("comment") or ""
            if not text:
                continue
            rows.append(
                {
                    "comment_id": item.get("id") or item.get("commentId") or "",
                    "post_id": item.get("postId") or item.get("postUrl") or item.get("facebookUrl") or "",
                    "date": item.get("date") or item.get("timestamp") or item.get("createdAt") or "",
                    "likes": item.get("likesCount", item.get("likes")),
                    "username": item.get("profileName") or item.get("username") or item.get("authorName") or item.get("userName") or "",
                    "text": text,
                }
            )

        raw_df = pd.DataFrame(rows)
        raw_path = os.path.join(self.data_dir, "comments_raw.csv")
        raw_df.to_csv(raw_path, index=False, encoding="utf-8-sig")
        print(f"Saved {len(raw_df)} raw comments to {raw_path}")

        df = clean_comments(raw_df)
        output_csv = output_csv or os.path.join(self.data_dir, "comments.csv")
        df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f"Saved {len(df)} cleaned comments to {output_csv}")
        return df


class ArabicTextAnalyzer:
    def __init__(self, batch_size=16):
        from transformers import pipeline

        self.batch_size = batch_size
        print("Loading sentiment model...")
        self.sentiment_model = pipeline(
            "text-classification",
            model=SENTIMENT_MODEL,
            truncation=True,
            max_length=512,
            model_kwargs={"use_safetensors": True},
        )
        print("Loading NER model...")
        self.ner_model = pipeline(
            "ner",
            model=NER_MODEL,
            aggregation_strategy="simple",
            model_kwargs={"use_safetensors": True},
        )

    def run(self, input_csv="data/comments.csv", output_csv="outputs/text_results.csv"):
        df = pd.read_csv(input_csv)
        if "comment_id" not in df.columns:
            df["comment_id"] = [f"c_{i+1:04d}" for i in range(len(df))]

        texts = df["text"].fillna("").astype(str).tolist()

        sent_results = self.sentiment_model(texts, batch_size=self.batch_size)
        df["sentiment"] = [r["label"] for r in sent_results]
        df["sentiment_score"] = [round(float(r["score"]), 4) for r in sent_results]

        ner_results = self.ner_model(texts, batch_size=self.batch_size)
        all_entities = []
        for row in ner_results:
            ents = [
                {
                    "entity": e["entity_group"],
                    "word": e["word"],
                    "score": round(float(e["score"]), 4),
                }
                for e in row
            ]
            all_entities.append(json.dumps(ents, ensure_ascii=False))
        df["entities"] = all_entities

        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df[["comment_id", "text", "sentiment", "sentiment_score", "entities"]].to_csv(
            output_csv, index=False, encoding="utf-8-sig"
        )
        print(f"Saved text results to {output_csv}")

        self.plot_sentiment(df)
        self.show_top_entities(df)
        return df

    def plot_sentiment(self, df, save_path="outputs/sentiment_distribution.png"):
        counts = df["sentiment"].value_counts()
        counts.plot(kind="bar", color=["green", "red", "gray"])
        plt.title("Sentiment Distribution")
        plt.xlabel("Sentiment")
        plt.ylabel("Count")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Saved chart to {save_path}")

    def show_top_entities(self, df, top_n=10):
        counters = {"PERS": Counter(), "LOC": Counter(), "ORG": Counter(), "MISC": Counter()}
        for raw in df["entities"]:
            for ent in json.loads(raw):
                if ent["entity"] in counters:
                    counters[ent["entity"]][ent["word"]] += 1

        top_data = {}
        for label, counter in counters.items():
            top_data[label] = counter.most_common(top_n)
            print(f"\nTop {label}:")
            for word, count in top_data[label]:
                print(f"  {word}: {count}")

        with open("outputs/top_entities.json", "w", encoding="utf-8") as f:
            json.dump(top_data, f, ensure_ascii=False, indent=2)


@dataclass
class DetectedObject:
    label: str
    confidence: float
    bbox: tuple
    color: str
    size: str
    position: str

    def to_dict(self):
        return asdict(self)


def make_class(label):
    class_name = label.replace(" ", "_").capitalize()
    return type(class_name, (DetectedObject,), {})


class ImageObjectDetector:
    def __init__(self, model_name=YOLO_MODEL, conf=0.25):
        from ultralytics import YOLO

        print("Loading YOLO model...")
        self.model = YOLO(model_name)
        self.conf = conf

    def get_color(self, crop):
        if crop.size == 0:
            return "unknown"
        avg = crop.reshape(-1, 3).mean(axis=0)
        colors = {
            "red": np.array([200, 40, 40]),
            "green": np.array([40, 160, 40]),
            "blue": np.array([40, 80, 200]),
            "yellow": np.array([220, 200, 40]),
            "orange": np.array([220, 120, 30]),
            "brown": np.array([120, 80, 40]),
            "black": np.array([25, 25, 25]),
            "white": np.array([235, 235, 235]),
            "gray": np.array([130, 130, 130]),
        }
        return min(colors, key=lambda c: np.linalg.norm(avg - colors[c]))

    def get_size(self, bbox, width, height):
        x1, y1, x2, y2 = bbox
        ratio = ((x2 - x1) * (y2 - y1)) / (width * height)
        if ratio < 0.05:
            return "small"
        elif ratio < 0.20:
            return "medium"
        return "large"

    def get_position(self, bbox, width):
        center_x = (bbox[0] + bbox[2]) / 2
        if center_x < width / 3:
            return "left"
        elif center_x < 2 * width / 3:
            return "center"
        return "right"

    def run(self, images_dir="data/images", output_json="outputs/image_objects.json", annotated_dir="outputs/annotated"):
        from PIL import Image

        os.makedirs(annotated_dir, exist_ok=True)
        os.makedirs(os.path.dirname(output_json), exist_ok=True)

        valid_exts = (".jpg", ".jpeg", ".png", ".webp")
        files = sorted(f for f in os.listdir(images_dir) if f.lower().endswith(valid_exts))
        all_results = {}

        for filename in files:
            path = os.path.join(images_dir, filename)
            print(f"Processing image: {filename}")
            result = self.model(path, conf=self.conf, verbose=False)[0]
            result.save(filename=os.path.join(annotated_dir, filename))

            img = np.array(Image.open(path).convert("RGB"))
            height, width = img.shape[:2]

            boxes = result.boxes
            indices = sorted(range(len(boxes)), key=lambda i: float(boxes.conf[i]), reverse=True)[:3]

            objects = []
            for i in indices:
                label = result.names[int(boxes.cls[i])]
                conf = round(float(boxes.conf[i]), 4)
                x1, y1, x2, y2 = [int(v) for v in boxes.xyxy[i].tolist()]
                bbox = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))

                crop = img[bbox[1]:bbox[3], bbox[0]:bbox[2]]
                color = self.get_color(crop)
                size = self.get_size(bbox, width, height)
                position = self.get_position(bbox, width)

                ObjClass = make_class(label)
                obj = ObjClass(label, conf, bbox, color, size, position)
                objects.append(obj.to_dict())

            all_results[filename] = objects

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"Saved image detections to {output_json}")
        return all_results


class SpeechTranscriber:
    def __init__(self, model_size=WHISPER_SIZE, language="ar"):
        import whisper

        print(f"Loading Whisper ({model_size})...")
        self.model = whisper.load_model(model_size)
        self.model_size = model_size
        self.language = language

    def convert_to_16k_mono(self, input_path, output_path):
        from pydub import AudioSegment

        audio = AudioSegment.from_file(input_path)
        audio = audio.set_frame_rate(16000).set_channels(1)
        audio.export(output_path, format="wav")
        return round(len(audio) / 1000, 2)

    def run(self, audio_dir="data/audio", transcripts_dir="outputs/transcripts", summary_csv="outputs/transcripts.csv"):
        os.makedirs(transcripts_dir, exist_ok=True)
        os.makedirs("outputs/tmp_wav", exist_ok=True)

        valid_exts = (".mp3", ".wav", ".m4a", ".ogg", ".mp4")
        files = sorted(f for f in os.listdir(audio_dir) if f.lower().endswith(valid_exts))
        rows = []

        for filename in files:
            track_id = os.path.splitext(filename)[0]
            in_path = os.path.join(audio_dir, filename)
            wav_path = os.path.join("outputs/tmp_wav", f"{track_id}.wav")

            print(f"Transcribing: {filename}")
            duration_s = self.convert_to_16k_mono(in_path, wav_path)

            start = time.time()
            result = self.model.transcribe(wav_path, language=self.language)
            elapsed = round(time.time() - start, 2)

            text = result["text"].strip()
            detected_lang = result.get("language", self.language)

            txt_path = os.path.join(transcripts_dir, f"{track_id}.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text)

            rows.append({
                "track_id": track_id,
                "duration_s": duration_s,
                "detected_language": detected_lang,
                "model_size": self.model_size,
                "processing_time_s": elapsed,
            })

        df = pd.DataFrame(rows)
        df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
        print(f"Saved transcripts summary to {summary_csv}")
        return df
