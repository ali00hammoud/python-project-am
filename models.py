import os
import re
import json
from contextlib import contextmanager
from dataclasses import dataclass, asdict

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
import torch
from apify_client import ApifyClient
from dotenv import load_dotenv
from transformers import AutoTokenizer, pipeline
from ultralytics import YOLO

load_dotenv()

SENTIMENT_EMOJIS = {
    "positive": "😊",
    "negative": "😠",
    "neutral": "😐",
}

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
_CLASS_CACHE = {}


@contextmanager
def _allow_legacy_yolo_load():
    """Temporarily force weights_only=False for legacy PyTorch checkpoints."""
    prev_env = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    orig_load = torch.load

    def _compat_load(*args, **kwargs):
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

def _read_image(path):
    """Read an image safely on Windows (including non-ASCII paths)."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_image(path, img):
    """Write an image safely on Windows (including non-ASCII paths)."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"Could not encode image: {path}")
    buf.tofile(path)


def _has_comments(csv_path):
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return False
    try:
        df = pd.read_csv(csv_path, nrows=1)
        return (not df.empty) and ("text" in df.columns)
    except (pd.errors.EmptyDataError, UnicodeDecodeError):
        return False


def _list_images(input_dir):
    if not os.path.isdir(input_dir):
        return []
    return sorted(
        f for f in os.listdir(input_dir)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    )


@dataclass
class DetectedObject:
    label: str
    confidence: float
    bbox: tuple
    color: str
    size: str
    position: str

    def __repr__(self):
        return (
            f"{self.__class__.__name__}({self.label}, "
            f"{self.color}, {self.size}, {self.position}, {self.confidence:.2f})"
        )

    def to_dict(self):
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d


def make_class(label):
    """Dynamically create a subclass of DetectedObject named after the label."""
    name = "".join(p.capitalize() for p in re.split(r"[\s_\-]+", str(label)) if p) or "Item"
    if name not in _CLASS_CACHE:
        _CLASS_CACHE[name] = type(name, (DetectedObject,), {})
    return _CLASS_CACHE[name]


class DataScraper:
    def __init__(self, token=None, comments_actor_id=None):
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

    def _dataset_id(self, run):
        if run is None:
            raise RuntimeError("Apify actor run returned no result.")
        if hasattr(run, "default_dataset_id"):
            return run.default_dataset_id
        return run["defaultDatasetId"]

    def _clean_urls(self, urls):
        if isinstance(urls, str):
            urls = [urls]
        cleaned = []
        seen = set()
        for u in urls:
            u = (u or "").strip()
            if u and u.startswith(("http://", "https://")) and u not in seen:
                cleaned.append(u)
                seen.add(u)
        return cleaned

    def clean_arabic(self, text):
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

    def scrape(self, urls, max_comments=600, raw_csv="data/comments_raw.csv", output_csv="data/comments.csv"):
        valid_urls = self._clean_urls(urls)
        if not valid_urls:
            print("No valid URLs provided. Skipping comment scraping.")
            return pd.DataFrame()

        os.makedirs(os.path.dirname(output_csv) or "data", exist_ok=True)
        print(f"Scraping comments using '{self.comments_actor_id}'...")

        run = self.client.actor(self.comments_actor_id).call(
            run_input={
                "startUrls": [{"url": u} for u in valid_urls],
                "resultsLimit": max_comments,
            }
        )
        items = list(self.client.dataset(self._dataset_id(run)).iterate_items())

        raw_rows = []
        clean_rows = []
        seen_users = {}

        for i, item in enumerate(items, start=1):
            if item.get("error"):
                print(f"Warning from scraper: {item.get('error')} ({item.get('inputUrl', '')})")
                continue

            raw_text = item.get("text") or item.get("commentText") or ""
            author = item.get("profileName") or item.get("authorName") or "unknown"
            if author not in seen_users:
                seen_users[author] = f"user_{len(seen_users) + 1:03d}"

            comment_id = item.get("commentId") or item.get("id") or f"c_{i:04d}"
            post_id = item.get("postId") or ""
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
            clean_df = clean_df.drop_duplicates(subset=["text"]).head(max_comments).reset_index(drop=True)
        clean_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

        print(f"Saved {len(raw_df)} raw comments to {raw_csv}")
        print(f"Saved {len(clean_df)} cleaned comments to {output_csv}")
        return clean_df

    def _extract_image_url(self, media_item):
        photo_img = media_item.get("photo_image") or {}
        if isinstance(photo_img, dict) and photo_img.get("uri"):
            return photo_img["uri"]
        image_obj = media_item.get("image") or {}
        if isinstance(image_obj, dict) and image_obj.get("uri"):
            return image_obj["uri"]
        if media_item.get("thumbnail"):
            return media_item["thumbnail"]
        return None

    def scrape_media(self, urls, max_images=10, output_dir="data/images"):
        valid_urls = self._clean_urls(urls)
        if not valid_urls or max_images <= 0:
            print("No valid URLs or max_images <= 0. Skipping image scraping.")
            return 0

        os.makedirs(output_dir, exist_ok=True)
        print("Scraping post images using 'apify/facebook-posts-scraper'...")

        run = self.client.actor("apify/facebook-posts-scraper").call(
            run_input={
                "startUrls": [{"url": u} for u in valid_urls],
                "resultsLimit": 30,
            }
        )
        posts = list(self.client.dataset(self._dataset_id(run)).iterate_items())

        headers = {"User-Agent": "Mozilla/5.0"}
        img_count = 0
        seen_img_urls = set()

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
                    r = requests.get(img_url, headers=headers, timeout=15)
                    if r.status_code != 200 or len(r.content) < 5000:
                        continue
                    arr = np.frombuffer(r.content, dtype=np.uint8)
                    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if decoded is None:
                        continue
                    img_count += 1
                    path = os.path.join(output_dir, f"img_{img_count:02d}.jpg")
                    _write_image(path, decoded)
                    print(f"Downloaded {path}")
                except Exception as e:
                    print(f"Image failed: {e}")

        if img_count == 0:
            print(
                "No images downloaded from Facebook URL(s). "
                "Note: /share/ links and private posts may not return media; "
                "you can also place .jpg/.png/.webp files directly into data/images/."
            )
        else:
            print(f"Done media: {img_count} image(s) saved to {output_dir}.")
        return img_count


class ArabicTextAnalyzer:
    def __init__(self, batch_size=16):
        self.batch_size = batch_size
        self.device = 0 if torch.cuda.is_available() else -1
        self.sent_model = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"
        self.ner_model = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"

        with _allow_legacy_yolo_load():
            self.sent_tok = AutoTokenizer.from_pretrained(self.sent_model)
            self.sent_pipe = pipeline(
                "text-classification",
                model=self.sent_model,
                tokenizer=self.sent_tok,
                device=self.device,
            )

            self.ner_tok = AutoTokenizer.from_pretrained(self.ner_model)
            self.ner_pipe = pipeline(
                "token-classification",
                model=self.ner_model,
                tokenizer=self.ner_tok,
                aggregation_strategy="simple",
                device=self.device,
            )

    def _truncate(self, text, tokenizer):
        ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=480)
        return tokenizer.decode(ids, skip_special_tokens=True).strip() or text[:400]

    def _save_sentiment_chart(self, df, chart_path):
        order = ["positive", "neutral", "negative"]
        counts = df["sentiment"].value_counts()
        labels = [lbl for lbl in order if lbl in counts.index] + [
            lbl for lbl in counts.index if lbl not in order
        ]
        values = [int(counts[lbl]) for lbl in labels]
        color_map = {"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"}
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
        input_csv="data/comments.csv",
        output_csv="outputs/text_results.csv",
        chart_path="outputs/sentiment_distribution.png",
    ):
        if not os.path.exists(input_csv) or os.path.getsize(input_csv) == 0:
            print(f"Missing or empty {input_csv}. Skipping Arabic text analysis.")
            return None

        try:
            df = pd.read_csv(input_csv)
        except pd.errors.EmptyDataError:
            print(f"No data found in {input_csv}. Skipping Arabic text analysis.")
            return None

        if df.empty or "text" not in df.columns:
            print(f"No comments found in {input_csv}. Skipping Arabic text analysis.")
            return None

        df["text"] = df["text"].fillna("").astype(str)
        df = df[df["text"].str.strip() != ""].reset_index(drop=True)
        if df.empty:
            print(f"All rows in {input_csv} are empty. Skipping Arabic text analysis.")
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

        rows = []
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
                label = str(s_pred.get("label", "neutral")).lower()
                score = round(float(s_pred.get("score", 0.0)), 4)
                emoji = SENTIMENT_EMOJIS.get(label, "")

                clean_ents = []
                for e in ents or []:
                    word = str(e.get("word", "")).strip()
                    etype = str(e.get("entity_group", e.get("entity", ""))).strip()
                    if word:
                        clean_ents.append(f"{word} ({etype})" if etype else word)

                rows.append({
                    "comment_id": cid,
                    "raw_text": raw_t,
                    "text": txt,
                    "sentiment": label,
                    "emoji": emoji,
                    "sentiment_score": score,
                    "entities": "; ".join(clean_ents),
                })

        out_df = pd.DataFrame(rows)
        out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
        self._save_sentiment_chart(out_df, chart_path)

        print(f"Saved {len(out_df)} analyzed comments to {output_csv}")
        print(f"Saved sentiment chart to {chart_path}")
        return out_df


class ImageObjectDetector:
    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.25):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        with _allow_legacy_yolo_load():
            self.model = YOLO(model_path)

    def _get_color(self, crop):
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
            best_color = max(color_counts, key=color_counts.get)
            if color_counts[best_color] > 0:
                return best_color

        return max(counts, key=counts.get)

    def _get_size(self, bbox, img_shape):
        img_h, img_w = img_shape[:2]
        x1, y1, x2, y2 = bbox
        area_ratio = ((x2 - x1) * (y2 - y1)) / max(1.0, float(img_w * img_h))
        if area_ratio < 0.05:
            return "small"
        if area_ratio < 0.25:
            return "medium"
        return "large"

    def _get_position(self, bbox, img_shape):
        img_h, img_w = img_shape[:2]
        x1, y1, x2, y2 = bbox
        cx = ((x1 + x2) / 2.0) / max(1.0, float(img_w))
        cy = ((y1 + y2) / 2.0) / max(1.0, float(img_h))

        horiz = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
        vert = "top" if cy < 1 / 3 else ("bottom" if cy > 2 / 3 else "middle")

        if vert == "middle" and horiz == "center":
            return "center"
        return f"{vert}-{horiz}"

    def _draw_label(self, img, x1, y1, tag):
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

    def run(
        self,
        input_dir="data/images",
        output_json="outputs/image_objects.json",
        annotated_dir="outputs/annotated",
    ):
        files = _list_images(input_dir)
        if not files:
            print(f"No images found in {input_dir}. Skipping image detection.")
            return {}

        os.makedirs(os.path.dirname(output_json) or "outputs", exist_ok=True)
        os.makedirs(annotated_dir, exist_ok=True)

        all_results = {}
        total_objects = 0

        for fname in files:
            in_path = os.path.join(input_dir, fname)
            img = _read_image(in_path)
            if img is None:
                print(f"Could not read image: {in_path}")
                continue

            img_h, img_w = img.shape[:2]
            annotated = img.copy()
            detected = []

            results = self.model.predict(img, conf=self.conf_threshold, verbose=False)
            for res in results:
                names = res.names
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    label = str(names.get(cls_id, f"class_{cls_id}"))
                    conf = round(float(box.conf[0].item()), 4)
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(img_w, x2), min(img_h, y2)

                    crop = img[y1:y2, x1:x2]
                    color = self._get_color(crop)
                    size = self._get_size((x1, y1, x2, y2), img.shape)
                    position = self._get_position((x1, y1, x2, y2), img.shape)

                    cls = make_class(label)
                    obj = cls(
                        label=label,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        color=color,
                        size=size,
                        position=position,
                    )
                    detected.append(obj.to_dict())
                    total_objects += 1

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 150, 0), 2)
                    tag = f"{obj.label} ({obj.color}, {obj.size}, {obj.position}) {obj.confidence:.2f}"
                    self._draw_label(annotated, x1, y1, tag)

            out_img_path = os.path.join(annotated_dir, fname)
            _write_image(out_img_path, annotated)
            all_results[fname] = detected
            print(f"{fname}: detected {len(detected)} object(s)")

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

        print(f"Saved {total_objects} object(s) across {len(all_results)} image(s) to {output_json}")
        print(f"Saved annotated images to {annotated_dir}/")
        return all_results


def run_pipeline(
    urls,
    max_comments=600,
    max_images=10,
    scrape_new_data=True,
    batch_size=16,
    conf_threshold=0.25,
    yolo_model="yolov8n.pt",
):
    """Run the full pipeline: scrape -> Arabic sentiment/NER -> YOLO object detection."""
    if isinstance(urls, str):
        urls = [urls]

    if scrape_new_data:
        scraper = DataScraper()
        scraper.scrape(urls, max_comments=max_comments)
        scraper.scrape_media(urls, max_images=max_images)
    else:
        print("Skipping scraping. Using existing files in data/.")

    comments_csv = "data/comments.csv"
    images_dir = "data/images"

    if _has_comments(comments_csv):
        text_df = ArabicTextAnalyzer(batch_size=batch_size).run(
            comments_csv,
            "outputs/text_results.csv",
            "outputs/sentiment_distribution.png",
        )
    else:
        print(f"No comments found in {comments_csv}. Skipping text model loading.")
        text_df = None

    if _list_images(images_dir):
        image_results = ImageObjectDetector(
            model_path=yolo_model,
            conf_threshold=conf_threshold,
        ).run(
            images_dir,
            "outputs/image_objects.json",
            "outputs/annotated",
        )
    else:
        print(f"No images found in {images_dir}. Skipping YOLO model loading.")
        image_results = {}

    print("\nDone!")
    if text_df is not None:
        print("  - outputs/text_results.csv")
        print("  - outputs/sentiment_distribution.png")
    if image_results:
        print("  - outputs/image_objects.json")
        print("  - outputs/annotated/")
