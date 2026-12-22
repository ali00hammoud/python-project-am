import argparse
import os
<<<<<<< HEAD
import torch

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
_orig_load = torch.load
def _safe_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_load(*args, **kwargs)
torch.load = _safe_load
=======
>>>>>>> c0fa37e36ccbe70e0eb6767c9e9a334165061e91

from models import DataScraper, ArabicTextAnalyzer, ImageObjectDetector, SpeechTranscriber


def main():
<<<<<<< HEAD
    scraper = DataScraper()
    scraper.scrape(("https://www.facebook.com/share/1ETuo8SBEd",), max_comments=20)

    if os.path.exists("data/comments.csv"):
        try:
            text_analyzer = ArabicTextAnalyzer(batch_size=16)
            text_analyzer.run("data/comments.csv", "outputs/text_results.csv")
        except Exception as e:
            print(f"Skipping text analysis due to error: {e}")
    else:
        print("Skipping text: data/comments.csv not found")
=======
    parser = argparse.ArgumentParser(
        description="Project 1 pipeline: Apify + AraBERT + YOLO + Whisper"
    )
    parser.add_argument(
        "--scrape",
        nargs="+",
        metavar="URL",
        help="Post URLs to scrape with Apify before analysis",
    )
    parser.add_argument("--max-comments", type=int, default=100)
    parser.add_argument("--skip-text", action="store_true")
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--skip-speech", action="store_true")
    args = parser.parse_args()

    if args.scrape:
        scraper = DataScraper()
        scraper.scrape(args.scrape, max_comments=args.max_comments)
>>>>>>> c0fa37e36ccbe70e0eb6767c9e9a334165061e91

    if not args.skip_text:
        if os.path.exists("data/comments.csv"):
            text_analyzer = ArabicTextAnalyzer(batch_size=16)
            text_analyzer.run("data/comments.csv", "outputs/text_results.csv")
        else:
            print("Skipping text: data/comments.csv not found")

    if not args.skip_images:
        if os.path.exists("data/images") and os.listdir("data/images"):
            detector = ImageObjectDetector()
            detector.run("data/images", "outputs/image_objects.json", "outputs/annotated")
        else:
            print("Skipping images: data/images is empty")

    if not args.skip_speech:
        if os.path.exists("data/audio") and os.listdir("data/audio"):
            if not any(
                f.lower().endswith((".mp3", ".wav", ".m4a", ".ogg", ".mp4"))
                for f in os.listdir("data/audio")
            ):
                print("Skipping speech: no audio files in data/audio")
            else:
                transcriber = SpeechTranscriber()
                transcriber.run("data/audio", "outputs/transcripts", "outputs/transcripts.csv")
        else:
            print("Skipping speech: data/audio is empty")

    print("Done!")


if __name__ == "__main__":
    main()
