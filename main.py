import os
import torch

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
_orig_load = torch.load
def _safe_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_load(*args, **kwargs)
torch.load = _safe_load

from models import DataScraper, ArabicTextAnalyzer, ImageObjectDetector, SpeechTranscriber


def main():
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

    if os.path.exists("data/images") and os.listdir("data/images"):
        detector = ImageObjectDetector()
        detector.run("data/images", "outputs/image_objects.json", "outputs/annotated")
    else:
        print("Skipping images: data/images is empty")

    if os.path.exists("data/audio") and os.listdir("data/audio"):
        transcriber = SpeechTranscriber()
        transcriber.run("data/audio", "outputs/transcripts", "outputs/transcripts.csv")
    else:
        print("Skipping speech: data/audio is empty")

    print("Done!")


if __name__ == "__main__":
    main()
