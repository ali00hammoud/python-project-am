import os

# Always work inside this project folder, even if VS Code starts in a parent folder.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from models import configure_logging, run_pipeline, set_seed

# 1. Paste your Facebook post URL(s) here (comments)
URLS: list[str] = [
    "https://www.facebook.com/share/p/1A6aQqvuvs/",
]

# 2. Public Arabic Facebook video/reel links for the speech step (30 s to 5 min)
VIDEO_URLS: list[str] = [
    "https://www.facebook.com/reel/1163253656636633",
    "https://www.facebook.com/reel/1482281080781925",
    "https://www.facebook.com/reel/1605629024386948",
    "https://www.facebook.com/reel/2683701282066398",
    "https://www.facebook.com/reel/4554620648139324",
]

# 3. Public Facebook pages/posts used to download candidate images.
#    YOLO keeps only images with at least MIN_OBJECTS distinct objects.
IMAGE_URLS: list[str] = [
    "https://www.facebook.com/share/p/1A6aQqvuvs/",
    "https://www.facebook.com/AtlasGeoHstry",
    "https://www.facebook.com/FRANCE24.Arabic",
    "https://www.facebook.com/dw.arabic",
    "https://www.facebook.com/natgeo",
    "https://www.facebook.com/tasty",
    "https://www.facebook.com/ikea",
    "https://www.facebook.com/starbucks",
    "https://www.facebook.com/airbnb",
    "https://www.facebook.com/visitdubai",
    "https://www.facebook.com/wholefoods",
    "https://www.facebook.com/nespresso",
    "https://www.facebook.com/chobani",
    "https://www.facebook.com/dominos",
    "https://www.facebook.com/burgerking",
    "https://www.facebook.com/subway",
]

# 4. Optional settings
MAX_COMMENTS = 600
MAX_IMAGES = 10
MIN_OBJECTS = 3
WHISPER_MODEL = "small"
SCRAPE_NEW_DATA = False  # Set to True to download new data (uses Apify credits)
DOWNLOAD_AUDIO = True    # Used only when SCRAPE_NEW_DATA is True

if __name__ == "__main__":
    configure_logging()
    set_seed()
    run_pipeline(
        urls=URLS,
        video_urls=VIDEO_URLS,
        image_urls=IMAGE_URLS,
        max_comments=MAX_COMMENTS,
        max_images=MAX_IMAGES,
        scrape_new_data=SCRAPE_NEW_DATA,
        whisper_model=WHISPER_MODEL,
        min_objects=MIN_OBJECTS,
        download_audio=DOWNLOAD_AUDIO,
    )
