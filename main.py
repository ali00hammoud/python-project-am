from models import run_pipeline

# 1. Paste your Facebook URL(s) here
URLS = [
    "https://www.facebook.com/share/p/1A6aQqvuvs/",
]

# 2. Optional settings
MAX_COMMENTS = 600
MAX_IMAGES = 10
SCRAPE_NEW_DATA = True  # Set to False to re-analyze existing files in data/

if __name__ == "__main__":
    run_pipeline(
        urls=URLS,
        max_comments=MAX_COMMENTS,
        max_images=MAX_IMAGES,
        scrape_new_data=SCRAPE_NEW_DATA,
    )