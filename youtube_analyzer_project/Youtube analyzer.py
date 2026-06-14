import os
import re
import sys
import time
import random
import logging
from functools import lru_cache
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from youtube_transcript_api import YouTubeTranscriptApi
from google import genai
from google.genai.errors import APIError


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

VIDEO_ID_PATTERN = re.compile(r"(?:v=|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]{11})(?:\?|&|$)")


def load_api_keys():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    load_dotenv(dotenv_path=env_path)
    youtube_api_key = os.getenv("YOUTUBE_API_KEY", "").strip().replace('"', "").replace("'", "")
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip().replace('"', "").replace("'", "")

    if not youtube_api_key:
        print("Error: YOUTUBE_API_KEY is missing. Please add it to your .env file.")
        sys.exit(1)

    if not gemini_api_key:
        print("Error: GEMINI_API_KEY is missing. Please add it to your .env file.")
        sys.exit(1)

    return youtube_api_key, gemini_api_key


def extract_video_id(url):
    match = VIDEO_ID_PATTERN.search(url)
    return match.group(1) if match else None


def get_video_metadata(youtube, video_id):
    try:
        request = youtube.videos().list(part="snippet,statistics", id=video_id)
        response = request.execute()
    except HttpError as e:
        print("Error: YouTube API request failed.")
        print(e)
        sys.exit(1)

    items = response.get("items", [])
    if not items:
        print("Error: Video not found or is private.")
        sys.exit(1)

    video_data = items[0]
    return {
        "title": video_data["snippet"].get("title", "(No title)"),
        "views": video_data["statistics"].get("viewCount", "0"),
        "description": video_data["snippet"].get("description", "(No description)"),
    }


@lru_cache(maxsize=128)
def get_transcript(video_id):
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        # join once, avoid repeated concatenation
        return " ".join(element["text"] for element in transcript_list)
    except Exception:
        return "[No transcript available for this video]"


def _call_gemini_with_retries(gemini_client, prompt: str, models_to_try, max_attempts: int = 3, backoff_base: float = 2.0, max_backoff: int = 30):
    """Try multiple Gemini models with retries and exponential backoff.

    Returns the first successful response or raises the last encountered APIError.
    """
    last_error = None
    for model_name in models_to_try:
        for attempt in range(1, max_attempts + 1):
            try:
                logger.info("Trying Gemini model: %s (attempt %d/%d)", model_name, attempt, max_attempts)
                return gemini_client.models.generate_content(model=model_name, contents=prompt)
            except APIError as e:
                last_error = e
                wait = min(max_backoff, backoff_base ** (attempt - 1) + random.random())
                logger.warning("Model %s attempt %d failed: %s. Backing off %.1fs", model_name, attempt, type(e).__name__, wait)
                if attempt < max_attempts:
                    time.sleep(wait)
                else:
                    logger.info("Exhausted attempts for model %s, trying next model.", model_name)
                    break
    if last_error:
        raise last_error
    raise RuntimeError("No Gemini model was available to generate content.")


def analyze_video(title, views, description, transcript, gemini_client):
    prompt = (
        f"You are an expert video analyzer. Analyze the following YouTube video details and its full transcript to provide a summary.\n\n"
        f"--- VIDEO METADATA ---\nTitle: {title}\nViews: {views}\nDescription: {description}\n\n"
        f"--- VIDEO TRANSCRIPT ---\n{transcript}\n\n"
        f"--- INSTRUCTIONS ---\nSummarize this YouTube video in 3-4 sentences based on its transcript and metadata.\n"
        f"Also, explicitly mention if its category is Educational, Entertainment, or Other.\n"
        f"Also, tell about how many views are there in the video, how many subscribers the creator has, and the number of likes."
    )

    models_to_try = [
        "gemini-2.5-flash",
        "gemini-flash-latest",
        "gemini-3.5-flash",
    ]

    return _call_gemini_with_retries(gemini_client, prompt, models_to_try, max_attempts=3, backoff_base=2.0, max_backoff=30)


def main():
    youtube_api_key, gemini_api_key = load_api_keys()
    client = genai.Client(api_key=gemini_api_key)

    url = input("Enter URL: ")
    video_id = extract_video_id(url)

    if not video_id:
        print("Error: Could not extract a valid YouTube Video ID from the provided URL.")
        sys.exit(1)

    youtube = build("youtube", "v3", developerKey=youtube_api_key, cache_discovery=False)
    metadata = get_video_metadata(youtube, video_id)

    print("Fetching video transcript...")
    transcript = get_transcript(video_id)

    print("Analyzing with Gemini...")
    try:
        gemini_response = analyze_video(
            metadata["title"],
            metadata["views"],
            metadata["description"],
            transcript,
            client,
        )

        print("\n--- ANALYSIS RESULT ---")
        print(gemini_response.text.strip())
    except APIError as e:
        print("Error: Gemini API request failed.")
        print(e)
        sys.exit(1)


if __name__ == "__main__":
    main()