# ============================================
# src/youtube_fetcher.py
# Fetches YouTube comments using YouTube Data API v3
# ============================================

import os
import re
import time
import pandas as pd
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from dotenv import load_dotenv

load_dotenv()

class YouTubeCommentFetcher:
    """
    Fetches comments from YouTube videos using the YouTube Data API v3.
    
    Setup:
        1. Go to https://console.developers.google.com/
        2. Create a new project
        3. Enable "YouTube Data API v3"
        4. Create credentials (API Key)
        5. Copy the API key to your .env file
    """

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("YOUTUBE_API_KEY")
        if not self.api_key or self.api_key == "your_youtube_api_key_here":
            raise ValueError(
                "YouTube API Key not found!\n"
                "1. Get your key from https://console.developers.google.com/\n"
                "2. Add YOUTUBE_API_KEY=your_key in .env file"
            )
        self.youtube = build("youtube", "v3", developerKey=self.api_key)

    def extract_video_id(self, url_or_id: str) -> str:
        """
        Extracts video ID from a YouTube URL or returns it directly.
        
        Supports:
            - https://www.youtube.com/watch?v=VIDEO_ID
            - https://youtu.be/VIDEO_ID
            - VIDEO_ID (direct)
        """
        patterns = [
            r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})",
        ]
        for pattern in patterns:
            match = re.search(pattern, url_or_id)
            if match:
                return match.group(1)
        # Assume it's already a video ID
        if len(url_or_id) == 11:
            return url_or_id
        raise ValueError(f"Cannot extract video ID from: {url_or_id}")

    def fetch_comments(self, video_url: str, max_comments: int = 500) -> pd.DataFrame:
        """
        Fetches top-level comments from a YouTube video.

        Args:
            video_url: YouTube video URL or video ID
            max_comments: Maximum number of comments to fetch (default 500)

        Returns:
            DataFrame with columns: comment_id, author, comment, likes, published_at
        """
        video_id = self.extract_video_id(video_url)
        print(f"[INFO] Fetching comments for video ID: {video_id}")

        comments = []
        next_page_token = None

        try:
            while len(comments) < max_comments:
                # Fetch a page of comments
                request = self.youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=min(100, max_comments - len(comments)),
                    pageToken=next_page_token,
                    textFormat="plainText",
                    order="relevance"
                )
                response = request.execute()

                for item in response.get("items", []):
                    snippet = item["snippet"]["topLevelComment"]["snippet"]
                    comments.append({
                        "comment_id": item["id"],
                        "author": snippet.get("authorDisplayName", "Unknown"),
                        "comment": snippet.get("textDisplay", ""),
                        "likes": snippet.get("likeCount", 0),
                        "published_at": snippet.get("publishedAt", ""),
                        "video_id": video_id,
                    })

                next_page_token = response.get("nextPageToken")
                if not next_page_token:
                    break

                time.sleep(0.5)  # Rate limit safety

        except HttpError as e:
            print(f"[ERROR] YouTube API error: {e}")
            if "commentsDisabled" in str(e):
                print("[WARNING] Comments are disabled for this video.")
            raise

        df = pd.DataFrame(comments)
        print(f"[INFO] Fetched {len(df)} comments successfully.")
        return df

    def fetch_multiple_videos(self, video_urls: list, max_per_video: int = 200) -> pd.DataFrame:
        """Fetch comments from multiple videos and combine into one DataFrame."""
        all_dfs = []
        for url in video_urls:
            try:
                df = self.fetch_comments(url, max_comments=max_per_video)
                all_dfs.append(df)
            except Exception as e:
                print(f"[WARNING] Skipping {url}: {e}")
        
        if not all_dfs:
            raise ValueError("No comments fetched from any video!")
        
        combined = pd.concat(all_dfs, ignore_index=True)
        combined.drop_duplicates(subset="comment_id", inplace=True)
        print(f"[INFO] Total combined comments: {len(combined)}")
        return combined

    def save_comments(self, df: pd.DataFrame, filename: str = "data/raw_comments.csv"):
        """Save fetched comments to CSV."""
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        df.to_csv(filename, index=False, encoding="utf-8-sig")
        print(f"[INFO] Comments saved to: {filename}")


# ─── Demo / Quick Test ───────────────────────────────────────────────────────
if __name__ == "__main__":
    fetcher = YouTubeCommentFetcher()
    
    # Replace with any YouTube video URL
    video_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    
    df = fetcher.fetch_comments(video_url, max_comments=100)
    print(df.head())
    fetcher.save_comments(df, "data/raw_comments.csv")
