"""End-to-end demo against the running distrebute stack.

Assumes `docker compose up` has been started and all five services are
healthy. Walks through a realistic flow:

  1. Index a few videos into semantic-search
  2. Auto-tag a transcript via video-understanding
  3. Detect chapters from pre-embedded chunks
  4. Run AI-generated-content heuristic on suspicious metadata
  5. Get recommendations for a user
  6. Predict watch-time and churn
  7. Compute creator-fairness score
  8. Ask the transparency service to explain a recommendation

Usage:
    pip install httpx
    python scripts/demo_end_to_end.py
"""

from __future__ import annotations

import json
import time

import httpx

BASE = {
    "rec":     "http://localhost:8001",
    "vu":      "http://localhost:8002",
    "search":  "http://localhost:8003",
    "engage":  "http://localhost:8004",
    "trans":   "http://localhost:8005",
}


def hr(title: str) -> None:
    bar = "─" * 72
    print(f"\n{bar}\n  {title}\n{bar}")


def wait_for_health(client: httpx.Client) -> None:
    hr("Waiting for /health on all services")
    for name, url in BASE.items():
        for attempt in range(30):
            try:
                r = client.get(f"{url}/health", timeout=2.0)
                if r.status_code == 200:
                    print(f"  {name:7s} {url}  →  {r.json()}")
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"{name} at {url} never became healthy")


def main() -> None:
    with httpx.Client(timeout=30.0) as c:
        wait_for_health(c)

        # 1. Index a few documents into semantic-search ----------------------
        hr("1. Index videos into semantic-search")
        docs = [
            {"doc_id": "vid_001", "text": "Cooking authentic biryani at home"},
            {"doc_id": "vid_002", "text": "Python FastAPI tutorial for beginners"},
            {"doc_id": "vid_003", "text": "Deep learning watch-time prediction with DCN-v2"},
            {"doc_id": "vid_004", "text": "Tamil short film about a fisherman family"},
            {"doc_id": "vid_005", "text": "Best vegetarian recipes from South India"},
        ]
        r = c.post(f"{BASE['search']}/index/batch", json={"docs": docs})
        print(f"  Indexed: {r.json()}")

        # 2. Hybrid search ---------------------------------------------------
        hr("2. Cross-lingual hybrid search")
        for q in ["south indian food", "machine learning python", "fisherman story"]:
            r = c.get(f"{BASE['search']}/search", params={"q": q, "top_k": 3})
            print(f"  q='{q}'  →  {r.json()['results']}")

        # 3. Auto-tag from transcript ----------------------------------------
        hr("3. Auto-tag from transcript")
        transcript = (
            "In this video we will build a recommendation system using PyTorch. "
            "We will train a two-tower model and serve it with FastAPI. "
            "FastAPI makes serving PyTorch models extremely easy. "
            "Two-tower models are used by YouTube and Pinterest."
        )
        r = c.post(f"{BASE['vu']}/tags", json={"transcript": transcript, "top_k": 6})
        print(f"  tags: {r.json()}")

        # 4. Detect chapters from pre-embedded chunks ------------------------
        hr("4. Chapter detection from pre-embedded chunks")
        chunks = [
            {"start": 0.0,  "embedding": [1.0, 0.0, 0.0], "text": "intro to two-tower models"},
            {"start": 8.0,  "embedding": [0.95, 0.1, 0.05], "text": "user tower architecture"},
            {"start": 16.0, "embedding": [0.9, 0.0, 0.1],  "text": "item tower architecture"},
            {"start": 30.0, "embedding": [0.0, 1.0, 0.0],  "text": "training with in-batch negatives"},
            {"start": 45.0, "embedding": [0.0, 0.95, 0.05],"text": "the sampled softmax loss"},
            {"start": 60.0, "embedding": [0.0, 0.0, 1.0],  "text": "deploying with FAISS"},
            {"start": 75.0, "embedding": [0.05, 0.0, 0.95],"text": "HNSW index parameters"},
        ]
        r = c.post(
            f"{BASE['vu']}/chapters/from-chunks",
            json={"chunks": chunks, "end_time": 90.0, "min_chapter_seconds": 10.0},
        )
        print(f"  chapters: {json.dumps(r.json(), indent=2)}")

        # 5. AI-content detection -------------------------------------------
        hr("5. AI-generated-content heuristic")
        ai_input = {
            "transcript_word_count": 220,
            "transcript_sentence_count": 14,
            "transcript_filler_word_count": 0,
            "transcript_caption_exact_match_ratio": 1.0,
            "mean_frame_entropy": 5.2,
            "temporal_smoothness": 0.91,
            "face_consistency_dropouts": 4,
            "noise_floor_variance": 0.0001,
            "silence_phoneme_ratio": 0.45,
        }
        r = c.post(f"{BASE['vu']}/ai-detect", json=ai_input)
        print(f"  → {json.dumps(r.json(), indent=2)}")

        # 6. Recommendations + score ----------------------------------------
        hr("6. Recommendations for a user (two-tower + MMR)")
        r = c.get(f"{BASE['rec']}/recommend/user_sree", params={"top_k": 5, "diversity": 0.3})
        print(f"  → {json.dumps(r.json(), indent=2)}")

        # 7. Watch-time prediction ------------------------------------------
        hr("7. Watch-time prediction (DCN-v2)")
        r = c.post(
            f"{BASE['engage']}/predict-watch-time",
            json={
                "user_id": "user_sree",
                "video_id": "vid_002",
                "category": 7,
                "device_kind": 2,
                "dense_features": [0.5, -0.2, 1.1, 0.0, 0.3, 0.0, 0.0, 0.0],
            },
        )
        print(f"  → {r.json()}")

        # 8. Churn prediction -----------------------------------------------
        hr("8. Churn prediction (LightGBM)")
        r = c.post(
            f"{BASE['engage']}/predict-churn",
            json={"features": [3.5, -1.2, 0.4, 0.1, -0.5, -0.8, 0.6]},
        )
        print(f"  → {r.json()}")

        # 9. Creator fairness -----------------------------------------------
        hr("9. Creator-fairness score (small high-quality creator)")
        r = c.post(
            f"{BASE['engage']}/creator-fairness",
            json={
                "creator_id": "creator_42",
                "total_videos": 18,
                "median_views_per_video": 180.0,
                "completion_rate": 0.74,
                "return_viewer_rate": 0.41,
                "avg_comment_quality": 0.85,
                "account_age_days": 110,
                "category_median_views": 12_000.0,
            },
        )
        print(f"  → {json.dumps(r.json(), indent=2)}")

        # 10. Transparency: explain a recommendation ------------------------
        hr("10. Explain a recommendation (the YouTube-lacks API)")
        r = c.post(
            f"{BASE['trans']}/explain",
            json={
                "user_id": "user_sree",
                "item_id": "vid_002",
                "user_interest_tags": ["python", "ml", "tutorial"],
                "user_language": "en",
                "video": {
                    "item_id": "vid_002",
                    "tags": ["python", "fastapi", "tutorial"],
                    "language": "en",
                    "duration_seconds": 900,
                    "creator_followers": 1200,
                    "age_hours": 18.0,
                    "views": 340,
                },
            },
        )
        print(f"  → {json.dumps(r.json(), indent=2)}")

        # 11. Optimal upload window -----------------------------------------
        hr("11. Optimal upload window (creator predictive analytics)")
        hours = [1.0] * 24
        hours[19] = 8.5
        hours[20] = 9.2
        hours[21] = 7.0
        r = c.post(f"{BASE['engage']}/optimal-upload", json={"watch_time_by_hour": hours})
        print(f"  → {r.json()}")


if __name__ == "__main__":
    main()
