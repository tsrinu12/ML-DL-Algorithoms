"""Tier 5 integration test — spawn each service for real and exercise it.

Boots every service with `uvicorn` in a subprocess on its own port,
waits for /health, runs a battery of HTTP requests including the
cross-service path (transparency → recommendation), then tears down.

We deliberately don't exercise endpoints that need torch / faiss /
whisper / sentence-transformers / lightgbm — those are gated behind
lazy loaders and tested via Tier 4 boot smoke. The point of this tier
is wiring: routes, pydantic schemas, service-to-service HTTP, error
shapes.

Usage:
    pip install fastapi uvicorn pydantic httpx
    python scripts/integration_test.py
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Iterator

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PORTS = {
    "recommendation":       8101,
    "video-understanding":  8102,
    "semantic-search":      8103,
    "engagement":           8104,
    "transparency":         8105,
}


@contextmanager
def spawn_services() -> Iterator[dict[str, subprocess.Popen]]:
    procs: dict[str, subprocess.Popen] = {}
    try:
        for name, port in PORTS.items():
            cwd = os.path.join(ROOT, "services", name)
            env = os.environ.copy()
            # Wire transparency to recommendation at the right port
            env["RECOMMENDATION_URL"] = f"http://127.0.0.1:{PORTS['recommendation']}"
            # Silence uvicorn access logs so output is readable
            cmd = [
                sys.executable, "-m", "uvicorn", "app.main:app",
                "--host", "127.0.0.1",
                "--port", str(port),
                "--log-level", "warning",
            ]
            log_path = f"/tmp/distrebute-{name}.log"
            log_fh = open(log_path, "w")
            p = subprocess.Popen(
                cmd, cwd=cwd, env=env, stdout=log_fh, stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
            procs[name] = p
        yield procs
    finally:
        for name, p in procs.items():
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                p.wait(timeout=5)
            except Exception:
                pass


def wait_for_all_health(client: httpx.Client, timeout_s: float = 25.0) -> None:
    deadline = time.time() + timeout_s
    waiting = set(PORTS)
    while waiting and time.time() < deadline:
        for name in list(waiting):
            try:
                r = client.get(f"http://127.0.0.1:{PORTS[name]}/health", timeout=1.0)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    waiting.remove(name)
            except httpx.HTTPError:
                pass
        if waiting:
            time.sleep(0.3)
    if waiting:
        # dump tail of log files for debugging
        for name in waiting:
            print(f"--- /tmp/distrebute-{name}.log (tail) ---")
            try:
                with open(f"/tmp/distrebute-{name}.log") as f:
                    print(f.read()[-2000:])
            except Exception:
                pass
        raise RuntimeError(f"services never became healthy: {sorted(waiting)}")


# ----------------------------------------------------------------- checks
def check(name: str, ok: bool, detail: str = "") -> tuple[str, bool, str]:
    return (name, ok, detail)


def run_checks(client: httpx.Client) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    # 1. All five /health -------------------------------------------------
    for name, port in PORTS.items():
        try:
            r = client.get(f"http://127.0.0.1:{port}/health")
            ok = r.status_code == 200 and r.json().get("status") == "ok"
            results.append(check(f"{name}: GET /health", ok, str(r.json())))
        except Exception as e:
            results.append(check(f"{name}: GET /health", False, repr(e)))

    # 2. Recommendation /content-score (pure-Python path) ----------------
    try:
        r = client.post(
            f"http://127.0.0.1:{PORTS['recommendation']}/content-score",
            json={
                "user_interest_tags": ["python", "ml"],
                "user_language": "en",
                "video": {
                    "item_id": "vid_42",
                    "tags": ["python", "fastapi", "tutorial"],
                    "language": "en",
                    "duration_seconds": 600,
                    "creator_followers": 800,
                    "age_hours": 12.0,
                    "views": 220,
                },
            },
        )
        ok = r.status_code == 200 and r.json()["score"] > 0
        b = r.json().get("breakdown", {})
        results.append(check("recommendation: POST /content-score", ok,
                             f"score={r.json().get('score', 0):.3f} keys={sorted(b)}"))
    except Exception as e:
        results.append(check("recommendation: POST /content-score", False, repr(e)))

    # 3. Video-understanding /tags ---------------------------------------
    try:
        r = client.post(
            f"http://127.0.0.1:{PORTS['video-understanding']}/tags",
            json={
                "transcript": (
                    "Today we discuss Python and FastAPI. FastAPI is fast. "
                    "Python is also fast for our use case. We use Python every day."
                ),
                "top_k": 5,
            },
        )
        body = r.json()
        ok = r.status_code == 200 and "python" in body["tags"]
        results.append(check("video-understanding: POST /tags", ok, str(body)))
    except Exception as e:
        results.append(check("video-understanding: POST /tags", False, repr(e)))

    # 4. Video-understanding /chapters/from-chunks -----------------------
    try:
        r = client.post(
            f"http://127.0.0.1:{PORTS['video-understanding']}/chapters/from-chunks",
            json={
                "chunks": [
                    {"start": 0.0,  "embedding": [1, 0, 0], "text": "intro"},
                    {"start": 10.0, "embedding": [1, 0, 0], "text": "more intro"},
                    {"start": 30.0, "embedding": [0, 1, 0], "text": "topic two"},
                    {"start": 60.0, "embedding": [0, 0, 1], "text": "topic three"},
                ],
                "end_time": 90.0,
                "min_chapter_seconds": 15.0,
            },
        )
        chapters = r.json()
        ok = r.status_code == 200 and len(chapters) >= 2
        results.append(check("video-understanding: POST /chapters/from-chunks",
                             ok, f"n_chapters={len(chapters)}"))
    except Exception as e:
        results.append(check("video-understanding: POST /chapters/from-chunks", False, repr(e)))

    # 5. Video-understanding /ai-detect ----------------------------------
    try:
        r = client.post(
            f"http://127.0.0.1:{PORTS['video-understanding']}/ai-detect",
            json={
                "transcript_word_count": 220, "transcript_sentence_count": 14,
                "transcript_filler_word_count": 0,
                "transcript_caption_exact_match_ratio": 1.0,
                "mean_frame_entropy": 5.0, "temporal_smoothness": 0.92,
                "face_consistency_dropouts": 4,
                "noise_floor_variance": 0.0001, "silence_phoneme_ratio": 0.5,
            },
        )
        body = r.json()
        ok = r.status_code == 200 and body["probability_ai"] > 0.5
        results.append(check("video-understanding: POST /ai-detect", ok,
                             f"prob={body.get('probability_ai', 0):.2f} label={body.get('label')}"))
    except Exception as e:
        results.append(check("video-understanding: POST /ai-detect", False, repr(e)))

    # 6. Semantic-search BM25 path (pure Python, no dense embedder needed) -
    try:
        # Use the bm25 endpoint directly so we don't trigger dense lazy-load
        # (which would need sentence-transformers downloaded). The dense
        # path is exercised in Docker / production, not here.
        r = client.get(
            f"http://127.0.0.1:{PORTS['semantic-search']}/search/bm25",
            params={"q": "machine learning"},
        )
        ok = r.status_code == 200 and r.json()["mode"] == "bm25"
        results.append(check("semantic-search: GET /search/bm25", ok,
                             f"results={len(r.json().get('results', []))} (empty index expected)"))
    except Exception as e:
        results.append(check("semantic-search: GET /search/bm25", False, repr(e)))

    # 7. Engagement /creator-fairness ------------------------------------
    try:
        r = client.post(
            f"http://127.0.0.1:{PORTS['engagement']}/creator-fairness",
            json={
                "creator_id": "c_demo", "total_videos": 18,
                "median_views_per_video": 200.0, "completion_rate": 0.7,
                "return_viewer_rate": 0.4, "avg_comment_quality": 0.85,
                "account_age_days": 120, "category_median_views": 10000.0,
            },
        )
        body = r.json()
        ok = r.status_code == 200 and body["score"] > 0
        results.append(check("engagement: POST /creator-fairness", ok,
                             f"score={body.get('score', 0):.3f}"))
    except Exception as e:
        results.append(check("engagement: POST /creator-fairness", False, repr(e)))

    # 8. Engagement /optimal-upload --------------------------------------
    try:
        hours = [1.0] * 24
        hours[20] = 9.0
        hours[21] = 8.5
        r = client.post(
            f"http://127.0.0.1:{PORTS['engagement']}/optimal-upload",
            json={"watch_time_by_hour": hours},
        )
        body = r.json()
        ok = r.status_code == 200 and body["start_hour"] == 20
        results.append(check("engagement: POST /optimal-upload", ok, str(body)))
    except Exception as e:
        results.append(check("engagement: POST /optimal-upload", False, repr(e)))

    # 9. Transparency /explain/from-breakdown ----------------------------
    try:
        r = client.post(
            f"http://127.0.0.1:{PORTS['transparency']}/explain/from-breakdown",
            json={
                "user_id": "user_sree", "item_id": "vid_42", "final_score": 0.81,
                "breakdown": {
                    "tag_overlap": 0.6, "freshness": 0.2,
                    "language_match": 0.1, "creator_fairness": 0.05,
                },
            },
        )
        body = r.json()
        ok = (
            r.status_code == 200
            and len(body["contributions"]) == 4
            and body["contributions"][0]["name"] == "tag_overlap"
            and body["contributions"][0]["user_actionable_hint"]
        )
        results.append(check("transparency: POST /explain/from-breakdown", ok,
                             f"top={body['contributions'][0]['name']}"))
    except Exception as e:
        results.append(check("transparency: POST /explain/from-breakdown", False, repr(e)))

    # 10. ⭐ Cross-service: transparency → recommendation ----------------
    try:
        r = client.post(
            f"http://127.0.0.1:{PORTS['transparency']}/explain",
            json={
                "user_id": "user_sree", "item_id": "vid_42",
                "user_interest_tags": ["python", "ml"],
                "user_language": "en",
                "video": {
                    "item_id": "vid_42",
                    "tags": ["python", "fastapi"],
                    "language": "en", "duration_seconds": 600,
                    "creator_followers": 800, "age_hours": 6.0, "views": 150,
                },
            },
            timeout=10.0,
        )
        body = r.json()
        ok = (
            r.status_code == 200
            and body["final_score"] > 0
            and len(body["contributions"]) > 0
        )
        results.append(check("⭐ cross-service: transparency → recommendation", ok,
                             f"final_score={body.get('final_score', 0):.3f} n_contribs={len(body.get('contributions', []))}"))
    except Exception as e:
        results.append(check("⭐ cross-service: transparency → recommendation", False, repr(e)))

    return results


def main() -> None:
    print("Booting all 5 services on local ports", PORTS)
    with spawn_services():
        with httpx.Client(timeout=10.0) as client:
            wait_for_all_health(client)
            print("✓ All services healthy. Running integration checks.\n")
            results = run_checks(client)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"{'─' * 78}")
    for name, ok, detail in results:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name:60s} {detail}")
    print(f"{'─' * 78}")
    print(f"\n{passed} / {total} integration checks passed.")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
