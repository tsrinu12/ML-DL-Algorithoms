"""Quick smoke tests for the pure-Python modules across services.

Run with: python scripts/smoke_pure_python.py
Should print OK lines for each module and exit 0.
"""

import sys
import os

# Make `app` resolvable for each service in turn
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _add(path):
    sys.path.insert(0, path)


def _drop(path):
    while path in sys.path:
        sys.path.remove(path)


def test_content_scorer():
    svc = os.path.join(ROOT, "services/recommendation")
    _add(svc)
    try:
        # Need to reset any cached 'app' module before importing fresh
        if "app" in sys.modules:
            del sys.modules["app"]
        for mod in list(sys.modules):
            if mod.startswith("app."):
                del sys.modules[mod]
        from app.content_scorer import (
            VideoMeta,
            content_score,
            score_breakdown,
        )

        v = VideoMeta(
            item_id="vid_test",
            tags=("python", "ml", "tutorial"),
            language="en",
            duration_seconds=600,
            creator_followers=500,
            age_hours=12.0,
            views=42,
        )
        s = content_score(("ml", "tutorial"), "en", v)
        b = score_breakdown(("ml", "tutorial"), "en", v)
        assert 0.0 <= s <= 1.5, f"score out of expected band: {s}"
        assert "tag_overlap" in b and "freshness" in b
        assert b["language_match"] == 1.0
        assert b["creator_fairness"] > 0.0, "small creator should get fairness boost"
        print(f"OK  recommendation.content_scorer  score={s:.3f}  breakdown={b}")
    finally:
        _drop(svc)


def test_chapters():
    svc = os.path.join(ROOT, "services/video-understanding")
    _add(svc)
    try:
        for mod in list(sys.modules):
            if mod == "app" or mod.startswith("app."):
                del sys.modules[mod]
        from app.chapters import assemble_chapters, detect_boundaries

        # Two clearly distinct topics, embeddings reflect that
        chunks = [
            (0.0,  [1.0, 0.0, 0.0]),
            (5.0,  [1.0, 0.1, 0.0]),
            (10.0, [0.9, 0.0, 0.1]),
            (15.0, [0.0, 1.0, 0.0]),
            (20.0, [0.0, 1.0, 0.1]),
            (25.0, [0.0, 0.9, 0.0]),
            (50.0, [0.0, 0.0, 1.0]),
        ]
        transcripts = ["one"] * 7
        boundaries = detect_boundaries(chunks, similarity_drop_threshold=0.5, min_chapter_seconds=10.0)
        # Expect at least 2 boundaries (start + transition)
        assert len(boundaries) >= 2, f"expected ≥2 boundaries, got {boundaries}"
        chapters = assemble_chapters(chunks, boundaries, transcripts, end_time=60.0)
        assert len(chapters) == len(boundaries)
        print(f"OK  video-understanding.chapters  boundaries={boundaries}  chapters={len(chapters)}")
    finally:
        _drop(svc)


def test_ai_detect():
    svc = os.path.join(ROOT, "services/video-understanding")
    _add(svc)
    try:
        for mod in list(sys.modules):
            if mod == "app" or mod.startswith("app."):
                del sys.modules[mod]
        from app.ai_detect import AIDetectionInput, classify_label, heuristic_score

        suspicious = AIDetectionInput(
            transcript_word_count=200,
            transcript_sentence_count=14,        # ~14 words/sentence — close to AI median
            transcript_filler_word_count=0,      # no fillers — suspicious
            transcript_caption_exact_match_ratio=1.0,
            mean_frame_entropy=5.0,
            temporal_smoothness=0.92,
            face_consistency_dropouts=5,
            noise_floor_variance=0.0001,
            silence_phoneme_ratio=0.5,
        )
        p, contribs = heuristic_score(suspicious)
        assert p > 0.5, f"expected high AI prob, got {p}"
        assert classify_label(p) in ("ai_generated", "likely_ai_assisted")

        natural = AIDetectionInput(
            transcript_word_count=200,
            transcript_sentence_count=14,
            transcript_filler_word_count=12,
            transcript_caption_exact_match_ratio=0.4,
            mean_frame_entropy=7.0,
            temporal_smoothness=0.5,
            face_consistency_dropouts=0,
            noise_floor_variance=0.005,
            silence_phoneme_ratio=0.1,
        )
        p2, _ = heuristic_score(natural)
        assert p2 < 0.3, f"expected low AI prob, got {p2}"
        print(f"OK  video-understanding.ai_detect  suspicious={p:.2f}  natural={p2:.2f}")
    finally:
        _drop(svc)


def test_tagging():
    svc = os.path.join(ROOT, "services/video-understanding")
    _add(svc)
    try:
        for mod in list(sys.modules):
            if mod == "app" or mod.startswith("app."):
                del sys.modules[mod]
        from app.tagging import auto_tag, detect_language

        text = (
            "In this video we will talk about Python programming and FastAPI. "
            "FastAPI is a great framework. Python is also great. "
            "We will build an API with FastAPI in Python."
        )
        tags = auto_tag(text, top_k=5, min_count=2)
        assert "python" in tags, f"expected 'python' in tags, got {tags}"
        assert "fastapi" in tags, f"expected 'fastapi' in tags, got {tags}"
        assert detect_language("hello world") == "en"
        assert detect_language("नमस्ते दुनिया") == "hi"
        print(f"OK  video-understanding.tagging  tags={tags}")
    finally:
        _drop(svc)


def test_bm25():
    svc = os.path.join(ROOT, "services/semantic-search")
    _add(svc)
    try:
        for mod in list(sys.modules):
            if mod == "app" or mod.startswith("app."):
                del sys.modules[mod]
        from app.bm25 import BM25Index, rrf_fuse

        idx = BM25Index()
        idx.add_doc("a", "machine learning tutorial in python")
        idx.add_doc("b", "cooking pasta recipe italian")
        idx.add_doc("c", "python web development with fastapi")
        idx.add_doc("d", "deep learning with pytorch and python")

        results = idx.search("python machine learning", top_k=3)
        ids = [d for d, _ in results]
        assert ids[0] == "a", f"expected 'a' top, got {ids}"

        fused = rrf_fuse([["a", "b", "c"], ["c", "a", "d"]], top_k=3)
        assert fused[0] in ("a", "c")
        print(f"OK  semantic-search.bm25  top3={ids}  rrf_top1={fused[0]}")
    finally:
        _drop(svc)


def test_fairness():
    svc = os.path.join(ROOT, "services/engagement")
    _add(svc)
    try:
        for mod in list(sys.modules):
            if mod == "app" or mod.startswith("app."):
                del sys.modules[mod]
        from app.fairness import (
            CreatorSnapshot,
            fairness_score,
            optimal_upload_window,
        )

        small_high_quality = CreatorSnapshot(
            creator_id="c1",
            total_videos=20,
            median_views_per_video=200.0,
            completion_rate=0.7,
            return_viewer_rate=0.4,
            avg_comment_quality=0.8,
            account_age_days=120,
            category_median_views=10_000.0,
        )
        score, brk = fairness_score(small_high_quality)
        assert score > 0.3, f"expected meaningful fairness boost, got {score}"

        large = CreatorSnapshot(
            creator_id="c2",
            total_videos=500,
            median_views_per_video=200_000.0,
            completion_rate=0.7,
            return_viewer_rate=0.4,
            avg_comment_quality=0.8,
            account_age_days=2000,
            category_median_views=10_000.0,
        )
        big_score, _ = fairness_score(large)
        assert big_score == 0.0, f"large creator should not get fairness, got {big_score}"

        # Optimal upload — 24 buckets, peak at 18-19
        hours = [1.0] * 24
        hours[18] = 10.0
        hours[19] = 9.0
        s, e = optimal_upload_window(hours)
        assert s == 18 and e == 20 % 24, f"expected (18, 20), got ({s}, {e})"
        print(f"OK  engagement.fairness  small={score:.2f}  large={big_score:.2f}  upload={s}-{e}h")
    finally:
        _drop(svc)


def test_explain():
    svc = os.path.join(ROOT, "services/transparency")
    _add(svc)
    try:
        for mod in list(sys.modules):
            if mod == "app" or mod.startswith("app."):
                del sys.modules[mod]
        from app.explain import explain, integrated_gradients_attribution

        contribs = explain(
            {
                "tag_overlap": 0.6,
                "freshness": 0.2,
                "language_match": 0.1,
                "creator_fairness": 0.05,
            },
            final_score=0.95,
        )
        assert len(contribs) == 4
        # sorted by absolute weight descending
        assert contribs[0].name == "tag_overlap"
        assert contribs[0].user_actionable_hint is not None

        attr = integrated_gradients_attribution(
            baseline_score=0.1,
            actual_score=0.8,
            feature_deltas={"a": 0.4, "b": 0.3, "c": 0.3},
        )
        # Should sum approximately to (actual - baseline) = 0.7
        assert abs(sum(attr.values()) - 0.7) < 1e-6
        print(f"OK  transparency.explain  top={contribs[0].name}  attr_sum={sum(attr.values()):.2f}")
    finally:
        _drop(svc)


def main():
    tests = [
        test_content_scorer,
        test_chapters,
        test_ai_detect,
        test_tagging,
        test_bm25,
        test_fairness,
        test_explain,
    ]
    failures = []
    for fn in tests:
        try:
            fn()
        except Exception as e:
            failures.append((fn.__name__, e))
            print(f"FAIL  {fn.__name__}: {e!r}")
    print()
    if failures:
        print(f"{len(failures)} of {len(tests)} test(s) failed")
        sys.exit(1)
    print(f"All {len(tests)} pure-Python smoke tests passed.")


if __name__ == "__main__":
    main()
