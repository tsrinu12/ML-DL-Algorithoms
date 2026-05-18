# distrebute.com — ML/DL Platform

A microservice ML platform for the **distrebute** video streaming product. Five FastAPI services, each owning one ML responsibility, each independently Dockerized, all wired together by `docker-compose.yml`.

The goal isn't just to replicate what YouTube does. It's to do the things YouTube **structurally won't** — because their incentives push engagement-at-all-costs and opaque ranking. distrebute can choose differently. The transparency service and creator-fairness signals in `engagement-service` are where that choice gets made concrete.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                         API Gateway / Edge                         │
└────────────────────────────────────────────────────────────────────┘
        │            │              │              │            │
        ▼            ▼              ▼              ▼            ▼
┌─────────────┐ ┌──────────┐ ┌──────────────┐ ┌──────────┐ ┌──────────┐
│ recommend.  │ │ video-   │ │ semantic-    │ │ engage-  │ │ trans-   │
│ (Two-Tower) │ │ underst. │ │ search       │ │ ment     │ │ parency  │
│             │ │ (CLIP+   │ │ (vectors +   │ │ (watch-  │ │ (explain │
│ collab +    │ │ Whisper) │ │ FAISS HNSW)  │ │ time DL) │ │ rec.)    │
│ content     │ │          │ │              │ │          │ │          │
└─────┬───────┘ └────┬─────┘ └──────┬───────┘ └────┬─────┘ └────┬─────┘
      │              │              │              │             │
      └──────────────┴──────────────┴──────────────┴─────────────┘
                                    │
                          ┌─────────▼─────────┐
                          │  Redis (cache,    │
                          │  features, embs)  │
                          └───────────────────┘
```

---

## The five services

### 1. `services/recommendation` — Two-Tower neural recommender + hybrid
- **User tower** and **item tower** trained with sampled-softmax / in-batch negatives. Standard at YouTube, Pinterest, LinkedIn — this is what scales to billions of items.
- Hybrid blend with content-based scores (so cold-start items still get a fair shot — see §YouTube-lacks below).
- Re-ranker with diversity penalty (MMR-style) so the feed isn't 20 versions of the same video.
- Exposes `/recommend/{user_id}` and a debug `/score` endpoint.

### 2. `services/video-understanding` — multi-modal embeddings + chapter generation
- CLIP-style visual embeddings (frame-level → video-level pooling).
- Whisper transcript → semantic chunks → **automatic chapter boundaries** using cosine-similarity drop detection on consecutive chunk embeddings.
- Auto-tagging from transcript + visual tokens.
- **AI-generated content detection**: pure-Python heuristics (caption phrasing, audio waveform regularity, frame-rate artifacts) plus a learned classifier head. YouTube barely labels this; we do.
- NSFW / violence safety head loadable as a sidecar.

### 3. `services/semantic-search` — vector search with FAISS HNSW
- Text → embedding via sentence-transformers (`all-MiniLM-L6-v2` for cheap, `bge-large` available).
- FAISS HNSW index for ANN search at scale.
- **Multi-language**: query in Hindi, find Tamil/English videos that mean the same thing. YouTube search is still mostly keyword-on-title.
- Hybrid with BM25 over titles for the exact-match cases (model names, song titles).

### 4. `services/engagement` — watch-time + churn + creator-fairness
- Watch-time regression: deep model on (user, video, context) → predicted minutes watched. Trained with logged-treatment correction to avoid the "popularity feedback loop" trap.
- Churn prediction: gradient-boosted on sessionized features.
- **Creator-fairness signal**: a separate head that scores `P(this creator gets a real chance)` for items with <1k views. Fed back into the recommender as a soft constraint. This is the explicit anti-winner-take-all knob.

### 5. `services/transparency` — explainable recommendations
- For any recommendation, returns a **structured reason**: which signals fired, with what weight, and what the user could change to see different content.
- This is the single biggest thing YouTube won't give creators or viewers. We make it a first-class API.

---

## What YouTube structurally lacks — and what distrebute does instead

| Area | YouTube today | distrebute |
|---|---|---|
| **Why was this recommended?** | Opaque. "Recommended for you." | `/transparency/explain/{rec_id}` returns the actual feature contributions. |
| **Cold-start creators** | Engagement-on-engagement loop buries them. | `engagement-service` exposes a creator-fairness score that the recommender uses as a soft floor. |
| **Cross-language discovery** | Title-keyword bound; a Tamil video rarely surfaces for a Hindi query. | `semantic-search` uses multilingual embeddings — meaning travels. |
| **AI-generated content** | Labels are inconsistent and self-declared. | `video-understanding/ai-detect` runs automatically; label is attached at ingest. |
| **Auto chapters** | Available but creator-dependent, often missing on niche videos. | Generated server-side for every video from transcript + visual cuts. |
| **Algorithm controls** | Watch-history toggle and one "not interested" button. | Per-signal weight sliders surfaced via the transparency API — viewer chooses. |
| **Creator analytics** | Lagging dashboards. | `engagement-service` exposes predicted retention curves *before* publish for a draft. |

---

## Algorithms used, by service

| Service | Algorithm / model | Why this one |
|---|---|---|
| recommendation | Two-Tower w/ sampled-softmax, MMR re-rank | Industry-proven at scale; cheap inference (ANN over item embeddings). |
| recommendation | LightGBM content fallback | Cold-start when user embedding is unreliable. |
| video-understanding | CLIP ViT-B/32 (visual), Whisper-small (audio→text) | Strong zero-shot, modest GPU. |
| video-understanding | Boundary detection via cosine-drop on chunked transcript embeddings | Cheap, no extra model, works language-agnostic. |
| semantic-search | sentence-transformers + FAISS HNSW + BM25 hybrid | HNSW is the right ANN structure for <100M items; hybrid covers exact-match queries. |
| engagement | DCN-v2 (Deep & Cross Network) for watch-time | Handles sparse categorical + dense features cleanly. |
| engagement | LightGBM for churn | Strong tabular baseline, fast to retrain nightly. |
| transparency | Integrated Gradients over the two-tower scoring | Standard attribution method that actually works on deep recommenders. |

---

## Running locally

```bash
# Build all images
docker compose build

# Start the stack
docker compose up

# Each service exposes a /health endpoint
curl http://localhost:8001/health   # recommendation
curl http://localhost:8002/health   # video-understanding
curl http://localhost:8003/health   # semantic-search
curl http://localhost:8004/health   # engagement
curl http://localhost:8005/health   # transparency
```

Heavy models (CLIP, Whisper) are loaded behind lazy getters, so the FastAPI apps boot in seconds even without GPU. First call to a model-heavy endpoint triggers the download — fine for dev, replace with pre-baked images for prod.

---

## Repository layout

```
distrebute-ml/
├── README.md                 ← you are here
├── docker-compose.yml
├── docs/
│   └── architecture.md       ← deeper dive into model choices
├── scripts/
│   └── seed_demo_data.py
└── services/
    ├── recommendation/
    ├── video-understanding/
    ├── semantic-search/
    ├── engagement/
    └── transparency/
```

Each service is self-contained: `app/main.py`, `app/<algorithm>.py`, `requirements.txt`, `Dockerfile`. No cross-service Python imports — everything goes over HTTP. Easy to extract any one service into its own repo later.

---

## Production notes (not pretending these are done)

- **Model registry**: services currently load weights from local paths / HF Hub. Wire to MLflow or S3 for prod.
- **Feature store**: features hit Redis here. For real scale: Feast or Tecton with offline parity.
- **Training pipelines**: included as `training.py` scripts inside each service. Schedule with Airflow / Prefect when you're ready.
- **Online evaluation**: shadow-deploy + interleaving for ranker changes. Don't A/B-test on raw CTR — it games the loop.
