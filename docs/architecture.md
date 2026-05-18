# Architecture deep-dive

This document is the "why" behind the code in `services/`. The README has the user-facing summary; this is the technical one.

## Why a Two-Tower model for recommendation

There's a tradeoff in retrieval:

- **Cross-encoders** (concatenate user + item features, run one big model): highest accuracy, but you have to score every item per user — O(N) per request. Doesn't scale past ~1k candidates.
- **Two-Tower / bi-encoder**: user and item independently. Pre-compute item embeddings once. Score = dot product. ANN search makes retrieval O(log N).

For a video platform with >100k items, you need two-tower for the retrieval stage and *then* an optional cross-encoder rescorer on the top ~100 candidates. We ship retrieval here; cross-encoder rescoring is the natural next service.

**Training detail**: in-batch negatives. Every other item in the batch is treated as a negative. The temperature parameter on the softmax (0.05 in `model.py`) is critical — get this wrong and the model either ignores hard negatives or collapses.

**Bias caveat**: in-batch negatives are biased toward popular items (they're over-represented in batches). The standard correction is "sampled softmax with logQ correction" — subtract log of the sampling probability from each logit. We omit it here to keep `model.py` readable, but it's a one-line change in `training.py` once you have real impression logs.

## Why DCN-v2 for watch-time

Watch-time prediction is a tabular regression with sparse + dense features. The options:

| Model | Pros | Cons |
|---|---|---|
| Linear / logistic | Fast, interpretable | Can't learn feature interactions |
| Gradient boosted (LightGBM) | Strong baseline, fast train | Hard to update online; weak on very-high-cardinality categoricals |
| Vanilla MLP | Flexible | Needs hand-crafted feature crosses |
| DeepFM / xDeepFM | Models 2nd-order crosses explicitly | Plateau on 3rd+ order |
| **DCN-v2** | Cross-layers model arbitrary-order crosses cheaply via low-rank | Slightly more tuning than DeepFM |
| Transformer-based (Behavior Sequence Transformer etc.) | SOTA on long histories | Inference cost is steep |

DCN-v2 is the sweet spot for "good enough" tabular DL with cheap inference. We use 3 cross-layers, low-rank=32. Drop in BST if you have the inference budget and a real watch-history sequence.

## Why MMR for re-ranking

Two-tower returns the highest-scoring candidates, which often look identical to each other (same creator, same series, same topic). That kills serendipity and viewer satisfaction. Maximal Marginal Relevance picks the next item by trading off relevance against similarity to items already picked.

The diversity lambda is exposed in the API (`/recommend?diversity=0.3`). It's also one of the things the transparency service can explain — "this video was injected for diversity, even though it's outside your usual interests."

## Why FAISS HNSW for ANN

Choices for ANN over <100M items:

- **Flat**: brute force. Exact, but O(N) per query. Fine up to ~100k.
- **IVF (inverted file)**: cluster items, search only nearest clusters. Good throughput, parameter-sensitive (nprobe).
- **HNSW**: hierarchical graph. Fast, low parameter sensitivity, low memory beyond storing the embeddings.
- **PQ / OPQ compressed indices**: memory savings via product quantization. Useful at billion-item scale.

For distrebute's expected catalog size, HNSW is the right default. Past ~50M items we'd move to IVF-PQ or a managed vector DB (Qdrant, Pinecone).

## Why multilingual embeddings for search

`paraphrase-multilingual-MiniLM-L12-v2` (default) embeds 50+ languages into a shared space. A Hindi query and a Tamil video can land near each other if they're semantically similar. YouTube's search is still mostly title-keyword bound, which is why discovering Tamil/Telugu/Bengali content from a Hindi query is so spotty there. This is genuine product differentiation, not just a technical curiosity.

## Why both BM25 and dense

Dense embeddings lose at one thing: exact tokens that don't appear elsewhere in the corpus. Search for `"Llama 3.1 70B"` and dense will sometimes prefer videos that talk about llamas. BM25 has the opposite failure mode (no semantic understanding). Reciprocal Rank Fusion is the cheap, robust combiner — it doesn't need calibrated scores from either side.

## Why a separate transparency service

It could have been an endpoint on recommendation. We split it because:

1. **Failure isolation**: explanations are nice-to-have at request time. If the explainer is down, recommendations should still serve.
2. **Different SLO**: ranking has sub-50ms targets; explanation can be a second.
3. **Different deploy cadence**: explanation copy / UX changes often; ranking model deploys are slow and careful.

## Training / serving split

Every service has a `training.py` skeleton (well, recommendation does — the others are stubs). The pattern:

- **Training**: runs as a batch job. Reads from your warehouse. Writes model + assets to a registry.
- **Serving**: reads from the registry on container start. Hot-swaps via SIGHUP or a /reload endpoint when a new model is ready.

We don't ship the registry integration because it depends on your stack (MLflow vs SageMaker Model Registry vs DIY-on-S3). Wire it into `engine.py` `_load()` when you're ready.

## What's deliberately not here

- **A/B testing framework**: should be a separate service or a SaaS (LaunchDarkly, Statsig). Don't roll your own.
- **Feature store**: Redis here is a stand-in. Feast or Tecton in prod.
- **Model serving infra**: uvicorn behind a load balancer works fine up to a few thousand RPS per service. Past that, Triton Inference Server or BentoML.
- **Online evaluation**: shadow deploys and interleaving. Implement when you have meaningful traffic.

## Scaling cheat-sheet

| Stage | When to upgrade |
|---|---|
| In-memory FAISS HNSW | Up to ~50M items / single-node serving |
| Sharded FAISS / Qdrant | 50M-500M items |
| Managed vector DB (Pinecone, Vertex) | >500M items or multi-region |
| Single-node DCN inference | Up to ~1000 RPS per replica on CPU |
| Triton + TensorRT | When you need >5000 RPS or sub-10ms p99 |
| Whisper on CPU | Up to ~5 videos/min ingest |
| Whisper on GPU / WhisperX | High-volume ingest, real-time transcription |
