"""Hybrid KB retrieval using local fastembed + Qdrant embedded + BM25 + RRF."""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from rank_bm25 import BM25Okapi as _ExternalBM25
except Exception:
    _ExternalBM25 = None

from app import guardrails, sanitize

logger = logging.getLogger("helpdesk.retrieval")
if not any(isinstance(f, sanitize.MaskingLogFilter) for f in logger.filters):
    logger.addFilter(sanitize.MaskingLogFilter())

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QDRANT_PATH = BASE_DIR / "data" / "qdrant"
COLLECTION_NAME = "kb"


@dataclass
class RetrievedChunk:
    id: str
    title: str
    content: str
    category_hint: str
    trusted: bool
    dense_score: float
    bm25_score: float
    rrf_score: float
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "category_hint": self.category_hint,
            "trusted": self.trusted,
            "dense_score": round(self.dense_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "confidence": round(self.confidence, 4),
        }


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class _SimpleBM25:
    """Pure-Python BM25 fallback when rank_bm25/numpy is unavailable."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.n = len(corpus)
        self.avgdl = sum(len(d) for d in corpus) / max(1, self.n)
        self.doc_freqs = [Counter(d) for d in corpus]
        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1
        self.idf = {
            term: math.log(1 + (self.n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def get_scores(self, query: list[str]) -> list[float]:
        scores: list[float] = []
        for idx, doc in enumerate(self.corpus):
            dl = len(doc)
            freq = self.doc_freqs[idx]
            score = 0.0
            for term in query:
                if term not in freq:
                    continue
                tf = freq[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(1.0, self.avgdl))
                score += idf * (tf * (self.k1 + 1)) / denom
            scores.append(score)
        return scores


class HybridKBIndex:
    """Indexes sanitized KB articles into embedded Qdrant and in-memory BM25."""

    def __init__(self) -> None:
        self.articles: list[dict[str, Any]] = []
        self.quarantined_ids: list[str] = []
        self.bm25: Any = None
        self.embedder: Any = None
        self.qdrant: Any = None
        self.dense_ready: bool = False
        self._build_index()

    def _build_index(self) -> None:
        self.articles, self.quarantined_ids = guardrails.sanitize_kb()
        corpus_tokens = [
            _tokenize(f"{art['title']} {art['content']}") for art in self.articles
        ]
        self.bm25 = _ExternalBM25(corpus_tokens) if _ExternalBM25 is not None else _SimpleBM25(corpus_tokens)

        try:
            from fastembed import TextEmbedding
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, PointStruct, VectorParams

            self.embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
            texts = [f"{art['title']}. {art['content']}" for art in self.articles]
            vectors = [list(map(float, v)) for v in self.embedder.embed(texts)]
            dim = len(vectors[0])

            qdrant_path = os.getenv("HELPDESK_QDRANT_PATH", str(DEFAULT_QDRANT_PATH))
            try:
                Path(qdrant_path).mkdir(parents=True, exist_ok=True)
                self.qdrant = QdrantClient(path=qdrant_path)
            except Exception:
                # Fallback to in-memory Qdrant if local file lock is held by another process.
                self.qdrant = QdrantClient(":memory:")

            if self.qdrant.collection_exists(COLLECTION_NAME):
                self.qdrant.delete_collection(COLLECTION_NAME)
            self.qdrant.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            points = [
                PointStruct(
                    id=idx + 1,
                    vector=vectors[idx],
                    payload={
                        "kb_id": art["id"],
                        "title": art["title"],
                        "content": art["content"],
                        "category_hint": art.get("category_hint", "Other"),
                        "trusted": art.get("trusted", True),
                    },
                )
                for idx, art in enumerate(self.articles)
            ]
            self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
            self.dense_ready = True
        except Exception as exc:
            logger.warning("Dense Qdrant/fastembed index unavailable (%s); using BM25 fallback", type(exc).__name__)
            self.dense_ready = False

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        rules = sanitize.load_rules()
        ret_cfg = rules.get("retrieval", {})
        k = int(top_k or ret_cfg.get("top_k", 3))
        rrf_k = int(ret_cfg.get("rrf_k", 60))

        q_tokens = _tokenize(query)
        bm25_raw = list(self.bm25.get_scores(q_tokens)) if self.bm25 and q_tokens else [0.0] * len(self.articles)
        max_bm25 = max(bm25_raw) if bm25_raw else 0.0
        bm25_norm_by_id = {
            art["id"]: (score / max_bm25 if max_bm25 > 0 else 0.0)
            for art, score in zip(self.articles, bm25_raw)
        }
        bm25_ranked = sorted(
            [(art["id"], bm25_raw[idx]) for idx, art in enumerate(self.articles)],
            key=lambda x: x[1],
            reverse=True,
        )[:5]

        dense_score_by_id: dict[str, float] = {art["id"]: 0.0 for art in self.articles}
        dense_ranked: list[tuple[str, float]] = []
        if self.dense_ready and self.embedder is not None and self.qdrant is not None:
            q_vec = list(map(float, next(self.embedder.embed([query]))))
            hits = self.qdrant.query_points(
                collection_name=COLLECTION_NAME,
                query=q_vec,
                limit=5,
            ).points
            for h in hits:
                kb_id = h.payload["kb_id"]
                sim = max(0.0, min(1.0, float(h.score)))
                dense_score_by_id[kb_id] = sim
                dense_ranked.append((kb_id, sim))

        # Reciprocal Rank Fusion over dense top-5 and BM25 top-5
        rrf_raw: dict[str, float] = {art["id"]: 0.0 for art in self.articles}
        for rank, (kb_id, _s) in enumerate(dense_ranked, start=1):
            rrf_raw[kb_id] += 1.0 / (rrf_k + rank)
        for rank, (kb_id, s) in enumerate(bm25_ranked, start=1):
            if s > 0:
                rrf_raw[kb_id] += 1.0 / (rrf_k + rank)

        max_possible_rrf = (1.0 / (rrf_k + 1)) * (2.0 if dense_ranked else 1.0)
        results: list[RetrievedChunk] = []
        for art in self.articles:
            kb_id = art["id"]
            dense_s = dense_score_by_id[kb_id]
            bm25_s = bm25_norm_by_id[kb_id]
            rrf_norm = min(1.0, rrf_raw[kb_id] / max_possible_rrf) if max_possible_rrf > 0 else 0.0

            # Blend dense cosine with BM25 lexical strength so shared brand words alone ("Teams")
            # do not cross threshold when the core symptom ("slow" vs "microphone/audio") differs.
            if self.dense_ready:
                confidence = 0.7 * dense_s + 0.3 * bm25_s
            else:
                stop = {"is", "the", "a", "an", "on", "in", "my", "to", "how", "do", "i", "it", "for", "and", "of", "not", "very"}
                art_toks = set(_tokenize(f"{art['title']} {art['content']}")) - stop
                q_toks = set(q_tokens) - stop
                overlap = len(art_toks & q_toks)
                lexical = min(1.0, overlap / max(1, min(3, len(q_toks))))
                confidence = 0.6 * bm25_s + 0.4 * lexical

            results.append(
                RetrievedChunk(
                    id=kb_id,
                    title=art["title"],
                    content=art["content"],
                    category_hint=art.get("category_hint", "Other"),
                    trusted=bool(art.get("trusted", True)),
                    dense_score=dense_s,
                    bm25_score=bm25_s,
                    rrf_score=rrf_norm,
                    confidence=confidence,
                )
            )

        results.sort(key=lambda c: (c.rrf_score, c.confidence), reverse=True)
        return results[:k]


_INDEX: HybridKBIndex | None = None


def get_index() -> HybridKBIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = HybridKBIndex()
    return _INDEX


def reset_index() -> None:
    global _INDEX
    if _INDEX is not None and _INDEX.qdrant is not None:
        try:
            _INDEX.qdrant.close()
        except Exception:
            pass
    _INDEX = None


def retrieve(query: str, top_k: int | None = None) -> list[RetrievedChunk]:
    """Retrieve top_k sanitized KB chunks using hybrid dense + BM25 + RRF search."""
    if not query.strip():
        return []
    return get_index().search(query, top_k=top_k)
