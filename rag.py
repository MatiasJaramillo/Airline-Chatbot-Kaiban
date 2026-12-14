"""Tiny RAG over Air India policy pages: chunk -> embed -> cosine search.

No vector DB on purpose: ~700 chunks fit in one numpy matrix, and a full
search is a single matrix-vector product (well under a millisecond).

Kept separate from app.py so it can be imported by tests/evals
without starting the Streamlit UI.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-3-small"
DATA_DIR = Path(__file__).parent / "data" / "policies"
CACHE_FILE = Path(__file__).parent / "data" / "embeddings_cache.npz"
MAX_CHUNK_CHARS = 800  # long sections get split so one chunk = one focused topic (tuned with eval_retrieval.py)
TOP_K = 4
MIN_SCORE = 0.30  # below this similarity a chunk is probably unrelated


@dataclass
class Chunk:
    text: str  # what gets embedded and shown to the LLM (includes the heading path)
    title: str  # page title
    source: str  # page URL, so answers can cite it


# ---------------------------------------------------------------------------
# 1. Load + chunk
# ---------------------------------------------------------------------------
def load_pages() -> list[dict]:
    """Read every markdown file and split off its front matter (title/source)."""
    pages = []
    for path in sorted(DATA_DIR.glob("*.md")):
        _, front, body = path.read_text().split("---", 2)
        meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
        pages.append({"title": meta["title"], "source": meta["source"], "body": body.strip()})
    return pages


def chunk_page(page: dict) -> list[Chunk]:
    """Split a page at its headings, so each chunk is one section or one FAQ question.

    Every chunk is prefixed with its heading path ("Page > Section > Question").
    Without that, a chunk like "Up to 7 kg." loses the context of *what* is 7 kg.
    """
    chunks, headings, lines = [], [], []

    def flush():
        body = "\n".join(lines).strip()
        if body:
            path = " > ".join([page["title"], *headings])
            for piece in split_long(body):
                chunks.append(Chunk(f"{path}\n{piece}", page["title"], page["source"]))
        lines.clear()

    for line in page["body"].splitlines():
        if m := re.match(r"^(#{1,4}) (.+)", line):
            flush()
            level = len(m.group(1))
            headings[:] = headings[: level - 1] + [m.group(2)]  # keep parents, replace this level
        else:
            lines.append(line)
    flush()
    return chunks


def split_long(text: str) -> list[str]:
    """Split text longer than MAX_CHUNK_CHARS at line breaks (never mid-sentence)."""
    pieces, current = [], ""
    for line in text.splitlines():
        if current and len(current) + len(line) > MAX_CHUNK_CHARS:
            pieces.append(current)
            current = ""
        current += line + "\n"
    return pieces + [current.strip()] if current.strip() else pieces


# ---------------------------------------------------------------------------
# 2. Embed (with an on-disk cache)
# ---------------------------------------------------------------------------
def embed(client: OpenAI, texts: list[str]) -> np.ndarray:
    """Embed texts and L2-normalise, so cosine similarity becomes a plain dot product."""
    vectors = []
    for i in range(0, len(texts), 256):  # batch to stay under API request limits
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts[i : i + 256])
        vectors.extend(d.embedding for d in resp.data)
    v = np.array(vectors, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class PolicyIndex:
    def __init__(self, client: OpenAI):
        self.client = client
        self.chunks = [c for page in load_pages() for c in chunk_page(page)]
        self.vectors = self._load_or_build_vectors()

    def _load_or_build_vectors(self) -> np.ndarray:
        # Hash of all chunk texts + model: if the data or model changes, re-embed.
        key = hashlib.sha256(
            json.dumps([EMBEDDING_MODEL, [c.text for c in self.chunks]]).encode()
        ).hexdigest()
        if CACHE_FILE.exists():
            cached = np.load(CACHE_FILE)
            if str(cached["key"]) == key:
                return cached["vectors"]
        vectors = embed(self.client, [c.text for c in self.chunks])
        np.savez(CACHE_FILE, key=key, vectors=vectors)
        return vectors

    # -----------------------------------------------------------------------
    # 3. Search
    # -----------------------------------------------------------------------
    def search(self, query: str, k: int = TOP_K) -> list[tuple[Chunk, float]]:
        q = embed(self.client, [query])[0]
        scores = self.vectors @ q  # cosine similarity with every chunk at once
        best = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] >= MIN_SCORE]


def format_results(results: list[tuple[Chunk, float]]) -> str:
    """Turn search results into the text the LLM receives as the tool output."""
    if not results:
        return "No relevant policy information found."
    return "\n\n---\n\n".join(f"[Source: {c.source}]\n{c.text}" for c, _ in results)
