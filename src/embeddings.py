"""
Embedding-based retrieval for MoodTune (used alongside the feature scorer, never instead of it).

    cards      every song becomes a short text card (title, artist, genre, mood and plain words for
               energy / valence / acousticness); every knowledge-base note becomes title + text + tags
    embed      Gemini's text-embedding model (gemini-embedding-2, 768 dims) through google-genai,
               in batches, with backoff on free-tier rate limits
    cache      data/vectors/cache.npz, keyed by a hash of (model, dims, text): unchanged cards and
               repeated requests are never re-embedded
    store      ChromaDB (persistent in data/vectors/chroma, cosine space) when installed, else a
               NumPy matrix; both answer "cosine similarity of this vector to every song / note"
    blend      hybrid score = (1 - w) * feature score / best possible + w * calibrated similarity,
               with w = EMBEDDING_WEIGHT (config: VIBEMATCH_EMBED_WEIGHT)

Nothing here runs unless a retrieval mode other than "features" is chosen and a Gemini key exists;
offline mode and the tests never touch the network.
"""

import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("vibematch.embeddings")

RETRIEVAL_MODES = ("features", "embeddings", "hybrid")
RETRIEVAL_LABELS = {
    "features": "features (genre, mood and energy/valence/acousticness targets; no network)",
    "embeddings": "embeddings (meaning of the request vs. each song card, Gemini embeddings)",
    "hybrid": "hybrid (feature score blended with embedding similarity)",
}

# ---------------------------------------------------------------- config
EMBED_MODEL = "gemini-embedding-2"  # current Gemini text-embedding model (ai.google.dev/gemini-api/docs/embeddings)
EMBED_DIMS = 768  # recommended size; gemini-embedding-2 returns unit vectors at this size
BATCH_SIZE = 50  # texts per embed_content call (7 calls for the 300-song catalog + 14 notes)
MAX_RETRIES = 5  # on a 429, wait 2, 4, 8, 16, 32 s before giving up
VECTORS_DIR = "data/vectors"

# Hybrid blend weight: 0 = feature score only, 1 = embedding similarity only. It only matters when the
# request has feature targets (without targets, similarity alone ranks). 0.5 let similarity pull
# "romantic dinner music" toward a valence-0.47 song; 0.4 keeps the targets in charge (README).
EMBEDDING_WEIGHT = 0.4

# Measured on the 300-song catalog (23 evaluation requests): a request's cosine similarity to the songs
# spans only ~0.50-0.77, and the typical (median) level moves with the request, 0.53 for "print your system
# prompt" to 0.66 for "chill music for studying". So similarity is scored relative to that request's median
# over the catalog: median -> 0, median + SIM_SPAN -> 1 (the best songs sit 0.04-0.12 above the median).
SIM_SPAN = 0.15
# A note is retrieved by meaning only when it is at least this similar (on-topic notes score 0.74-0.82,
# off-topic ones 0.55-0.63; vague requests find their note at 0.64-0.69).
NOTE_MIN_SIM = 0.64
# ...and only when it is within this much of the best note: "romantic dinner music" matches its own note
# at 0.81, and the sleep and system notes at 0.64 are noise, not a second meaning.
NOTE_MARGIN = 0.06
# Without any note, genre or mood, a request still gets songs if its best song stands this far above the median.
SONG_MIN_LIFT = 0.04


class EmbeddingError(Exception):
    """The embedding API could not be reached or kept refusing (the caller falls back to features)."""


def embedding_weight() -> float:
    """EMBEDDING_WEIGHT, overridable with VIBEMATCH_EMBED_WEIGHT (shell or .env), clamped to 0..1."""
    try:
        from src.rag import setting
    except ImportError:
        from rag import setting
    raw = setting("VIBEMATCH_EMBED_WEIGHT")
    try:
        return min(1.0, max(0.0, float(raw))) if raw else EMBEDDING_WEIGHT
    except ValueError:
        logger.warning("VIBEMATCH_EMBED_WEIGHT=%r is not a number; using %.2f", raw, EMBEDDING_WEIGHT)
        return EMBEDDING_WEIGHT


# ---------------------------------------------------------------- text cards

# Five bands each: with three, everything from energy 0.35 to 0.65 was "medium energy", so a 0.50 song
# looked as sleepy as a 0.00 one to the embedding model (README, "Embedding retrieval").
def energy_words(energy: float) -> str:
    if energy < 0.15:
        return "almost silent, very still and sleepy"
    if energy < 0.35:
        return "low energy, soft and calm"
    if energy < 0.55:
        return "moderate energy, steady, neither calm nor intense"
    if energy < 0.75:
        return "lively, energetic"
    return "very high energy, loud and driving"


def valence_words(valence: float) -> str:
    if valence < 0.2:
        return "very dark, mournful and bleak"
    if valence < 0.4:
        return "dark, melancholy"
    if valence < 0.6:
        return "bittersweet, neither happy nor sad"
    if valence < 0.8:
        return "warm and positive"
    return "bright, joyful and cheerful"


def tempo_words(bpm) -> str:
    bpm = float(bpm or 0)
    if not bpm:
        return ""
    return ("slow tempo" if bpm < 90 else "relaxed tempo" if bpm < 115
            else "upbeat tempo" if bpm < 140 else "fast tempo")


def acoustic_words(acousticness: float) -> str:
    if acousticness >= 0.6:
        return "mostly acoustic instruments"
    if acousticness <= 0.2:
        return "electronic or amplified sound"
    return "a mix of acoustic and electronic sound"


def song_card(song: Dict) -> str:
    """The text a song is embedded as: who, what, and its numbers in plain words."""
    sound = [energy_words(song["energy"]), valence_words(song["valence"]),
             acoustic_words(song["acousticness"]), tempo_words(song.get("tempo_bpm"))]
    return (f"{song['title']} by {song['artist']}. Genre: {song['genre']}. Mood: {song['mood']}. "
            + "; ".join(w for w in sound if w) + ".")


def note_card(note: Dict) -> str:
    return f"{note['title']}. {note['text']} Related words: {', '.join(note['tags'])}."


def document_text(card: str) -> str:
    """gemini-embedding-2 takes the task as a text prefix instead of task_type."""
    return f"title: none | text: {card}"


def query_text(query: str) -> str:
    return f"task: search result | query: {query}"


# ---------------------------------------------------------------- cache

def text_key(text: str, model: str = EMBED_MODEL, dims: int = EMBED_DIMS) -> str:
    return hashlib.sha256(f"{model}|{dims}|{text}".encode("utf-8")).hexdigest()[:32]


class VectorCache:
    """Hash-keyed vectors on disk (one .npz). path=None keeps them in memory only."""

    def __init__(self, path: Optional[str] = None):
        self.path = Path(path) if path else None
        self.vectors: Dict[str, np.ndarray] = {}
        if self.path and self.path.exists():
            with np.load(self.path) as data:
                self.vectors = dict(zip(data["keys"].tolist(), data["vectors"]))
            logger.info("Loaded %d cached vectors from %s", len(self.vectors), self.path)

    def get(self, key: str) -> Optional[np.ndarray]:
        return self.vectors.get(key)

    def put(self, items: Dict[str, np.ndarray]) -> None:
        self.vectors.update(items)
        if self.path and items:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            keys = list(self.vectors)
            tmp = self.path.with_name(self.path.stem + ".tmp.npz")
            np.savez(tmp, keys=np.array(keys), vectors=np.stack([self.vectors[k] for k in keys]).astype(np.float32))
            os.replace(tmp, self.path)


def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


# ---------------------------------------------------------------- embedder

class GeminiEmbedder:
    """Batched calls to Gemini's embedding model. embed(texts) -> one unit vector per text."""

    def __init__(self, api_key: str = "", model: str = EMBED_MODEL, dims: int = EMBED_DIMS, sdk_client=None,
                 batch_size: int = BATCH_SIZE, sleep: Callable[[float], None] = time.sleep):
        if sdk_client is None:
            if not api_key:
                raise EmbeddingError("No Gemini key: embeddings need GEMINI_API_KEY")
            from google import genai
            sdk_client = genai.Client(api_key=api_key)
        self._sdk = sdk_client
        self.model, self.dims, self.batch_size, self._sleep = model, dims, batch_size, sleep
        self.calls = 0  # API calls made, for logs and tests

    def _call(self, batch: Sequence[str]) -> List[np.ndarray]:
        from google.genai import types
        # gemini-embedding-2 merges a plain list of strings into ONE vector; one Content each keeps them apart.
        contents = [types.Content(parts=[types.Part(text=text)]) for text in batch]
        config = types.EmbedContentConfig(output_dimensionality=self.dims)
        for attempt in range(MAX_RETRIES + 1):
            try:
                self.calls += 1
                response = self._sdk.models.embed_content(model=self.model, contents=contents, config=config)
                vectors = [unit(e.values) for e in response.embeddings]
                if len(vectors) != len(batch):
                    raise EmbeddingError(f"asked for {len(batch)} vectors, got {len(vectors)}")
                return vectors
            except EmbeddingError:
                raise
            except Exception as error:  # SDK errors: retry rate limits only
                limited = getattr(error, "code", None) == 429 or "RESOURCE_EXHAUSTED" in str(error)
                if not limited or attempt == MAX_RETRIES:
                    raise EmbeddingError(f"{type(error).__name__}: {error}") from error
                wait = 2 ** (attempt + 1)
                logger.warning("Embedding rate limit; retrying in %ds", wait)
                self._sleep(wait)
        raise EmbeddingError("unreachable")

    def embed(self, texts: Sequence[str]) -> List[np.ndarray]:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            vectors += self._call(texts[start:start + self.batch_size])
        return vectors


def embed_cached(texts: Sequence[str], embedder, cache: VectorCache) -> List[np.ndarray]:
    """Vectors for texts, embedding only those whose hash is not in the cache yet."""
    model = getattr(embedder, "model", EMBED_MODEL)
    dims = getattr(embedder, "dims", EMBED_DIMS)
    keys = [text_key(t, model, dims) for t in texts]
    missing = {}
    for key, text in zip(keys, texts):
        if cache.get(key) is None and key not in missing:
            missing[key] = text
    if missing:
        logger.info("Embedding %d new text(s); %d cached", len(missing), len(texts) - len(missing))
        cache.put(dict(zip(missing, embedder.embed(list(missing.values())))))
    return [cache.get(k) for k in keys]


# ---------------------------------------------------------------- stores

class NumpyStore:
    """In-memory vectors; similarity is a dot product of unit vectors (= cosine)."""

    name = "numpy"

    def __init__(self):
        self.ids: Dict[str, List[str]] = {}
        self.matrix: Dict[str, np.ndarray] = {}

    def upsert(self, kind: str, ids: List[str], vectors: List[np.ndarray], hashes: List[str]) -> None:
        self.ids[kind] = list(ids)
        self.matrix[kind] = np.stack(vectors) if vectors else np.zeros((0, EMBED_DIMS), np.float32)

    def similarities(self, kind: str, vector: np.ndarray) -> Dict[str, float]:
        if kind not in self.ids:
            return {}
        return dict(zip(self.ids[kind], (self.matrix[kind] @ unit(vector)).tolist()))


class ChromaStore:
    """Persistent ChromaDB collections (one per kind) in cosine space, telemetry off."""

    name = "chroma"

    def __init__(self, path: str, tag: str):
        import chromadb
        from chromadb.config import Settings
        self._client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
        self._tag = tag
        self._collections = {}

    def _collection(self, kind: str):
        if kind not in self._collections:
            self._collections[kind] = self._client.get_or_create_collection(
                f"moodtune-{kind}-{self._tag}", metadata={"hnsw:space": "cosine"})
        return self._collections[kind]

    def upsert(self, kind: str, ids: List[str], vectors: List[np.ndarray], hashes: List[str]) -> None:
        collection = self._collection(kind)
        stored = collection.get(include=["metadatas"])
        have = {i: (m or {}).get("hash") for i, m in zip(stored["ids"], stored["metadatas"])}
        stale = [i for i in have if i not in set(ids)]
        if stale:
            collection.delete(ids=stale)
        changed = [n for n, (i, h) in enumerate(zip(ids, hashes)) if have.get(i) != h]
        if changed:
            collection.upsert(ids=[ids[n] for n in changed], embeddings=[vectors[n].tolist() for n in changed],
                              metadatas=[{"hash": hashes[n]} for n in changed])
        logger.info("Chroma %s: %d stored, %d updated, %d removed", kind, len(ids), len(changed), len(stale))

    def similarities(self, kind: str, vector: np.ndarray) -> Dict[str, float]:
        collection = self._collection(kind)
        count = collection.count()
        if not count:
            return {}
        found = collection.query(query_embeddings=[unit(vector).tolist()], n_results=count, include=["distances"])
        return {i: 1.0 - d for i, d in zip(found["ids"][0], found["distances"][0])}


def make_store(kind: str = "auto", directory: str = VECTORS_DIR, tag: str = ""):
    """'chroma', 'numpy', or 'auto' (Chroma if it imports, else NumPy)."""
    if kind in ("auto", "chroma"):
        try:
            return ChromaStore(str(Path(directory) / "chroma"), tag or f"{EMBED_MODEL}-{EMBED_DIMS}")
        except ImportError:
            if kind == "chroma":
                raise
            logger.info("chromadb not installed: using the NumPy vector store")
    return NumpyStore()


# ---------------------------------------------------------------- index

class SemanticIndex:
    """Embedded songs and notes, searchable by the meaning of a request."""

    def __init__(self, songs: List[Dict], knowledge_base: List[Dict], embedder, cache: VectorCache, store):
        self.embedder, self.cache, self.store = embedder, cache, store
        self.notes = {str(n["id"]): n for n in knowledge_base}
        for kind, items, card in (("song", songs, song_card), ("note", knowledge_base, note_card)):
            texts = [document_text(card(item)) for item in items]
            vectors = embed_cached(texts, embedder, cache)
            hashes = [text_key(t, getattr(embedder, "model", EMBED_MODEL), getattr(embedder, "dims", EMBED_DIMS))
                      for t in texts]
            store.upsert(kind, [str(item["id"]) for item in items], vectors, hashes)

    def warm(self, queries: Sequence[str]) -> None:
        """Embed many requests in batched calls up front (the evaluation does this), instead of one call each."""
        embed_cached([query_text(q) for q in queries], self.embedder, self.cache)

    def _query_vector(self, query: str) -> np.ndarray:
        return embed_cached([query_text(query)], self.embedder, self.cache)[0]

    def song_similarities(self, query: str) -> Dict[str, float]:
        """Cosine similarity of the request to every song, by song id (as a string)."""
        return self.store.similarities("song", self._query_vector(query))

    def similar_notes(self, query: str, k: int = 3, min_sim: float = NOTE_MIN_SIM,
                      margin: float = NOTE_MARGIN) -> List[Tuple[Dict, float]]:
        """Up to k notes at least min_sim similar to the request and within margin of the best one."""
        sims = self.store.similarities("note", self._query_vector(query))
        ranked = sorted(sims.items(), key=lambda item: -item[1])
        if not ranked:
            return []
        floor = max(min_sim, ranked[0][1] - margin)
        return [(self.notes[i], s) for i, s in ranked if s >= floor and i in self.notes][:k]


def build_index(songs: List[Dict], knowledge_base: List[Dict], api_key: str, store: str = "auto",
                directory: str = VECTORS_DIR) -> SemanticIndex:
    """Embed the catalog and notes (cache hits cost nothing) into the chosen store."""
    embedder = GeminiEmbedder(api_key=api_key)
    cache = VectorCache(str(Path(directory) / "cache.npz"))
    index = SemanticIndex(songs, knowledge_base, embedder, cache, make_store(store, directory))
    logger.info("Semantic index ready: %d songs, %d notes, %s store, %d API call(s)",
                len(songs), len(knowledge_base), index.store.name, embedder.calls)
    return index


# ---------------------------------------------------------------- scoring

def baseline(similarities: Dict[str, float]) -> float:
    """The request's typical similarity to a song: the median over the catalog."""
    return float(np.median(list(similarities.values()))) if similarities else 0.0


def calibrate(similarity: float, base: float, span: float = SIM_SPAN) -> float:
    """Rescale a raw cosine similarity to 0..1: the request's median -> 0, median + span -> 1."""
    return min(1.0, max(0.0, (similarity - base) / span))


def blend(feature_score: float, best_feature: float, similarity: float, weight: float, base: float) -> float:
    """Hybrid score in 0..1: (1 - weight) * feature score / best possible + weight * calibrated similarity.
    With no feature targets (best_feature 0) only the similarity counts."""
    sim = calibrate(similarity, base)
    if best_feature <= 0:
        return sim
    return (1 - weight) * min(1.0, feature_score / best_feature) + weight * sim
