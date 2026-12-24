"""Embedding retrieval with the Gemini API mocked: caching, the NumPy fallback, hybrid score math,
and offline mode never touching the network."""

import builtins
import hashlib
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from src import embeddings, main as cli, rag
from src.embeddings import (GeminiEmbedder, NumpyStore, SemanticIndex, VectorCache, blend, calibrate,
                            embed_cached, make_store, song_card)
from src.rag import ask, load_knowledge_base, rank_songs, resolve_retrieval
from src.recommender import load_songs, recommend_songs

SONGS = load_songs("tests/fixtures/demo_songs.csv")
KB = load_knowledge_base("data/knowledge_base.json")


def word_vector(text: str, dims: int = 64) -> np.ndarray:
    """Deterministic bag-of-words vector: texts sharing words point the same way."""
    vector = np.zeros(dims, np.float32)
    for word in text.lower().split():
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % dims] += 1
    return vector / (np.linalg.norm(vector) or 1)


class FakeEmbedder:
    model, dims = "fake-embed", 64

    def __init__(self):
        self.calls, self.texts = 0, []

    def embed(self, texts):
        self.calls += 1
        self.texts += list(texts)
        return [word_vector(t) for t in texts]


class FakeSDK:
    """Stands in for google.genai.Client: models.embed_content returns one vector per Content."""

    def __init__(self, fail_times=0):
        self.batches, self.fail_times = [], fail_times
        self.models = SimpleNamespace(embed_content=self._embed)

    def _embed(self, model, contents, config):
        if self.fail_times:
            self.fail_times -= 1
            raise type("ClientError", (Exception,), {"code": 429})("429 RESOURCE_EXHAUSTED")
        self.batches.append(len(contents))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in contents])


def index_for(songs=SONGS, cache=None, embedder=None, store=None):
    return SemanticIndex(songs, KB, embedder or FakeEmbedder(), cache or VectorCache(), store or NumpyStore())


# ---------------------------------------------------------------- caching

def test_unchanged_items_are_never_re_embedded(tmp_path):
    path = str(tmp_path / "cache.npz")
    first = FakeEmbedder()
    index_for(cache=VectorCache(path), embedder=first)
    assert first.calls == 2 and len(first.texts) == len(SONGS) + len(KB)  # songs batch + notes batch

    again = FakeEmbedder()
    index_for(cache=VectorCache(path), embedder=again)  # fresh process: cache read from disk
    assert again.calls == 0


def test_only_changed_text_is_re_embedded(tmp_path):
    path = str(tmp_path / "cache.npz")
    index_for(cache=VectorCache(path))
    changed = [dict(SONGS[0], mood="sad")] + SONGS[1:]
    embedder = FakeEmbedder()
    index_for(songs=changed, cache=VectorCache(path), embedder=embedder)
    assert embedder.texts == [embeddings.document_text(song_card(changed[0]))]


def test_repeated_requests_reuse_the_cached_query_vector():
    embedder = FakeEmbedder()
    index = index_for(embedder=embedder)
    before = embedder.calls
    index.song_similarities("rainy sunday morning")
    index.similar_notes("rainy sunday morning")
    assert embedder.calls == before + 1


def test_cache_key_depends_on_model_and_dims():
    assert embeddings.text_key("x", "a", 768) != embeddings.text_key("x", "b", 768)
    assert embeddings.text_key("x", "a", 768) != embeddings.text_key("x", "a", 256)


def test_duplicate_texts_are_embedded_once():
    embedder = FakeEmbedder()
    embed_cached(["same", "same", "other"], embedder, VectorCache())
    assert embedder.texts == ["same", "other"]


def test_song_card_uses_plain_words():
    card = song_card(SONGS[3])  # Library Rain: lofi, chill, energy 0.35, valence 0.60, acousticness 0.86, 72 BPM
    assert "Library Rain by Paper Lanterns" in card and "lofi" in card and "chill" in card
    assert "moderate energy" in card and "warm and positive" in card and "mostly acoustic" in card
    assert "slow tempo" in card
    assert "0." not in card and "BPM" not in card


def test_energy_and_valence_words_have_five_bands():
    assert len({embeddings.energy_words(e / 20) for e in range(21)}) == 5
    assert len({embeddings.valence_words(v / 20) for v in range(21)}) == 5
    assert embeddings.energy_words(0.0) != embeddings.energy_words(0.5)  # sleepy vs. steady


# ---------------------------------------------------------------- Gemini embedder (SDK mocked)

def test_embedder_batches_calls_and_normalizes():
    sdk = FakeSDK()
    vectors = GeminiEmbedder(sdk_client=sdk, batch_size=50).embed([f"t{n}" for n in range(120)])
    assert sdk.batches == [50, 50, 20]
    assert len(vectors) == 120 and np.allclose(vectors[0], [0.6, 0.8])


def test_embedder_backs_off_on_rate_limit():
    waits = []
    sdk = FakeSDK(fail_times=2)
    GeminiEmbedder(sdk_client=sdk, sleep=waits.append).embed(["a"])
    assert waits == [2, 4] and sdk.batches == [1]


def test_embedder_without_key_raises():
    with pytest.raises(embeddings.EmbeddingError):
        GeminiEmbedder(api_key="")


# ---------------------------------------------------------------- stores

def test_numpy_store_is_cosine_similarity():
    store = NumpyStore()
    store.upsert("song", ["a", "b"], [np.array([1.0, 0.0]), np.array([0.6, 0.8])], ["h1", "h2"])
    sims = store.similarities("song", np.array([2.0, 0.0]))  # query need not be unit length
    assert sims == pytest.approx({"a": 1.0, "b": 0.6})


def test_store_falls_back_to_numpy_without_chromadb(monkeypatch):
    real_import = builtins.__import__

    def no_chroma(name, *args, **kwargs):
        if name.startswith("chromadb"):
            raise ImportError("chromadb not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_chroma)
    assert isinstance(make_store("auto"), NumpyStore)
    with pytest.raises(ImportError):
        make_store("chroma")


def test_chroma_and_numpy_agree(tmp_path):
    pytest.importorskip("chromadb")
    chroma = make_store("chroma", str(tmp_path), tag="test")
    a, b = index_for(store=NumpyStore()), index_for(store=chroma)
    query = "chill lofi rain"
    left, right = a.song_similarities(query), b.song_similarities(query)
    assert left.keys() == right.keys()
    assert all(abs(left[k] - right[k]) < 1e-4 for k in left)


# ---------------------------------------------------------------- hybrid score math

def test_calibrate_is_relative_to_the_request_median_and_clipped():
    span = embeddings.SIM_SPAN
    assert calibrate(0.60, base=0.60) == 0 and calibrate(0.60 + span, base=0.60) == pytest.approx(1)
    assert calibrate(0.40, base=0.60) == 0 and calibrate(0.99, base=0.60) == 1
    assert calibrate(0.60 + span / 2, base=0.60) == pytest.approx(0.5)
    assert embeddings.baseline({"a": 0.5, "b": 0.6, "c": 0.9}) == pytest.approx(0.6)


def test_blend_is_weighted_average_of_normalized_scores():
    base, sim = 0.60, 0.60 + 0.8 * embeddings.SIM_SPAN  # similarity calibrates to 0.8
    # feature 3 of a possible 6 = 0.5
    assert blend(3.0, 6.0, sim, 0.5, base) == pytest.approx(0.5 * 0.5 + 0.5 * 0.8)
    assert blend(3.0, 6.0, sim, 0.0, base) == pytest.approx(0.5)  # weight 0: features only
    assert blend(3.0, 6.0, sim, 1.0, base) == pytest.approx(0.8)  # weight 1: similarity only
    assert blend(0.0, 0.0, sim, 0.2, base) == pytest.approx(0.8)  # no targets: similarity only
    assert blend(9.0, 6.0, sim, 0.25, base) == pytest.approx(0.75 + 0.25 * 0.8)  # feature part capped at 1


def test_weight_zero_keeps_the_feature_ranking():
    prefs = {"genre": "lofi", "mood": "chill", "energy": 0.4}
    sims = {str(s["id"]): 0.5 + 0.01 * n for n, s in enumerate(SONGS)}
    hybrid = rank_songs(prefs, SONGS, 5, "hybrid", sims, weight=0.0)
    assert [s["id"] for s, _, _ in hybrid] == [s["id"] for s, _, _ in recommend_songs(prefs, SONGS, k=5)]


def test_similarity_reorders_feature_ties():
    prefs = {"genre": "lofi", "mood": "", "energy": 0.4}
    lofi = [s for s in SONGS if s["genre"] == "lofi"]
    sims = {str(s["id"]): 0.55 for s in SONGS}
    sims[str(lofi[-1]["id"])] = 0.75
    top = rank_songs(prefs, SONGS, 3, "hybrid", sims, weight=0.5)[0]
    assert top[0]["id"] == lofi[-1]["id"] and "meaning match 0.75" in top[2]


def test_weight_comes_from_config(monkeypatch):
    monkeypatch.setenv("VIBEMATCH_EMBED_WEIGHT", "0.8")
    assert embeddings.embedding_weight() == 0.8
    monkeypatch.setenv("VIBEMATCH_EMBED_WEIGHT", "7")
    assert embeddings.embedding_weight() == 1.0
    monkeypatch.setenv("VIBEMATCH_EMBED_WEIGHT", "lots")
    assert embeddings.embedding_weight() == embeddings.EMBEDDING_WEIGHT


# ---------------------------------------------------------------- pipeline

class StubIndex:
    """A semantic index with fixed answers, to test the pipeline's use of it."""

    def __init__(self, song_sim=0.5, best_song=None, notes=(), fail=False):
        self.song_sim, self.best_song, self.notes, self.fail = song_sim, best_song, list(notes), fail

    def similar_notes(self, query, k=3, min_sim=0):
        if self.fail:
            raise embeddings.EmbeddingError("network down")
        return self.notes

    def song_similarities(self, query):
        sims = {str(s["id"]): self.song_sim for s in SONGS}
        if self.best_song:
            sims[str(self.best_song)] = 0.8
        return sims


VAGUE = "staring out a train window after saying goodbye"


def test_vague_request_is_clarified_by_features_but_answered_by_embeddings():
    assert ask(VAGUE, SONGS, KB).source == "clarify"
    result = ask(VAGUE, SONGS, KB, retrieval="embeddings", index=StubIndex(best_song=4))
    assert result.source == "offline" and result.retrieval == "embeddings"
    assert result.candidates[0][0]["id"] == 4
    assert "Retrieval mode: embeddings" in result.log


def test_hybrid_adds_notes_found_by_meaning():
    sad = next(n for n in KB if "sad" in n["tags"])
    result = ask(VAGUE, SONGS, KB, retrieval="hybrid", index=StubIndex(notes=[(sad, 0.7)]))
    assert result.notes == [sad] and result.prefs.get("valence") == sad["prefs"].get("valence")


def test_notes_found_by_meaning_do_not_override_keyword_targets():
    romantic = next(n for n in KB if n["id"] == "mood-romantic")
    sleep = next(n for n in KB if n["id"] == "activity-sleep")
    result = ask("romantic dinner music", SONGS, KB, retrieval="hybrid", index=StubIndex(notes=[(sleep, 0.7)]))
    assert sleep in result.notes  # still shown as context
    assert result.prefs == ask("romantic dinner music", SONGS, KB).prefs  # targets from the keyword note only
    assert romantic in result.notes


def test_one_clear_meaning_note_sets_targets_but_several_do_not():
    sad = next(n for n in KB if n["id"] == "mood-sad")
    drive = next(n for n in KB if n["id"] == "activity-drive")
    one = ask(VAGUE, SONGS, KB, retrieval="hybrid", index=StubIndex(notes=[(sad, 0.66)]))
    assert one.prefs.get("valence") == sad["prefs"].get("valence")
    several = ask(VAGUE, SONGS, KB, retrieval="hybrid", index=StubIndex(best_song=4, notes=[(drive, 0.69), (sad, 0.67)]))
    assert several.notes == [drive, sad]  # still shown as context
    assert several.prefs == {"genre": "", "mood": ""}  # no guessed targets: similarity alone ranks
    assert several.candidates[0][0]["id"] == 4


def test_similar_notes_keeps_only_notes_close_to_the_best():
    store = NumpyStore()
    index = SemanticIndex([], [], FakeEmbedder(), VectorCache(), store)
    index.notes = {n["id"]: n for n in KB[:3]}
    sims = dict(zip(index.notes, [0.81, 0.77, 0.64]))
    store.similarities = lambda kind, vector: sims
    assert [n["id"] for n, _ in index.similar_notes("q")] == list(index.notes)[:2]


def test_gibberish_is_still_clarified_in_hybrid_mode():
    result = ask("asdfghjkl qwerty", SONGS, KB, retrieval="hybrid", index=StubIndex(best_song=1))
    assert result.source == "clarify"


def test_embedding_failure_falls_back_to_features():
    result = ask("chill music for studying", SONGS, KB, retrieval="hybrid", index=StubIndex(fail=True))
    assert result.retrieval == "features"
    assert any("Embedding failed" in line for line in result.log)
    assert [c[0]["id"] for c in result.candidates] == [c[0]["id"] for c in ask("chill music for studying", SONGS, KB).candidates]


def test_hybrid_confidence_is_the_top_blended_score():
    result = ask("chill lofi", SONGS, KB, retrieval="hybrid", index=StubIndex(best_song=2))
    assert rag.match_confidence(result.prefs, result.candidates, "hybrid") == round(result.candidates[0][1], 2)


def test_compare_table_flags_cases_that_get_worse():
    from src.evaluate import compare_table
    row = lambda passed: {"id": "x", "passed": passed, "confidence": 0.5, "picks": ["Song"], "source": "offline"}
    table = compare_table({"features": [row(True)], "embeddings": [row(False)], "hybrid": [row(True)]})
    assert "**Fail (worse)**" in table and "**1/1** passed" in table and "**0/1** passed" in table


# ---------------------------------------------------------------- offline mode

def test_resolve_retrieval_defaults():
    assert resolve_retrieval(None, offline=False, has_gemini_key=True) == "hybrid"
    assert resolve_retrieval(None, offline=False, has_gemini_key=False) == "features"
    assert resolve_retrieval("embeddings", offline=True, has_gemini_key=True) == "features"
    assert resolve_retrieval("features", offline=False, has_gemini_key=True) == "features"


@pytest.fixture
def no_network(monkeypatch):
    """Any socket connection or Gemini client creation fails the test."""
    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        raise AssertionError("network used in offline mode")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    from google import genai
    monkeypatch.setattr(genai, "Client", refuse)
    monkeypatch.setattr(embeddings, "build_index", refuse)
    monkeypatch.setattr(cli, "build_index", refuse)
    return calls


def test_offline_cli_never_calls_the_network(no_network, monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "a-real-looking-key")  # even with a key, --offline stays local
    assert cli.main(["--offline", "--retrieval", "hybrid", "chill music for studying"]) == 0
    out = capsys.readouterr().out
    assert "Retrieval mode: features" in out
    assert no_network == []


def test_default_retrieval_without_a_key_is_features(no_network, capsys):
    assert cli.main(["--offline", "songs to work out at the gym"]) == 0
    assert "Retrieval mode: features" in capsys.readouterr().out
    assert no_network == []
