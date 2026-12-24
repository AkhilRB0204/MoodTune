"""Vibe check logic, without Streamlit: targets stay in range, answers and "Not quite" move them the right
way, and the songs come from the chat's own pipeline (rag.ask)."""

import itertools
import random

import pytest

from src import vibe_check as vc
from src.rag import RagResult, load_knowledge_base
from src.recommender import load_songs

SONGS = load_songs("tests/fixtures/demo_songs.csv")
REAL_SONGS = load_songs("data/songs.csv")
KB = load_knowledge_base("data/knowledge_base.json")

HIGH_ENERGY = {"sky": "thunderstorm", "place": "crowded party", "pace": "sprint", "palette": "neon", "puzzle": "blaze"}
CALM = {"sky": "starry night", "place": "quiet library", "pace": "float", "palette": "earth", "puzzle": "glacier"}
MIDDLE = {"energy": 0.5, "valence": 0.5, "acousticness": 0.5}


def all_answer_combinations():
    options = [list(vc.QUESTIONS[q]["options"]) for q in vc.QUESTION_ORDER]
    for combo in itertools.product(*options):
        yield dict(zip(vc.QUESTION_ORDER, combo))


def test_every_answer_combination_gives_targets_inside_0_1():
    combos = list(all_answer_combinations())
    assert len(combos) == 4 ** 5
    for answers in combos:
        for targets in (vc.compute_targets(answers),
                        vc.final_targets(answers, list(vc.ADJUSTMENTS) * 3)):
            assert set(targets) == {"energy", "valence", "acousticness"}
            assert all(0.0 <= value <= 1.0 for value in targets.values()), (answers, targets)


def test_partial_answers_also_stay_in_range():
    assert vc.compute_targets({}) == MIDDLE
    assert all(0 <= v <= 1 for v in vc.compute_targets({"sky": "sunrise"}).values())


def test_every_option_has_a_complete_mapping():
    for question in vc.QUESTIONS.values():
        assert len(question["options"]) == 4
        for opt in question["options"].values():
            assert {"label", "e", "v", "a", "feel"} <= set(opt)
            assert ("emoji" in opt) != ("swatch" in opt)


@pytest.mark.parametrize("songs", [SONGS, REAL_SONGS], ids=["fixture", "real catalog"])
def test_high_energy_answers_give_more_energetic_songs_than_calm_answers(songs):
    def average_energy(answers):
        _, prefs, result = vc.recommend(answers, [], songs, KB)
        picks = [song for song, _, _ in result.candidates[:3]]
        return sum(s["energy"] for s in picks) / len(picks)

    assert vc.compute_targets(HIGH_ENERGY)["energy"] > vc.compute_targets(CALM)["energy"]
    assert average_energy(HIGH_ENERGY) > average_energy(CALM) + 0.3


def test_opposite_answers_give_different_songs_and_vibes():
    loud_label, _, loud = vc.recommend(HIGH_ENERGY, [], REAL_SONGS, KB)
    calm_label, _, calm = vc.recommend(CALM, [], REAL_SONGS, KB)
    assert loud_label != calm_label
    assert not {s["id"] for s, _, _ in loud.candidates} & {s["id"] for s, _, _ in calm.candidates}


@pytest.mark.parametrize("name, target, direction", [
    ("More upbeat", "valence", +1), ("More upbeat", "energy", +1),
    ("Calmer", "energy", -1),
    ("Sadder", "valence", -1),
    ("More intense", "energy", +1),
])
def test_not_quite_moves_the_target_the_right_way(name, target, direction):
    after = vc.adjust(MIDDLE, name)
    assert (after[target] - MIDDLE[target]) * direction > 0


def test_not_quite_at_the_limit_is_reported_as_no_change():
    maxed = {"sky": "sunrise", "place": "crowded party", "pace": "sprint", "palette": "neon", "puzzle": "spark"}
    assert vc.compute_targets(maxed)["energy"] == 1.0 and vc.compute_targets(maxed)["valence"] == 1.0
    assert not vc.changes_anything(maxed, [], "More upbeat")  # nothing left to raise
    assert vc.changes_anything(maxed, [], "Calmer")
    assert vc.changes_anything(CALM, [], "More upbeat")


def test_not_quite_changes_the_songs_without_new_answers():
    answers = {"sky": "overcast", "place": "beach at dusk", "pace": "walk", "palette": "pastel", "puzzle": "ember"}
    _, before, _ = vc.recommend(answers, [], REAL_SONGS, KB)
    _, after, _ = vc.recommend(answers, ["More intense", "More intense"], REAL_SONGS, KB)
    assert after["energy"] > before["energy"]


def test_results_come_from_the_chat_pipeline(monkeypatch):
    calls = []

    def fake_ask(query, songs, knowledge_base, client=None, **kwargs):
        calls.append((query, kwargs))
        return RagResult(query=query, prefs=kwargs["targets"], notes=[], candidates=[])

    monkeypatch.setattr(vc, "ask", fake_ask)
    label, prefs, result = vc.recommend(CALM, ["Sadder"], SONGS, KB, retrieval="features")
    assert len(calls) == 1
    query, kwargs = calls[0]
    assert query == f"{label} music"
    assert kwargs["targets"] == prefs and kwargs["retrieval"] == "features"
    assert any(line.startswith("Vibe check:") and "adjusted: Sadder" in line for line in result.log)


def test_default_pipeline_is_rag_ask():
    from src import rag
    assert vc.ask is rag.ask


def test_targets_go_into_the_pipeline_unchanged():
    _, prefs, result = vc.recommend(CALM, [], SONGS, KB)
    assert result.prefs == prefs and result.source == "offline" and result.candidates
    assert "Targets given directly" in " ".join(result.log)


def test_mood_comes_from_the_catalog():
    moods = {s["mood"].lower() for s in REAL_SONGS}
    for answers in (HIGH_ENERGY, CALM):
        prefs = vc.to_prefs(vc.compute_targets(answers), REAL_SONGS)
        assert prefs["mood"] in moods
        assert vc.vibe_label(vc.compute_targets(answers), REAL_SONGS).split(" and a bit ")[0] in moods


def test_explanations_cover_every_answer_in_plain_words():
    lines = vc.explain(CALM)
    assert len(lines) == 5
    assert lines[0].startswith("Pick a sky: Starry night") and "less energy" in lines[0]
    assert all("0." not in line for line in lines)


def test_answer_order_is_shuffled_but_complete():
    first = vc.shuffled_options(random.Random(1))
    second = vc.shuffled_options(random.Random(2))
    assert first != second
    for question in vc.QUESTION_ORDER:
        assert sorted(first[question]) == sorted(vc.QUESTIONS[question]["options"])


def test_wording_is_a_vibe_check_not_mood_detection():
    text = (vc.__doc__ or "").lower()
    assert "vibe check" in text and "does not read emotions" in text
