"""Plain-English reasons and answer parsing for the song cards."""

from src.explain import picked_songs, plain_reason, split_answer, tempo_phrase

LOFI = {"title": "Midnight Coding", "artist": "LoRoom", "genre": "lofi", "mood": "chill",
        "energy": 0.42, "tempo_bpm": 78, "valence": 0.56}
METAL = {"title": "Iron Tempest", "artist": "Graveforge", "genre": "metal", "mood": "angry",
         "energy": 0.96, "tempo_bpm": 168, "valence": 0.2}


def test_reason_matches_the_spec_example():
    reason = plain_reason(LOFI, {"genre": "lofi", "mood": "chill", "energy": 0.4})
    assert reason == "Matches your 'chill' mood and lofi sound, with a slow tempo (78 BPM)"


def test_reason_has_no_scores_or_decimals():
    reason = plain_reason(LOFI, {"genre": "lofi", "mood": "relaxed", "energy": 0.4, "valence": 0.6,
                                 "acousticness": 0.8})
    assert "+" not in reason and "0." not in reason
    assert "a chill mood close to 'relaxed'" in reason


def test_similar_mood_uses_the_right_article():
    assert "an angry mood close to 'intense'" in plain_reason(METAL, {"mood": "intense"})


def test_no_matching_target_still_gives_a_sentence():
    reason = plain_reason(METAL, {"genre": "jazz", "mood": "sad", "energy": 0.1})
    assert reason == "Closest available match: a high-energy metal song with an angry mood"


def test_artist_request_reasons():
    assert plain_reason(LOFI, {}, "by LoRoom, the artist you asked for") == "By LoRoom, the artist you asked for"
    reason = plain_reason(LOFI, {"genre": "lofi", "energy": 0.45}, "similar to LoRoom: genre match (+2.00)")
    assert reason == "Similar to LoRoom: matches the lofi sound, with a slow tempo (78 BPM)"


def test_tempo_words():
    assert tempo_phrase(78) == "a slow tempo (78 BPM)"
    assert tempo_phrase(128.4) == "an upbeat tempo (128 BPM)"
    assert tempo_phrase(170) == "a fast tempo (170 BPM)"


def test_split_answer_reads_model_lines_and_keeps_the_rest():
    reasons, other = split_answer('- "Midnight Coding" by LoRoom: soft beats for focus\nTip: keep it quiet.')
    assert reasons == {"midnight coding": "soft beats for focus."}
    assert other == ["Tip: keep it quiet."]


def test_picks_follow_the_models_order_and_ignore_unknown_titles():
    candidates = [(METAL, 5.0, "raw metal"), (LOFI, 4.0, "raw lofi")]
    answer = '- "Midnight Coding" by LoRoom: calm.\n- "Made Up" by Nobody: x.\n- "Iron Tempest" by Graveforge: loud.'
    picks = picked_songs(answer, candidates, from_model=True)
    assert [(s["title"], why) for s, _, why in picks] == [("Midnight Coding", "calm."), ("Iron Tempest", "loud.")]


def test_template_answers_use_the_top_candidates():
    candidates = [(METAL, 5.0, "raw metal"), (LOFI, 4.0, "raw lofi")]
    picks = picked_songs('- "Iron Tempest" by Graveforge: genre match (+2.00).', candidates, from_model=False)
    assert [(s["title"], raw, why) for s, raw, why in picks] == [("Iron Tempest", "raw metal", ""),
                                                                 ("Midnight Coding", "raw lofi", "")]
