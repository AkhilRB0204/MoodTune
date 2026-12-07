"""Catalog builder tests on small hand-made dataset rows (no download)."""

import csv

from src import build_catalog
from collections import Counter

from src.build_catalog import build, genre_for, mood_for
from src.recommender import MOOD_FAMILIES, load_songs


def row(track_id, name, artists, genre, popularity=50, energy=0.5, valence=0.5, danceability=0.5,
        duration_ms=200_000, speechiness=0.05):
    return {"track_id": track_id, "track_name": name, "artists": artists, "track_genre": genre,
            "popularity": str(popularity), "energy": str(energy), "valence": str(valence),
            "danceability": str(danceability), "acousticness": "0.3", "tempo": "120.4",
            "duration_ms": str(duration_ms), "speechiness": str(speechiness)}


def test_mood_rule_from_features():
    assert mood_for("metal", 0.9, 0.2, 0.4) == ("angry", "features")        # loud, dark, not danceable
    assert mood_for("pop", 0.96, 0.3, 0.56) == ("intense", "features")      # dark but danceable: never angry
    assert mood_for("edm", 0.9, 0.2, 0.8) == ("intense", "features")
    assert mood_for("pop", 0.85, 0.8, 0.8) == ("euphoric", "features")
    assert mood_for("rock", 0.8, 0.55, 0.4) == ("happy", "features")
    assert mood_for("pop", 0.65, 0.7, 0.4) == ("happy", "features")
    assert mood_for("pop", 0.65, 0.2, 0.4) == ("moody", "features")         # low valence alone isn't sad
    assert mood_for("folk", 0.4, 0.2, 0.4) == ("sad", "features")
    assert mood_for("pop", 0.5, 0.35, 0.6) == ("chill", "features")
    assert mood_for("classical", 0.2, 0.5, 0.3) == ("peaceful", "features")
    assert mood_for("jazz", 0.45, 0.7, 0.5) == ("relaxed", "features")
    assert mood_for("jazz", 0.45, 0.45, 0.5) == ("chill", "features")


def test_mood_hint_genres_inform_the_mood_unless_the_features_disagree():
    assert mood_for("study", 0.9, 0.9, 0.9) == ("focused", "genre")
    assert mood_for("sleep", 0.2, 0.5, 0.5) == ("peaceful", "genre")
    assert mood_for("sleep", 0.7, 0.7, 0.5) == ("happy", "features")
    assert mood_for("sad", 0.6, 0.3, 0.7) == ("sad", "genre")
    assert mood_for("sad", 0.4, 0.8, 0.9) == ("relaxed", "features")       # an upbeat track in "sad"
    assert mood_for("chill", 0.4, 0.7, 0.5) == ("relaxed", "genre")
    assert mood_for("chill", 0.4, 0.4, 0.5) == ("chill", "genre")
    assert mood_for("chill", 0.8, 0.8, 0.8) == ("euphoric", "features")


def test_mood_hint_genres_get_a_real_genre_or_a_fallback():
    listed = {"t1": ["pop", "chill"], "t2": ["sad"], "t3": ["sleep"], "t4": ["sad", "chill"]}
    assert genre_for("chill", "t1", listed) == "pop"
    assert genre_for("sad", "t2", listed) == "other"
    assert genre_for("sleep", "t3", listed) == "ambient"
    assert genre_for("sad", "t4", listed) == "other"  # only other mood hints: still no real genre
    assert genre_for("hip-hop", "t9", listed) == "hip hop"


def test_every_mood_the_rule_can_give_is_in_a_mood_family():
    family_moods = set().union(*MOOD_FAMILIES.values())
    moods = {mood_for(g, e / 10, v / 10, d / 10)[0] for g in ("pop", "study", "sleep", "sad")
             for e in range(11) for v in range(11) for d in range(11)}
    assert moods <= family_moods


def test_build_picks_most_popular_per_genre_and_skips_duplicates_and_non_music():
    rows = [
        row("a", "Hit", "Star", "pop", popularity=90),
        row("b", "Hit", "Star", "pop", popularity=80),             # re-release of the same song
        row("c", "Second", "Band;Guest", "pop", popularity=70),
        row("d", "Third", "Other", "pop", popularity=10),          # over the per-genre limit
        row("a", "Hit", "Star", "rock", popularity=90),            # same track listed under another genre
        row("e", "Riff", "Rocker", "rock", popularity=60),
        row("f", "Brown Sleep Noise", "Noise Co", "sleep"),        # not music
        row("g", "Short", "Clip", "sleep", duration_ms=20_000),    # snippet
        row("h", "Talk", "Comic", "rock", speechiness=0.9),        # spoken word
        row("i", "Unknown", "X", "polka"),                         # genre not in the catalog
    ]
    catalog = build(rows, per_genre=2)

    assert [(s["title"], s["genre"]) for s in catalog] == [("Hit", "pop"), ("Second", "pop"), ("Riff", "rock")]
    assert catalog[1]["artist"] == "Band, Guest"
    assert [s["id"] for s in catalog] == [1, 2, 3]
    assert catalog[0]["spotify_id"] == "a" and catalog[0]["tempo_bpm"] == 120


def test_cli_writes_a_catalog_the_app_can_load(tmp_path):
    dataset = tmp_path / "dataset.csv"
    with open(dataset, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row("x", "t", "a", "pop")))
        writer.writeheader()
        writer.writerows([row("x1", "One", "A", "pop"), row("x2", "Two", "B", "study", energy=0.3)])
    out = tmp_path / "songs.csv"

    assert build_catalog.main([str(dataset), "--out", str(out), "--per-genre", "5"]) == 0

    songs = load_songs(str(out))
    assert [(s["title"], s["genre"], s["mood"], s["mood_source"]) for s in songs] == [
        ("One", "pop", "chill", "features"), ("Two", "lofi", "focused", "genre")]
    assert isinstance(songs[0]["energy"], float)


def test_real_catalog_is_well_formed():
    songs = load_songs("data/songs.csv")
    family_moods = set().union(*MOOD_FAMILIES.values())
    assert len(songs) >= 100
    assert len({s["spotify_id"] for s in songs}) == len(songs)
    assert all(s["mood"] in family_moods and s["mood_source"] in ("genre", "features") for s in songs)
    assert all(0 <= s[f] <= 1 for s in songs for f in ("energy", "valence", "danceability", "acousticness"))
    assert not any("noise" in s["title"].lower() for s in songs)


def test_real_catalog_every_row_has_a_spotify_id():
    songs = load_songs("data/songs.csv")
    assert all(s["spotify_id"] and len(s["spotify_id"]) == 22 for s in songs)


def test_real_catalog_no_mood_is_more_than_a_quarter():
    songs = load_songs("data/songs.csv")
    mood, count = Counter(s["mood"] for s in songs).most_common(1)[0]
    assert count <= 0.25 * len(songs), f"{mood} is {count} of {len(songs)} songs"


def test_real_catalog_dance_track_im_good_is_not_angry():
    song = next(s for s in load_songs("data/songs.csv") if s["title"] == "I'm Good (Blue)")
    assert song["mood"] != "angry"


def test_real_catalog_has_no_mood_hint_genres():
    genres = {s["genre"] for s in load_songs("data/songs.csv")}
    assert not genres & {"sad", "sleep", "chill"}
