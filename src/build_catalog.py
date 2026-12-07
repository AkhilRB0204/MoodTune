"""
Build data/songs.csv from a public dataset of real Spotify tracks.

    python -m src.build_catalog                      # download the dataset, 10 songs per genre
    python -m src.build_catalog --per-genre 25       # bigger catalog
    python -m src.build_catalog path/to/dataset.csv  # use a copy you already have

Source: "Spotify Tracks Dataset" by Maharshi Pandya on Hugging Face (BSD license),
https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
~114k tracks with audio features collected from Spotify's Web API before Spotify
stopped offering audio features to new apps (Nov 2024).

Every number in the output comes straight from the dataset. Nothing is invented:
  - genre: the dataset's genre, relabelled for VibeMatch (GENRES below). The dataset's
           "sad", "sleep" and "chill" genres describe a mood, not a style: their tracks get
           the real genre they are also listed under in the dataset, else a fallback
           (sleep -> ambient, sad/chill -> other). See genre_for.
  - mood:  set by a fixed rule (mood_for), recorded in the mood_source column:
           "genre" when the dataset genre settles the mood (study, or a fitting mood hint),
           "features" when it comes from energy, valence and danceability.
The output is deterministic: the same dataset and options always give the same file.
"""

import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.request import urlopen

DATASET_URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
DEFAULT_RAW = Path("data/raw/spotify_tracks.csv")   # git-ignored download cache
DEFAULT_OUT = Path("data/songs.csv")
DEFAULT_PER_GENRE = 10

# Dataset genre -> VibeMatch genre label. Order is the catalog's order; a track listed under
# several dataset genres goes to the first one here. Labels must survive rag._tokens()
# (letters, digits, hyphens, "&") so a request like "k-pop" or "r&b" finds them.
GENRES: Dict[str, str] = {
    "pop": "pop", "indie-pop": "indie pop", "synth-pop": "synth pop", "k-pop": "k-pop",
    "rock": "rock", "alt-rock": "alt rock", "punk": "punk", "metal": "metal",
    "hip-hop": "hip hop", "r-n-b": "r&b", "soul": "soul", "funk": "funk",
    "jazz": "jazz", "blues": "blues", "classical": "classical", "piano": "piano",
    "ambient": "ambient", "study": "lofi", "chill": "chill", "sleep": "sleep",
    "folk": "folk", "acoustic": "acoustic", "country": "country", "bluegrass": "bluegrass",
    "edm": "edm", "house": "house", "trip-hop": "trip hop", "latin": "latin",
    "reggae": "reggae", "sad": "sad",
}

# Dataset genres that are really mood hints, and the genre label to use when the track isn't
# also listed under a real genre. Spotify's "romance" genre (mostly classic Russian songs) and
# "happy" genre (happy hardcore) were checked and left out of the catalog.
MOOD_HINT_GENRES = {"sad": "other", "sleep": "ambient", "chill": "other"}

# Not music: noise and sound-effect tracks found in the sleep and ambient genres.
NOT_MUSIC = re.compile(r"\bnoise\b|\bsleep aid\b|\b(?:rain|ocean|nature|fan|womb|water) sounds?\b|\bloopable\b|"
                       r"\bbinaural\b|\b\d+\s?hz\b|rauschen|schlafhilfe|ruido blanco|bruit blanc",
                       re.IGNORECASE)

FIELDS = ["id", "title", "artist", "genre", "mood", "energy", "tempo_bpm", "valence", "danceability",
          "acousticness", "spotify_id", "mood_source"]


def mood_from_features(energy: float, valence: float, danceability: float) -> str:
    """The audio-feature rule, checked top to bottom.

    High energy (>= 0.75):
        energy >= 0.8, valence < 0.4, danceability < 0.5   angry     (metal, punk, hardcore)
        valence >= 0.6, danceability >= 0.5                euphoric
        valence < 0.5                                      intense   (incl. dark dance tracks)
        otherwise                                          happy
    Medium energy (0.55 - 0.75):
        valence >= 0.6                                     happy
        otherwise                                          moody
    Low energy (< 0.55):
        valence < 0.25, energy < 0.45                      sad
        energy < 0.3                                       peaceful
        valence >= 0.6                                     relaxed
        valence < 0.4, energy < 0.4                        sad
        otherwise                                          chill

    Low valence alone never makes a song angry or sad: a danceable high-energy track
    in a minor key is intense, and a sad label needs low energy too.
    """
    if energy >= 0.75:
        if energy >= 0.8 and valence < 0.4 and danceability < 0.5:
            return "angry"
        if valence >= 0.6 and danceability >= 0.5:
            return "euphoric"
        if valence < 0.5:
            return "intense"
        return "happy"
    if energy >= 0.55:
        return "happy" if valence >= 0.6 else "moody"
    if valence < 0.25 and energy < 0.45:
        return "sad"
    if energy < 0.3:
        return "peaceful"
    if valence >= 0.6:
        return "relaxed"
    if valence < 0.4 and energy < 0.4:
        return "sad"
    return "chill"


def mood_for(dataset_genre: str, energy: float, valence: float, danceability: float) -> Tuple[str, str]:
    """(mood, mood_source). The dataset genre settles the mood when it is a fitting hint;
    otherwise mood_from_features decides. Moods that audio can't show (romantic,
    nostalgic, confident) are never assigned.

        study                      focused    (lo-fi study beats)
        sleep and energy < 0.5     peaceful
        sad and valence < 0.5      sad
        chill and energy < 0.6     relaxed if valence >= 0.6, else chill
    A hint the features contradict (an upbeat track in "sad") is ignored.
    """
    if dataset_genre == "study":
        return "focused", "genre"
    if dataset_genre == "sleep" and energy < 0.5:
        return "peaceful", "genre"
    if dataset_genre == "sad" and valence < 0.5:
        return "sad", "genre"
    if dataset_genre == "chill" and energy < 0.6:
        return ("relaxed" if valence >= 0.6 else "chill"), "genre"
    return mood_from_features(energy, valence, danceability), "features"


def genre_for(dataset_genre: str, track_id: str, listed_under: Dict[str, List[str]]) -> str:
    """The VibeMatch genre label. A mood-hint genre (sad, sleep, chill) is replaced by the first
    real catalog genre the same track is listed under in the dataset, else its fallback."""
    if dataset_genre not in MOOD_HINT_GENRES:
        return GENRES[dataset_genre]
    for other in listed_under.get(track_id, []):
        if other not in MOOD_HINT_GENRES and other in GENRES:
            return GENRES[other]
    return MOOD_HINT_GENRES[dataset_genre]


def _key(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().casefold()
    return re.sub(r"[^a-z0-9]", "", text)


def _usable(row: Dict) -> bool:
    try:
        duration = int(float(row["duration_ms"]))
        float(row["energy"]), float(row["valence"]), float(row["tempo"])
    except (KeyError, ValueError):
        return False
    title = row.get("track_name") or ""
    return (bool(title.strip()) and bool((row.get("artists") or "").strip()) and bool(row.get("track_id"))
            and 60_000 <= duration <= 600_000           # skip snippets and hour-long loops
            and float(row.get("speechiness") or 0) <= 0.66  # skip spoken word / comedy
            and not NOT_MUSIC.search(title))


def build(rows: List[Dict], per_genre: int) -> List[Dict]:
    """Pick the most popular usable tracks in each genre; one copy of each song."""
    by_genre: Dict[str, List[Dict]] = {g: [] for g in GENRES}
    listed_under: Dict[str, List[str]] = {}  # track_id -> catalog genres it appears under, in GENRES order
    order = {g: i for i, g in enumerate(GENRES)}
    for row in rows:
        if row.get("track_genre") in by_genre and _usable(row):
            by_genre[row["track_genre"]].append(row)
            listed_under.setdefault(row["track_id"], []).append(row["track_genre"])
    for genres in listed_under.values():
        genres.sort(key=order.__getitem__)

    seen_ids, seen_songs, catalog = set(), set(), []
    for dataset_genre in GENRES:
        candidates = sorted(by_genre[dataset_genre], key=lambda r: (-int(float(r["popularity"] or 0)), r["track_id"]))
        picked = 0
        for row in candidates:
            if picked >= per_genre:
                break
            artist = ", ".join(a.strip() for a in row["artists"].split(";") if a.strip())
            song_key = (_key(row["track_name"]), _key(artist))
            if row["track_id"] in seen_ids or song_key in seen_songs:  # same track, re-release or other genre
                continue
            seen_ids.add(row["track_id"])
            seen_songs.add(song_key)
            energy, valence = float(row["energy"]), float(row["valence"])
            danceability = float(row["danceability"])
            mood, source = mood_for(dataset_genre, energy, valence, danceability)
            catalog.append({
                "id": len(catalog) + 1, "title": row["track_name"].strip(), "artist": artist,
                "genre": genre_for(dataset_genre, row["track_id"], listed_under),
                "mood": mood, "energy": round(energy, 2), "tempo_bpm": round(float(row["tempo"])),
                "valence": round(valence, 2), "danceability": round(danceability, 2),
                "acousticness": round(float(row["acousticness"]), 2), "spotify_id": row["track_id"],
                "mood_source": source,
            })
            picked += 1
    return catalog


def download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the dataset (~20 MB) to {path} ...")
    with urlopen(DATASET_URL, timeout=120) as response, open(path, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build data/songs.csv from the Spotify Tracks Dataset.")
    parser.add_argument("dataset", nargs="?", type=Path, help=f"dataset CSV (default: download to {DEFAULT_RAW})")
    parser.add_argument("--per-genre", type=int, default=DEFAULT_PER_GENRE,
                        help=f"songs per genre (default {DEFAULT_PER_GENRE}; {len(GENRES)} genres)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output CSV (default {DEFAULT_OUT})")
    args = parser.parse_args(argv)
    if args.per_genre < 1:
        parser.error("--per-genre must be at least 1")

    source = args.dataset or DEFAULT_RAW
    if args.dataset is None and not source.exists():
        download(source)
    with open(source, encoding="utf-8", newline="") as f:
        catalog = build(list(csv.DictReader(f)), args.per_genre)
    if not catalog:
        print("No usable songs found; is this the Spotify Tracks Dataset?", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(catalog)
    moods: Dict[str, int] = {}
    for song in catalog:
        moods[song["mood"]] = moods.get(song["mood"], 0) + 1
    print(f"Wrote {len(catalog)} songs in {len({s['genre'] for s in catalog})} genres to {args.out}")
    print("Moods:", ", ".join(f"{m} {n}" for m, n in sorted(moods.items(), key=lambda x: -x[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
