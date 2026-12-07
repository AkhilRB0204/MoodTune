"""
Weight-shift experiment: halve the genre weight (2.0 -> 1.0) and double energy (1.5 -> 3.0).

    python -m src.weight_shift > evaluation/weight_shift_experiment.txt

Prints each demo profile's top 5 under the normal and the experimental weights, and which songs
dropped out or came in. The weights are changed in memory only and restored afterwards.
"""

from src import recommender
from src.main import PROFILES
from src.rag import songs_path
from src.recommender import load_songs, recommend_songs

EXPERIMENT = {"genre": 1.0, "energy": 3.0}


def top5(prefs, songs):
    return [(s["title"], s["artist"], s["genre"], s["mood"], s["energy"], score)
            for s, score, _ in recommend_songs(prefs, songs, k=5)]


def main() -> None:
    songs = load_songs(songs_path())
    normal = {name: top5(prefs, songs) for name, prefs in PROFILES}
    genre, energy = recommender.GENRE_WEIGHT, recommender.NUMERIC_WEIGHTS["energy"]
    recommender.GENRE_WEIGHT, recommender.NUMERIC_WEIGHTS["energy"] = EXPERIMENT["genre"], EXPERIMENT["energy"]
    try:
        shifted = {name: top5(prefs, songs) for name, prefs in PROFILES}
    finally:
        recommender.GENRE_WEIGHT, recommender.NUMERIC_WEIGHTS["energy"] = genre, energy

    print(f"Weights: genre {genre} -> {EXPERIMENT['genre']}, energy {energy} -> {EXPERIMENT['energy']} "
          f"({len(songs)} songs)\n")
    for name, prefs in PROFILES:
        print(f"Profile: {name}   {prefs}")
        for label, rows in (("normal", normal[name]), ("experiment", shifted[name])):
            print(f"  {label}:")
            for i, (title, artist, genre_label, mood, song_energy, score) in enumerate(rows, 1):
                print(f"    {i}. {title[:38]:<38} {artist[:22]:<22} [{genre_label} / {mood}] "
                      f"energy {song_energy:.2f}  {score:.2f}")
        before, after = [r[0] for r in normal[name]], [r[0] for r in shifted[name]]
        print(f"  dropped out: {[t for t in before if t not in after]}")
        print(f"  came in:     {[t for t in after if t not in before]}\n")


if __name__ == "__main__":
    main()
