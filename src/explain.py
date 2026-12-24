"""
Plain-English explanations for the web page's song cards.

The scorer's reasons ("genre match (+2.00); energy 0.36 near target 0.40 (+1.38)") are exact but
written for debugging. These helpers turn the same facts into one short sentence, such as
"Matches your 'chill' mood and lofi sound, with a slow tempo (78 BPM)", and pull the AI model's own
one-line reasons out of its answer. Nothing here changes which songs are picked.
"""

import re
from typing import Dict, List, Optional, Tuple

from src.recommender import _mood_family

CLOSE = 0.15  # a song's energy or valence within this of the target counts as "matching"
ANSWER_LINE = re.compile(r'^\s*-\s*"(?P<title>.+?)"\s+by\s+(?P<artist>.+?):\s*(?P<reason>.+?)\s*$')


def tempo_phrase(bpm) -> str:
    """'a slow tempo (78 BPM)', 'an upbeat tempo (128 BPM)'..."""
    bpm = int(round(float(bpm)))
    if bpm < 90:
        word = "a slow"
    elif bpm < 115:
        word = "a relaxed"
    elif bpm < 140:
        word = "an upbeat"
    else:
        word = "a fast"
    return f"{word} tempo ({bpm} BPM)"


def energy_word(energy: float) -> str:
    if energy < 0.35:
        return "calm"
    if energy < 0.65:
        return "steady"
    return "high-energy"


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _join(parts: List[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def plain_reason(song: Dict, prefs: Optional[Dict], raw_reason: str = "") -> str:
    """One plain-English line on why this song fits the request. No scores or decimals."""
    prefs = prefs or {}
    matches = []

    mood, song_mood = (prefs.get("mood") or "").lower(), song["mood"].lower()
    if mood and mood == song_mood:
        matches.append(f"your '{mood}' mood")
    elif mood and _mood_family(mood) and _mood_family(mood) == _mood_family(song_mood):
        matches.append(f"{article(song_mood)} {song_mood} mood close to '{mood}'")

    genre, song_genre = (prefs.get("genre") or "").lower(), song["genre"].lower()
    if genre and genre == song_genre:
        matches.append(f"the {song_genre} sound")
    elif genre and (genre in song_genre or song_genre in genre):
        matches.append(f"the {song_genre} sound, close to {genre}")

    extras = []
    if "energy" in prefs and abs(song["energy"] - prefs["energy"]) <= CLOSE:
        extras.append(tempo_phrase(song["tempo_bpm"]) if song.get("tempo_bpm") else
                      f"{energy_word(song['energy'])} energy")
    if "valence" in prefs and abs(song["valence"] - prefs["valence"]) <= CLOSE:
        extras.append("a bright, positive feel" if song["valence"] >= 0.6 else
                      "a darker feel" if song["valence"] < 0.4 else "a balanced mood")

    if len(matches) == 2:  # "your 'chill' mood and lofi sound" reads better than "... and the lofi sound"
        sentence = f"Matches {matches[0]} and {matches[1].removeprefix('the ')}"
    elif matches:
        sentence = f"Matches {matches[0]}"
    else:
        sentence = ""
    if extras:
        sentence = f"{sentence}, with {_join(extras)}" if sentence else f"Has {_join(extras)}"
    if not sentence and "meaning match" in raw_reason:  # ranked by embedding similarity to the request
        sentence = (f"Fits what you described: a {energy_word(song['energy'])} {song_genre} song "
                    f"with {article(song_mood)} {song_mood} mood")
    if not sentence:
        sentence = (f"Closest available match: a {energy_word(song['energy'])} {song_genre} song "
                    f"with {article(song_mood)} {song_mood} mood")

    # "songs like <artist>" requests: say how the song relates to that artist first.
    if raw_reason.startswith("by "):  # "by Arctic Monkeys, the artist you asked for"
        return "B" + raw_reason[1:]
    if raw_reason.startswith("similar to "):
        artist = raw_reason[len("similar to "):].split(":")[0]
        return f"Similar to {artist}: {sentence[0].lower()}{sentence[1:]}"
    return sentence


def split_answer(answer: str) -> Tuple[Dict[str, str], List[str]]:
    """The model's answer split into {title (lowercase): its one-line reason} for each
    '- "Title" by Artist: reason' line, plus every other line (weak-match notes, tips)."""
    reasons, other = {}, []
    for line in (answer or "").splitlines():
        found = ANSWER_LINE.match(line)
        if found:
            reasons[found["title"].strip().lower()] = found["reason"].rstrip(".") + "."
        elif line.strip():
            other.append(line.strip())
    return reasons, other


def picked_songs(answer: str, candidates: List[tuple], from_model: bool, limit: int = 3) -> List[tuple]:
    """(song, raw_reason, model_reason) for the songs the answer recommends, in its order.
    Template answers (or a model answer that can't be parsed) use the top-ranked candidates."""
    model_reasons, _ = split_answer(answer)
    if from_model and model_reasons:
        by_title = {song["title"].lower(): (song, raw) for song, _, raw in candidates}
        picks = [(*by_title[title], reason) for title, reason in model_reasons.items() if title in by_title]
        if picks:
            return picks[:limit]
    return [(song, raw, "") for song, _, raw in candidates[:limit]]
