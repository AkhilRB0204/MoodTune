"""
Understanding what kind of request VibeMatch received, before any song is ranked.

    parse_artist_request  "songs like X", "music like X", "X vibes", "songs by X" -> "X"
    match_artist          fuzzy match (difflib) of "X" against the catalog's artists
    looks_like_gibberish  emoji-only, symbol-only or keyboard-mash input
    clarify_message       the friendly "I couldn't tell what you want" answer

Nothing here calls an AI model: these are plain rules, so they behave the same
offline and with a model, and they can't be talked out of their job by the request.
"""

import difflib
import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Set

# Shown (and clickable in the web page) whenever a request can't be understood.
EXAMPLE_REQUESTS = [
    "chill lofi music for studying",
    "upbeat songs for the gym",
    "something sad for a rainy day",
]

ARTIST_CUTOFF = 0.82   # difflib ratio needed to accept a fuzzy artist match
MAX_ECHO_CHARS = 40    # how much of an unknown artist name is repeated back

_ARTIST_PATTERNS = [
    re.compile(r"\b(?:songs?|music|tracks?|stuff|something|anything|more)\s+(?:like|similar\s+to|by|from)\s+"
               r"(?P<name>.+)$", re.IGNORECASE),
    re.compile(r"^(?:play\s+|give\s+me\s+)?(?P<name>.+?)\s+vibes?\b", re.IGNORECASE),
]
# Words that end the artist name: "songs like Adele for a rainy day" -> "Adele".
_NAME_END = re.compile(r"\s+(?:for|to|but|when|while|with|please|pls|that|which|in|on|at)\b.*$|[.!?;:]+.*$",
                       re.IGNORECASE)
# Words that are never part of a name, so "music like chill pop" is not an artist request.
_FILLER = {"a", "an", "the", "some", "any", "of", "and", "or", "me", "my", "music", "songs", "song", "tracks",
           "stuff", "something", "kind", "type", "style", "vibe", "vibes", "good", "nice", "really", "very",
           "more", "please", "like", "ones", "one"}
_KEYBOARD_RUNS = ("qwert", "asdf", "zxcv", "hjkl", "uiop", "dfgh", "fghj", "ghjk", "wasd")
_VOWELS = set("aeiouyáéíóúàèìòùâêîôûäëïöüåæøœ")


def _norm(text: str) -> str:
    """Lowercase, no accents, no leading 'the', punctuation as spaces."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().casefold()
    text = re.sub(r"[^a-z0-9&]+", " ", text).strip()
    return re.sub(r"^the\s+", "", text)


def parse_artist_request(query: str, vocabulary: Set[str]) -> Optional[str]:
    """The artist name in "songs like X" / "X vibes" / "songs by X", or None.

    If every word of X is music vocabulary (a genre, mood or activity the app
    knows, like "chill vibes" or "music like lofi"), it is not an artist request."""
    for pattern in _ARTIST_PATTERNS:
        match = pattern.search(query.strip())
        if not match:
            continue
        name = _NAME_END.sub("", match.group("name")).strip(" \"'“”‘’")
        name = re.sub(r"'s(?:\s+(?:music|songs|stuff))?$", "", name, flags=re.IGNORECASE).strip()
        words = re.findall(r"[^\W_]+(?:[-&'][^\W_]+)*", name.lower())
        if not words or all(w in vocabulary or w in _FILLER for w in words):
            continue
        return name
    return None


def artist_names(song: Dict) -> List[str]:
    """Every name a song can be found by: the full artist string and each credited artist."""
    full = song["artist"].strip()
    parts = [p.strip() for p in full.split(",") if p.strip()]
    return [full] + [p for p in parts if p != full]


def match_artist(name: str, songs: Iterable[Dict]) -> Optional[str]:
    """The catalog artist closest to `name` (exact, then difflib fuzzy), or None."""
    by_norm: Dict[str, str] = {}
    for song in songs:
        for display in artist_names(song):
            by_norm.setdefault(_norm(display), display)
    wanted = _norm(name)
    if not wanted:
        return None
    if wanted in by_norm:
        return by_norm[wanted]
    if len(wanted) < 4:  # too short to fuzzy-match safely ("IVE", "a-ha")
        return None
    close = difflib.get_close_matches(wanted, list(by_norm), n=1, cutoff=ARTIST_CUTOFF)
    return by_norm[close[0]] if close else None


def songs_by(artist: str, songs: Iterable[Dict]) -> List[Dict]:
    wanted = _norm(artist)
    return [s for s in songs if any(_norm(n) == wanted for n in artist_names(s))]


def artist_profile(artist_songs: List[Dict]) -> Dict:
    """Scorer targets that describe an artist: their most common genre, average energy and valence."""
    genre = Counter(s["genre"] for s in artist_songs).most_common(1)[0][0]
    return {
        "genre": genre,
        "mood": "",
        "energy": round(sum(s["energy"] for s in artist_songs) / len(artist_songs), 2),
        "valence": round(sum(s["valence"] for s in artist_songs) / len(artist_songs), 2),
    }


def looks_like_gibberish(query: str) -> bool:
    """True for emoji-only or symbol-only input, and for keyboard mashing ("asdfgh", "jjjjj").

    Real words in any language pass: "música para bailar" is not gibberish, just not English."""
    words = re.findall(r"[^\W\d_]+", query.lower())  # letters only, any alphabet
    if not words:
        return True
    for word in words:
        if not word.isascii():
            return False  # accented or non-Latin script: a real language
        if any(run in word for run in _KEYBOARD_RUNS) or re.search(r"(.)\1{3,}", word):
            continue
        if len(word) < 4 or sum(ch in _VOWELS for ch in word) / len(word) >= 0.2:
            return False
    return True


def safe_echo(text: str) -> str:
    """User text repeated in an answer: one line, no quotes or brackets, length-limited."""
    text = re.sub(r"[\"'“”‘’<>`{}\[\]\\]", "", " ".join(text.split()))
    return text if len(text) <= MAX_ECHO_CHARS else text[:MAX_ECHO_CHARS - 1].rstrip() + "…"


def clarify_message(reason: str = "") -> str:
    lead = reason or ("I couldn't find a mood, activity, genre or artist I know in that request, "
                      "so I won't guess.")
    examples = "\n".join(f"- {example}" for example in EXAMPLE_REQUESTS)
    return f"{lead} Try asking like one of these:\n{examples}"


def unknown_artist_message(name: str) -> str:
    return clarify_message(f"I don't have {safe_echo(name)} in my catalog yet. "
                           "Tell me a mood or activity instead and I'll find songs with that feel.")
