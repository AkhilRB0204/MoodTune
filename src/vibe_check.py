"""
Vibe check: five quick picture questions that pick listening targets, as a second way into MoodTune.

    answers  each answer nudges three targets that start at 0.5: energy, valence (positivity) and
             acousticness. All nudges live in QUESTIONS below, so tuning means editing one dict.
    mood     the final targets are matched to the closest mood in the catalog (the average energy,
             valence and acousticness of that mood's songs), giving "chill and a bit sad".
    songs    the targets go through the SAME pipeline as the chat box (rag.ask with targets=...):
             same ranking, retrieval mode, AI model, answer checks and offline fallback.

This is a vibe check, not mood detection: it does not read emotions, and the answer -> target
mapping is hand-designed for fun, not psychologically validated. Deterministic; no LLM needed.
"""

import random
from typing import Callable, Dict, List, Optional, Tuple

try:
    from src.rag import ask
except ImportError:
    from rag import ask

TARGETS = ("energy", "valence", "acousticness")
START = 0.5  # every target starts in the middle

# ------------------------------------------------------------------ the mapping (tune here)
# question id -> prompt and options; option id -> label, picture, nudges (energy e, valence v,
# acousticness a), and the words used in "How your answers shaped this".
QUESTIONS: Dict[str, Dict] = {
    "sky": {
        "prompt": "Pick a sky",
        "options": {
            "sunrise":      {"label": "Sunrise",      "emoji": "🌅", "e": +0.10, "v": +0.20, "a": +0.05, "feel": "hopeful and bright"},
            "thunderstorm": {"label": "Thunderstorm", "emoji": "⛈️", "e": +0.20, "v": -0.15, "a": -0.10, "feel": "stormy and charged"},
            "starry night": {"label": "Starry night", "emoji": "🌌", "e": -0.15, "v": -0.05, "a": +0.10, "feel": "quiet and dreamy"},
            "overcast":     {"label": "Overcast",     "emoji": "☁️", "e": -0.10, "v": -0.15, "a": +0.05, "feel": "muted and wistful"},
        },
    },
    "place": {
        "prompt": "Pick a place",
        "options": {
            "crowded party": {"label": "Crowded party", "emoji": "🎉", "e": +0.25, "v": +0.15, "a": -0.20, "feel": "loud and social"},
            "quiet library": {"label": "Quiet library", "emoji": "📚", "e": -0.20, "v": +0.00, "a": +0.15, "feel": "hushed and focused"},
            "open road":     {"label": "Open road",     "emoji": "🛣️", "e": +0.10, "v": +0.10, "a": -0.05, "feel": "free and moving"},
            "beach at dusk": {"label": "Beach at dusk", "emoji": "🏖️", "e": -0.10, "v": +0.05, "a": +0.10, "feel": "warm and winding down"},
        },
    },
    "pace": {
        "prompt": "Pick a pace",
        "options": {
            "sprint": {"label": "Sprint",                "emoji": "🏃", "e": +0.25, "v": +0.05, "a": -0.10, "feel": "fast and driving"},
            "walk":   {"label": "Walk",                  "emoji": "🚶", "e": +0.00, "v": +0.05, "a": +0.05, "feel": "easy and steady"},
            "float":  {"label": "Float",                 "emoji": "🫧", "e": -0.25, "v": +0.00, "a": +0.10, "feel": "slow and weightless"},
            "pace":   {"label": "Pace back and forth",   "emoji": "🔁", "e": +0.10, "v": -0.15, "a": +0.00, "feel": "restless"},
        },
    },
    "palette": {
        "prompt": "Pick a color palette",
        "options": {
            "neon":       {"label": "Neon",        "swatch": ["#ff00e6", "#00f0ff", "#39ff14", "#fffb00"], "e": +0.15, "v": +0.10, "a": -0.20, "feel": "electric"},
            "pastel":     {"label": "Pastel",      "swatch": ["#ffd1dc", "#c1e1c1", "#b5d8ff", "#fff5ba"], "e": -0.05, "v": +0.15, "a": +0.05, "feel": "soft and sweet"},
            "earth":      {"label": "Earth tones", "swatch": ["#8b5a2b", "#a0522d", "#6b8e23", "#d2b48c"], "e": -0.05, "v": +0.00, "a": +0.20, "feel": "organic and grounded"},
            "grayscale":  {"label": "Grayscale",   "swatch": ["#222222", "#555555", "#999999", "#dddddd"], "e": -0.05, "v": -0.20, "a": +0.00, "feel": "moody and minimal"},
        },
    },
    "puzzle": {
        # Just for fun: any pick is fine and nothing is scored; the word picked leans the mood.
        "prompt": "Mini puzzle: which word doesn't belong?",
        "options": {
            "ember":   {"label": "Ember",   "emoji": "🔥", "e": -0.05, "v": +0.05, "a": +0.10, "feel": "warm and low-key"},
            "blaze":   {"label": "Blaze",   "emoji": "💥", "e": +0.20, "v": -0.05, "a": -0.10, "feel": "fiery"},
            "spark":   {"label": "Spark",   "emoji": "✨", "e": +0.10, "v": +0.15, "a": +0.00, "feel": "bright and playful"},
            "glacier": {"label": "Glacier", "emoji": "🧊", "e": -0.10, "v": -0.15, "a": +0.05, "feel": "cool and distant"},
        },
    },
}
QUESTION_ORDER = list(QUESTIONS)

# "Not quite" buttons: how each one moves the targets.
ADJUSTMENTS: Dict[str, Dict[str, float]] = {
    "More upbeat":  {"e": +0.15, "v": +0.20, "a": +0.00},
    "Calmer":       {"e": -0.20, "v": +0.00, "a": +0.10},
    "Sadder":       {"e": -0.05, "v": -0.20, "a": +0.00},
    "More intense": {"e": +0.20, "v": -0.05, "a": -0.15},
}

SHORT = {"e": "energy", "v": "valence", "a": "acousticness"}
WORDS = {"e": "energy", "v": "positivity", "a": "acoustic sound"}


# ------------------------------------------------------------------ targets

def _clip(value: float) -> float:
    return round(min(1.0, max(0.0, value)), 3)


def option(question: str, answer: str) -> Dict:
    return QUESTIONS[question]["options"][answer]


def compute_targets(answers: Dict[str, str]) -> Dict[str, float]:
    """energy / valence / acousticness (0..1) from the answers given so far (question id -> option id)."""
    totals = {key: START for key in SHORT}
    for question, answer in answers.items():
        for key in SHORT:
            totals[key] += option(question, answer)[key]
    return {SHORT[key]: _clip(value) for key, value in totals.items()}


def adjust(targets: Dict[str, float], name: str) -> Dict[str, float]:
    """Targets after one "Not quite" choice, still inside 0..1."""
    nudge = ADJUSTMENTS[name]
    return {SHORT[key]: _clip(targets[SHORT[key]] + nudge[key]) for key in SHORT}


def final_targets(answers: Dict[str, str], adjustments: List[str]) -> Dict[str, float]:
    targets = compute_targets(answers)
    for name in adjustments:
        targets = adjust(targets, name)
    return targets


def changes_anything(answers: Dict[str, str], adjustments: List[str], name: str) -> bool:
    """False when one more "Not quite" choice can't move the targets (they are already at the limit)."""
    current = final_targets(answers, adjustments)
    return adjust(current, name) != current


# ------------------------------------------------------------------ mood

def mood_centroids(songs: List[Dict]) -> Dict[str, Dict[str, float]]:
    """Average energy / valence / acousticness of each mood's songs in the catalog."""
    groups: Dict[str, List[Dict]] = {}
    for song in songs:
        groups.setdefault(song["mood"].lower(), []).append(song)
    return {mood: {t: sum(s[t] for s in group) / len(group) for t in TARGETS} for mood, group in groups.items()}


def closest_moods(targets: Dict[str, float], songs: List[Dict]) -> List[Tuple[str, float]]:
    """Catalog moods by distance from the targets, closest first (ties broken by name)."""
    distances = [(mood, sum((targets[t] - c[t]) ** 2 for t in TARGETS) ** 0.5)
                 for mood, c in mood_centroids(songs).items()]
    return sorted(distances, key=lambda item: (item[1], item[0]))


def vibe_label(targets: Dict[str, float], songs: List[Dict]) -> str:
    """'chill and a bit sad': the closest mood, plus the runner-up when it is nearly as close."""
    ranked = closest_moods(targets, songs)
    if len(ranked) > 1 and ranked[1][1] - ranked[0][1] < 0.08:
        return f"{ranked[0][0]} and a bit {ranked[1][0]}"
    return ranked[0][0]


def to_prefs(targets: Dict[str, float], songs: List[Dict]) -> Dict:
    """The user_prefs dict the chat pipeline scores with: closest mood + the three targets."""
    return {"genre": "", "mood": closest_moods(targets, songs)[0][0], **targets}


# ------------------------------------------------------------------ explanations

def describe(question: str, answer: str) -> str:
    """One line for "How your answers shaped this"."""
    opt = option(question, answer)
    moves = []
    for key in SHORT:
        if abs(opt[key]) >= 0.1:
            moves.append(f"{'more' if opt[key] > 0 else 'less'} {WORDS[key]}")
        elif abs(opt[key]) > 0:
            moves.append(f"a little {'more' if opt[key] > 0 else 'less'} {WORDS[key]}")
    effect = ", ".join(moves) or "no change"
    return f"{QUESTIONS[question]['prompt']}: {opt['label']} felt {opt['feel']} → {effect}."


def explain(answers: Dict[str, str]) -> List[str]:
    return [describe(q, answers[q]) for q in QUESTION_ORDER if q in answers]


# ------------------------------------------------------------------ quiz flow

def shuffled_options(rng: Optional[random.Random] = None) -> Dict[str, List[str]]:
    """Each question's option ids in a fresh random order, so replays don't feel scripted."""
    rng = rng or random.Random()
    order = {}
    for question in QUESTION_ORDER:
        ids = list(QUESTIONS[question]["options"])
        rng.shuffle(ids)
        order[question] = ids
    return order


def recommend(answers: Dict[str, str], adjustments: List[str], songs: List[Dict], knowledge_base: List[Dict],
              client=None, retrieval: str = "features", index=None, ask_fn: Optional[Callable] = None):
    """(label, prefs, RagResult): the vibe's targets sent through the chat's pipeline (rag.ask)."""
    targets = final_targets(answers, adjustments)
    label = vibe_label(targets, songs)
    prefs = to_prefs(targets, songs)
    result = (ask_fn or ask)(f"{label} music", songs, knowledge_base, client, retrieval=retrieval, index=index, targets=prefs)
    result.note("Vibe check: " + ", ".join(f"{q}={answers[q]}" for q in QUESTION_ORDER if q in answers)
                + (f"; adjusted: {', '.join(adjustments)}" if adjustments else ""))
    return label, prefs, result
