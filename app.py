"""
MoodTune web app (Streamlit).

    streamlit run app.py      -> opens http://localhost:8501

Uses the same RAG pipeline (src/rag.py) and agent (src/agent.py) as the CLI.
"""

import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # data/ and logs/ paths are relative to the project folder

from src.agent import ask_agent  # noqa: E402
from src.explain import picked_songs, plain_reason, split_answer  # noqa: E402
from src.main import PROFILES, setup_logging  # noqa: E402
from src.embeddings import RETRIEVAL_LABELS, RETRIEVAL_MODES, EmbeddingError, build_index  # noqa: E402
from src.rag import (ask, choose_client, find_api_key, find_gemini_key, load_knowledge_base,  # noqa: E402
                     resolve_retrieval, songs_path)
from src.recommender import load_songs, recommend_songs  # noqa: E402
from src import spotify  # noqa: E402

SOURCE_LABELS = {
    "claude": "Written by {model} from retrieved data (RAG)",
    "agent": "Written by the {model} agent after planning, tool use and checks",
    "offline": "Offline template (no AI model selected or available)",
    "fallback": "Fallback template (the model's answer failed the checks, or the model call failed)",
    "clarify": "MoodTune couldn't tell what you're looking for, so it didn't guess",
}


def use_example(text: str) -> None:
    """Example-request button: fill the request box and run it (runs before the page redraws)."""
    st.session_state["request_text"] = text
    st.session_state["run_example"] = True

PROVIDERS = {
    "Auto (recommended)": "auto",
    "Gemini (free API key)": "gemini",
    "Claude (paid API key)": "claude",
    "Free local model (Ollama)": "ollama",
    "Offline (no AI)": "offline",
}

st.set_page_config(page_title="MoodTune", page_icon="🎵", layout="wide")
setup_logging(verbose=False)


@st.cache_data
def load_data(path: str):
    return load_songs(path), load_knowledge_base("data/knowledge_base.json")


@st.cache_resource(ttl=30, show_spinner="Checking the AI model...")
def provider_status(provider: str, claude_key: str):
    """The checked ProviderChoice for a provider (client, caption, error). Cached 30 s."""
    return choose_client(provider, api_key=claude_key or None)


@st.cache_resource(show_spinner="Embedding the catalog (cached after the first run)...")
def semantic_index(path: str, gemini_key: str):
    """The embedded songs and notes for embedding/hybrid retrieval, or None if embedding fails."""
    songs, knowledge_base = load_data(path)
    try:
        return build_index(songs, knowledge_base, gemini_key)
    except EmbeddingError:
        return None


def songs_table(candidates):
    """Scorer output with exact points, for the debug view and the Profile demo."""
    return pd.DataFrame([
        {"Title": song["title"], "Artist": song["artist"], "Genre": song["genre"], "Mood": song["mood"],
         "Energy": song["energy"], "Score": round(score, 2), "Why it matched": reasons or "nothing"}
        for song, score, reasons in candidates
    ])


MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|$~])")


def md(text: str) -> str:
    """Song titles and reasons shown as plain text inside Markdown (no stray bold, links or LaTeX)."""
    return MARKDOWN_SPECIAL.sub(r"\\\1", str(text))


def song_card(song, reason, link):
    """One result: cover, title, artist, genre/mood, a plain-English reason and a Spotify button."""
    with st.container(border=True):
        if link.image_url:
            cover, body = st.columns([1, 7], vertical_alignment="center")
            cover.image(link.image_url, width=72)
        else:
            body = st.container()
        body.markdown(f"**{md(song['title'])}** · {md(song['artist'])}")
        body.caption(f"{song['genre']} · {song['mood']}")
        body.markdown(md(reason))
        body.link_button("Open in Spotify", link.url,
                         help=None if link.matched else "Searches Spotify for this song")


def handle_spotify_callback(config):
    """Spotify redirects back here (?code=..&state=..) after a Save to Spotify login,
    usually in a new tab. Finish the login, save the playlist, then clear the URL."""
    params = st.query_params
    if "state" not in params or ("code" not in params and "error" not in params):
        return
    code, state, error = params.get("code"), params.get("state"), params.get("error")
    st.query_params.clear()
    if error:
        st.session_state["spotify_notice"] = ("warning", f"Spotify login was cancelled ({error}).", "")
        return
    try:
        token, pending = spotify.complete_login(code, state, config)
    except spotify.SpotifyError as failure:
        st.session_state["spotify_notice"] = ("error", str(failure), "")
        return
    st.session_state["spotify_token"] = token  # this browser session only; never logged or saved
    outcome = spotify.save_playlist(token, pending["mood"], pending["track_ids"], config)
    remember_save(outcome)


def remember_save(outcome):
    if outcome.token is None:
        st.session_state.pop("spotify_token", None)
    else:
        st.session_state["spotify_token"] = outcome.token
    if outcome.ok:
        st.session_state["spotify_notice"] = ("success", outcome.message, outcome.playlist_url)
    elif outcome.not_allowlisted:
        st.session_state["spotify_notice"] = (
            "warning", outcome.message + ". The Open in Spotify buttons on the song cards still work.", "")
    else:
        st.session_state["spotify_notice"] = ("error", outcome.message, "")


def show_spotify_notice():
    notice = st.session_state.pop("spotify_notice", None)
    if notice:
        kind, message, url = notice
        getattr(st, kind)(message)
        if url:
            st.link_button("Open the playlist in Spotify", url)


def spotify_save_section(result, links, config):
    st.subheader("Save to Spotify")
    show_spotify_notice()
    if not config.can_save:
        st.caption("Spotify saving is not set up (SPOTIFY_CLIENT_ID is missing). See the README.")
        return
    track_ids = [link.track_id for link in links if link.matched]
    if not track_ids:
        st.caption("None of these songs were found on Spotify, so there is nothing to save. "
                   "Use the Open in Spotify buttons on the song cards instead.")
        return
    mood = (result.prefs or {}).get("mood") or "mix"
    name = spotify.playlist_name(mood)
    st.caption(f"Creates a private playlist “{name}” with the {len(track_ids)} songs found on Spotify. "
               "Only testers invited to this Spotify app can save while it is in Development Mode.")
    if st.session_state.get("spotify_token"):
        if st.button("Save to Spotify"):
            with st.spinner("Saving to Spotify..."):
                remember_save(spotify.save_playlist(st.session_state["spotify_token"], mood, track_ids, config))
            st.rerun()
        return
    key = (mood, tuple(track_ids))
    login = st.session_state.get("spotify_login")
    if not login or login[0] != key:  # one login link per result, not one per rerun
        login = (key, spotify.begin_save(mood, track_ids, config))
        st.session_state["spotify_login"] = login
    st.link_button("Save to Spotify (log in)", login[1])
    st.caption("Opens Spotify in a new tab; after you log in, the playlist is created there.")


try:
    SONGS_FILE = songs_path()
    songs, knowledge_base = load_data(SONGS_FILE)
except (OSError, ValueError, KeyError) as error:
    st.error(f"Could not load data files: {error}")
    st.stop()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Mode",
        ["RAG", "Agent"],
        help="RAG: fixed retrieve → generate → check pipeline. "
             "Agent: the model plans its own steps, calls retrieval tools and checks its picks.",
    )
    provider = PROVIDERS[st.radio(
        "AI model", list(PROVIDERS), index=0,
        help="Auto uses the first that works: Gemini if GEMINI_API_KEY is set, then Claude if "
             "ANTHROPIC_API_KEY is set, then Ollama if it's running, else offline templates. "
             "Gemini has a free tier; Ollama runs a free model on your computer; Claude needs a paid key.",
    )]
    api_key = ""
    if provider == "claude":
        api_key = st.text_input(
            "Anthropic API key (optional)", type="password",
            help="Overrides ANTHROPIC_API_KEY from .env for this session only; never saved.",
        ).strip()
    gemini_key = "" if provider == "offline" else find_gemini_key()
    default_retrieval = resolve_retrieval(None, provider == "offline", bool(gemini_key))
    retrieval = st.radio(
        "Retrieval", list(RETRIEVAL_MODES), index=RETRIEVAL_MODES.index(default_retrieval), horizontal=True,
        disabled=not gemini_key or mode == "Agent",
        help="features: genre, mood and energy targets (no network). embeddings: Gemini embeddings of the request "
             "vs. each song. hybrid: both blended. Embeddings need GEMINI_API_KEY; agent mode always uses features.",
    )
    retrieval = resolve_retrieval(retrieval, provider == "offline", bool(gemini_key))
    index = semantic_index(SONGS_FILE, gemini_key) if retrieval != "features" and mode != "Agent" else None
    if retrieval != "features" and index is None and mode != "Agent":
        st.caption("Embeddings unavailable right now: using feature retrieval.")
    choice = provider_status(provider, find_api_key(api_key) if provider == "claude" else "")
    client = choice.client
    st.caption(f"Active: {choice.caption}")
    if choice.error:  # only possible when this provider was picked explicitly, never in Auto
        st.error(choice.error)
        st.caption("Using template answers until this is fixed. Click Rerun after fixing it.")

st.title("🎵 MoodTune")
st.caption("Describe what you want to listen to. Answers come only from songs and notes retrieved from this project's data.")

spotify_config = spotify.load_config()
handle_spotify_callback(spotify_config)
if not st.session_state.get("result"):
    show_spotify_notice()  # e.g. in the tab Spotify's login opened, where there is no answer on screen

tab_ask, tab_profiles, tab_catalog = st.tabs(["Ask", "Profile demo", "Catalog"])

# ---------------------------------------------------------------- ask
with tab_ask:
    with st.form("ask"):
        query = st.text_input("Your request", placeholder="e.g. chill lo-fi music for studying late at night",
                              key="request_text")
        submitted = st.form_submit_button("Recommend")

    if submitted or st.session_state.pop("run_example", False):
        # Keep the answer in the session so buttons below it (Save to Spotify) don't wipe it.
        st.session_state.pop("result", None)
        try:
            with st.spinner("The agent is planning and checking..." if mode == "Agent" else "Retrieving and generating..."):
                if mode == "Agent":
                    answer = ask_agent(query, songs, knowledge_base, client)
                else:
                    answer = ask(query, songs, knowledge_base, client, retrieval=retrieval, index=index)
                st.session_state["result"] = (answer, mode)
        except ValueError as error:
            st.warning(str(error))
        except Exception as error:  # never show a raw traceback to the user
            st.error(f"Something went wrong: {error}. Details are in logs/vibematch.log.")

    if st.session_state.get("result"):
        result, result_mode = st.session_state["result"]
        label = SOURCE_LABELS.get(result.source, result.source).format(model=result.model or "AI model")
        (st.success if result.source in ("claude", "agent") else st.info)(label)
        log_text = " ".join(result.log)
        if "RateLimitError" in log_text:
            st.warning(f"{result.model or 'The AI model'} hit its rate limit mid-request, so this answer was made "
                       "offline from the same retrieved data. Wait a minute and try again.")
        elif "AuthenticationError" in log_text:
            st.error("Claude rejected the API key (401). Check that you pasted a complete, active key "
                     "from platform.claude.com → API Keys. Showing the template answer instead.")
        elif "PermissionDeniedError" in log_text or "credit balance" in log_text.lower():
            st.error("The API key works but the account can't make requests. Check Billing / credits "
                     "on platform.claude.com.")
        elif "API error" in log_text:
            st.warning("The AI model call failed mid-request, so this answer was made offline from the same "
                       "retrieved data. See the pipeline log below for details.")
        if not result.candidates:  # not understood: show the message and the example requests
            st.markdown(md(result.answer))
            if result.suggestions:
                st.caption("Click one to try it, or copy it into the box above:")
                for column, example in zip(st.columns(len(result.suggestions)), result.suggestions):
                    column.button(example, on_click=use_example, args=(example,), key=f"example: {example}",
                                  width="stretch")
        else:
            from_model = result.source in ("claude", "agent")
            links = spotify.link_songs([song for song, _, _ in result.candidates], spotify_config)
            link_for = {id(song): link for (song, _, _), link in zip(result.candidates, links)}
            model_reasons, other_lines = split_answer(result.answer)
            for line in other_lines:  # weak-match notes and tips around the picks
                if line.startswith("These are weak matches"):
                    st.warning(line.replace(" The closest songs are:", ""))
                elif line.startswith("Tip: "):
                    st.caption(f"💡 {line}")
                elif from_model:
                    st.markdown(md(line))
            if from_model and not set(model_reasons) & {s["title"].lower() for s, _, _ in result.candidates}:
                st.markdown(md(result.answer))  # the model's answer didn't follow the list format

            st.subheader("Your songs")
            for song, raw_reason, model_reason in picked_songs(result.answer, result.candidates, from_model):
                song_card(song, model_reason or plain_reason(song, result.prefs, raw_reason), link_for[id(song)])

            spotify_save_section(result, links, spotify_config)

        with st.expander("How this was picked", expanded=False):
            st.caption(f"Mode: {result_mode}. {label}.")
            st.markdown(f"**Retrieval mode:** {RETRIEVAL_LABELS.get(result.retrieval, result.retrieval)}")
            if result.candidates:
                st.markdown("**Retrieved notes**")
                if result.notes:
                    for note in result.notes:
                        st.markdown(f"*{md(note['title'])}*: {md(note['text'])}")
                else:
                    st.write("No notes matched.")
                st.markdown("**Targets used**")
                st.json(result.prefs or {})
                st.markdown("**Raw scores** (every retrieved song, highest first)")
                st.dataframe(songs_table(result.candidates), hide_index=True, width="stretch")
                st.markdown("**Full answer text**")
                st.text(result.answer)
            st.markdown("**Pipeline log** (also saved to `logs/vibematch.log`)")
            for line in result.log:
                st.markdown(f"- {md(line)}")

# ---------------------------------------------------------------- profiles
with tab_profiles:
    st.write("The original MoodTune 1.0 scorer on hand-written profiles, including adversarial ones. No AI involved.")
    names = [name for name, _ in PROFILES]
    choice = st.selectbox("Profile", names)
    prefs = dict(PROFILES)[choice]
    st.json(prefs)
    st.dataframe(
        songs_table([(s, score, reasons) for s, score, reasons in recommend_songs(prefs, songs, k=5)]),
        hide_index=True, width="stretch",
    )

# ---------------------------------------------------------------- catalog
with tab_catalog:
    st.write(f"{len(songs)} songs in `{Path(SONGS_FILE).as_posix()}`. Real tracks from the Spotify Tracks Dataset "
             "(Hugging Face, BSD license): every number comes from the dataset; `mood_source` says whether the "
             "mood came from the genre or from energy and valence. Rebuild with `python -m src.build_catalog`.")
    st.dataframe(pd.DataFrame(songs), hide_index=True, width="stretch")
