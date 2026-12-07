"""Smoke tests for the Streamlit page, run offline with Streamlit's AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
DEBUG = "How this was picked"


def run_app():
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    assert not app.exception
    return app


def ask_offline(request):
    app = run_app()
    [r for r in app.radio if r.label == "AI model"][0].set_value("Offline (no AI)").run()
    [box for box in app.text_input if box.label == "Your request"][0].input(request)
    app.button[0].click().run()
    assert not app.exception
    return app


def unescape(text):
    return text.replace("\\", "")


def main_view_text(app):
    """Markdown shown outside the "How this was picked" expander, without Markdown escapes."""
    debug = [e for e in app.expander if e.label == DEBUG]
    inside = {m.value for e in debug for m in e.markdown}
    return " ".join(unescape(m.value) for m in app.markdown if m.value not in inside)


def spotify_buttons(app):
    return [b for b in app.get("link_button") if b.proto.label == "Open in Spotify"]


def test_page_is_called_moodtune():
    app = run_app()
    assert app.title[0].value == "🎵 MoodTune"
    source = Path(APP).read_text()
    assert 'page_title="MoodTune"' in source and "VibeMatch" not in source


def test_app_answers_a_request_offline_with_song_cards():
    app = ask_offline("music for the gym")
    shown = main_view_text(app)
    assert "Storm Runner" in shown or "Gym Hero" in shown
    assert "Matches your 'intense' mood" in shown
    assert len(spotify_buttons(app)) == 3  # one card per pick


def test_main_view_has_plain_reasons_and_no_scores():
    app = ask_offline("chill lofi music for studying")
    shown = main_view_text(app)
    assert "(+" not in shown and "near target" not in shown and "genre match" not in shown
    assert "BPM)" in shown
    assert not any("(+" in unescape(c.value) for c in app.caption)


def test_debug_details_are_in_one_collapsed_expander():
    app = ask_offline("chill lofi music for studying")
    debug = [e for e in app.expander if e.label == DEBUG]
    assert len(debug) == 1 and debug[0].proto.expanded is False
    inside = " ".join(unescape(m.value) for m in debug[0].markdown)
    for section in ("Retrieved notes", "Targets used", "Raw scores", "Pipeline log"):
        assert section in inside
    assert debug[0].json and debug[0].dataframe  # targets JSON and the raw score table
    assert "(+" in debug[0].dataframe[0].value["Why it matched"].iloc[0]  # exact points live here
    assert not [e for e in app.expander if e.label != DEBUG]  # no other debug panels


def test_app_rejects_empty_request():
    app = run_app()
    [r for r in app.radio if r.label == "AI model"][0].set_value("Offline (no AI)").run()
    app.button[0].click().run()
    assert any("describe what you want" in w.value for w in app.warning)


def test_app_shows_spotify_search_links_without_credentials():
    app = ask_offline("music for the gym")
    buttons = spotify_buttons(app)
    assert buttons and all(b.proto.url.startswith("https://open.spotify.com/search/") for b in buttons)
    assert any("SPOTIFY_CLIENT_ID is missing" in c.value for c in app.caption)


def test_app_offers_clickable_examples_for_gibberish_and_runs_one():
    app = ask_offline("🔥🔥🔥")
    assert any("couldn't tell what you're looking for" in i.value for i in app.info)
    assert not spotify_buttons(app)  # no song cards when nothing was understood
    examples = [b for b in app.button if b.label == "upbeat songs for the gym"]
    assert examples

    examples[0].click().run()

    assert not app.exception
    assert [box for box in app.text_input if box.label == "Your request"][0].value == "upbeat songs for the gym"
    assert len(spotify_buttons(app)) == 3
    shown = main_view_text(app)
    assert "Gym Hero" in shown or "Storm Runner" in shown
