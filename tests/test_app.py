"""Smoke tests for the Streamlit page, run offline with Streamlit's AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run_app():
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    assert not app.exception
    return app


def test_app_answers_a_request_offline():
    app = run_app()
    model_choice = [r for r in app.radio if r.label == "AI model"][0]
    model_choice.set_value("Offline (no AI)").run()
    request_box = [box for box in app.text_input if box.label == "Your request"][0]
    request_box.input("music for the gym")
    app.button[0].click().run()

    assert not app.exception
    shown = " ".join(block.value for block in app.text)
    assert "Storm Runner" in shown or "Gym Hero" in shown


def test_app_rejects_empty_request():
    app = run_app()
    [r for r in app.radio if r.label == "AI model"][0].set_value("Offline (no AI)").run()
    app.button[0].click().run()
    assert any("describe what you want" in w.value for w in app.warning)


def test_app_shows_spotify_search_links_without_credentials():
    app = run_app()
    [r for r in app.radio if r.label == "AI model"][0].set_value("Offline (no AI)").run()
    [box for box in app.text_input if box.label == "Your request"][0].input("music for the gym")
    app.button[0].click().run()

    assert not app.exception
    table = app.dataframe[0].value
    assert table["On Spotify"].eq("search link").all()
    assert table["Spotify"].str.startswith("https://open.spotify.com/search/").all()
    assert any("SPOTIFY_CLIENT_ID is missing" in c.value for c in app.caption)


def test_app_offers_clickable_examples_for_gibberish_and_runs_one():
    app = run_app()
    [r for r in app.radio if r.label == "AI model"][0].set_value("Offline (no AI)").run()
    other_tables = len(app.dataframe)  # the Profile demo and Catalog tabs
    [box for box in app.text_input if box.label == "Your request"][0].input("🔥🔥🔥")
    app.button[0].click().run()

    assert not app.exception
    assert any("couldn't tell what you're looking for" in i.value for i in app.info)
    assert len(app.dataframe) == other_tables  # no songs table when nothing was understood
    examples = [b for b in app.button if b.label == "upbeat songs for the gym"]
    assert examples

    examples[0].click().run()

    assert not app.exception
    assert [box for box in app.text_input if box.label == "Your request"][0].value == "upbeat songs for the gym"
    assert len(app.dataframe) == other_tables + 1
    assert "Gym Hero" in " ".join(t.value for t in app.text) or "Storm Runner" in " ".join(t.value for t in app.text)
