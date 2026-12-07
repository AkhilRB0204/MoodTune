from pathlib import Path

import pytest

DEMO_SONGS = str(Path(__file__).resolve().parent / "fixtures" / "demo_songs.csv")


@pytest.fixture(autouse=True)
def offline_settings(monkeypatch, tmp_path):
    """Keep tests offline and independent of the developer's machine:
    no Claude key, .env lookups point at a missing file, and Ollama points at a closed port."""
    for name in ("ANTHROPIC_API_KEY", "VIBEMATCH_PROVIDER", "OLLAMA_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")
    # Tests run on the 20 made-up songs, so they don't change when the real catalog is rebuilt.
    monkeypatch.setenv("VIBEMATCH_SONGS", DEMO_SONGS)
    monkeypatch.setattr("src.rag.ENV_PATH", str(tmp_path / "missing.env"))

    # Spotify: no credentials, no st.secrets, empty caches, and no real HTTP.
    from src import spotify

    for name in ("SPOTIFY_CLIENT_ID", "SPOTIFY_CLIENT_SECRET", "SPOTIFY_REDIRECT_URI"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(spotify, "read_secret", lambda name: "")

    def no_network(*args, **kwargs):
        raise OSError("network disabled in tests")

    monkeypatch.setattr(spotify, "http_request", no_network)
    spotify.reset_caches()
    yield
    spotify.reset_caches()
