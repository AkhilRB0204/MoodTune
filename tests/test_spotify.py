"""Spotify integration tests. All HTTP is mocked: FakeSpotify replaces src.spotify.http_request."""

import base64
import hashlib
from urllib.parse import parse_qs, urlparse

import pytest

from src import spotify

CONFIG = spotify.SpotifyConfig(client_id="cid", client_secret="csecret", redirect_uri="http://127.0.0.1:8501")
NOW = 1_000_000.0


class FakeSpotify:
    """Answers each call with the next queued response for its (method, path); records every call."""

    def __init__(self, monkeypatch):
        self.responses = {}
        self.calls = []
        monkeypatch.setattr(spotify, "http_request", self)

    def add(self, method, path, status, payload=None):
        self.responses.setdefault((method, path), []).append((status, payload or {}))
        return self

    def __call__(self, method, url, *, headers=None, params=None, form=None, json_body=None):
        path = url.replace(spotify.API, "").replace(spotify.ACCOUNTS, "")
        self.calls.append({"method": method, "path": path, "headers": headers or {}, "params": params,
                           "form": form, "json": json_body})
        queue = self.responses.get((method, path))
        if not queue:
            raise AssertionError(f"unexpected call {method} {path}")
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def paths(self):
        return [(c["method"], c["path"]) for c in self.calls]


def app_token(value="app-token", expires_in=3600):
    return {"access_token": value, "token_type": "Bearer", "expires_in": expires_in}


def track(track_id="t1", artist="Neon Echo"):
    return {
        "id": track_id, "name": "Sunrise City", "artists": [{"name": artist}],
        "album": {"images": [{"url": "https://i.scdn.co/image/big"}, {"url": "https://i.scdn.co/image/small"}]},
        "external_urls": {"spotify": f"https://open.spotify.com/track/{track_id}"},
    }


def search_results(*tracks):
    return {"tracks": {"items": list(tracks)}}


# ---------------------------------------------------------------- Level 1: search links

def test_search_match_returns_track_url_art_and_id(monkeypatch):
    fake = FakeSpotify(monkeypatch).add("POST", "/api/token", 200, app_token())
    fake.add("GET", "/search", 200, search_results(track(artist="The Neon Echo")))

    link = spotify.find_track("Sunrise City", "Neon Echo", CONFIG, now=NOW)

    assert link.matched and link.track_id == "t1"
    assert link.url == "https://open.spotify.com/track/t1"
    assert link.image_url == "https://i.scdn.co/image/big"
    search = fake.calls[1]
    assert search["params"]["type"] == "track" and search["params"]["limit"] == 1
    assert "Sunrise City" in search["params"]["q"] and "Neon Echo" in search["params"]["q"]
    assert search["headers"]["Authorization"] == "Bearer app-token"
    # client credentials: id and secret sent as HTTP Basic auth
    expected = base64.b64encode(b"cid:csecret").decode()
    assert fake.calls[0]["headers"]["Authorization"] == f"Basic {expected}"
    assert fake.calls[0]["form"] == {"grant_type": "client_credentials"}


def test_results_and_token_are_cached(monkeypatch):
    fake = FakeSpotify(monkeypatch).add("POST", "/api/token", 200, app_token())
    fake.add("GET", "/search", 200, search_results(track()))

    spotify.find_track("Sunrise City", "Neon Echo", CONFIG, now=NOW)
    spotify.find_track("sunrise city", "neon echo", CONFIG, now=NOW + 5)  # same song: cache hit
    fake.add("GET", "/search", 200, search_results(track("t2", "LoRoom")))
    spotify.find_track("Midnight Coding", "LoRoom", CONFIG, now=NOW + 10)  # new song: token reused

    assert fake.paths() == [("POST", "/api/token"), ("GET", "/search"), ("GET", "/search")]


def test_artist_mismatch_is_rejected(monkeypatch):
    fake = FakeSpotify(monkeypatch).add("POST", "/api/token", 200, app_token())
    fake.add("GET", "/search", 200, search_results(track(artist="Some Cover Band")))

    link = spotify.find_track("Sunrise City", "Neon Echo", CONFIG, now=NOW)

    assert not link.matched and link.track_id == "" and link.image_url == ""
    assert link.url == "https://open.spotify.com/search/Sunrise%20City%20Neon%20Echo"


def test_search_403_falls_back_and_stops_calling(monkeypatch):
    fake = FakeSpotify(monkeypatch).add("POST", "/api/token", 200, app_token())
    fake.add("GET", "/search", 403, {"error": {"status": 403, "message": "Forbidden"}})

    links = spotify.link_songs([{"title": "Sunrise City", "artist": "Neon Echo"},
                                {"title": "Storm Runner", "artist": "Voltline"}], CONFIG)

    assert [link.matched for link in links] == [False, False]
    assert links[1].url.startswith("https://open.spotify.com/search/")
    assert fake.paths().count(("GET", "/search")) == 1  # blocked after the first 403


def test_network_error_and_missing_config_fall_back():
    # conftest makes every HTTP call raise OSError
    link = spotify.find_track("Sunrise City", "Neon Echo", CONFIG, now=NOW)
    assert not link.matched and "open.spotify.com/search/" in link.url
    unconfigured = spotify.find_track("Sunrise City", "Neon Echo", spotify.SpotifyConfig(), now=NOW)
    assert not unconfigured.matched


def test_expired_app_token_is_refreshed(monkeypatch):
    fake = FakeSpotify(monkeypatch)
    fake.add("POST", "/api/token", 200, app_token("old", expires_in=3600))
    fake.add("POST", "/api/token", 200, app_token("new", expires_in=3600))
    fake.add("GET", "/search", 200, search_results(track()))

    spotify.find_track("Sunrise City", "Neon Echo", CONFIG, now=NOW)
    spotify.find_track("Storm Runner", "Voltline", CONFIG, now=NOW + 3600)  # old token has expired

    assert fake.paths().count(("POST", "/api/token")) == 2
    assert fake.calls[-1]["headers"]["Authorization"] == "Bearer new"


def test_401_during_search_refreshes_token_once(monkeypatch):
    fake = FakeSpotify(monkeypatch)
    fake.add("POST", "/api/token", 200, app_token("revoked")).add("POST", "/api/token", 200, app_token("fresh"))
    fake.add("GET", "/search", 401, {}).add("GET", "/search", 200, search_results(track()))

    link = spotify.find_track("Sunrise City", "Neon Echo", CONFIG, now=NOW)

    assert link.matched
    assert [c["headers"].get("Authorization") for c in fake.calls if c["path"] == "/search"] == [
        "Bearer revoked", "Bearer fresh"]


def test_artist_normalization():
    assert spotify.normalize_artist("The Créekside  Pickers") == spotify.normalize_artist("creekside pickers")
    assert spotify.normalize_artist("Neon Echo") != spotify.normalize_artist("Neon Echoes")


# ---------------------------------------------------------------- Level 2: Save to Spotify

def start_login(mood="chill", track_ids=("t1", "t2")):
    url = spotify.begin_save(mood, list(track_ids), CONFIG, now=NOW)
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


def user_token(expires_in=3600):
    return {"access_token": "user-token", "refresh_token": "refresh-1", "expires_in": expires_in}


def test_login_url_uses_pkce_and_private_scope():
    query = start_login()
    assert query["response_type"] == "code" and query["client_id"] == "cid"
    assert query["scope"] == "playlist-modify-private"
    assert query["code_challenge_method"] == "S256"
    assert query["redirect_uri"] == "http://127.0.0.1:8501"
    verifier = spotify._pending_logins[query["state"]]["verifier"]
    digest = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    assert query["code_challenge"] == digest and 43 <= len(verifier) <= 128


def test_pkce_callback_success(monkeypatch):
    query = start_login("chill", ["t1", "t2"])
    verifier = spotify._pending_logins[query["state"]]["verifier"]
    fake = FakeSpotify(monkeypatch).add("POST", "/api/token", 200, user_token())

    token, pending = spotify.complete_login("auth-code", query["state"], CONFIG, now=NOW + 30)

    assert token["access_token"] == "user-token" and token["expires_at"] == NOW + 30 + 3600
    assert pending["mood"] == "chill" and pending["track_ids"] == ["t1", "t2"]
    form = fake.calls[0]["form"]
    assert form["grant_type"] == "authorization_code" and form["code"] == "auth-code"
    assert form["code_verifier"] == verifier and form["client_id"] == "cid"
    assert "client_secret" not in form  # PKCE: no secret in the browser flow
    with pytest.raises(spotify.SpotifyError, match="expired or was already used"):
        spotify.complete_login("auth-code", query["state"], CONFIG, now=NOW + 31)  # state works once


def test_callback_with_unknown_or_old_state_fails(monkeypatch):
    FakeSpotify(monkeypatch)  # any HTTP call would fail the test
    with pytest.raises(spotify.SpotifyError):
        spotify.complete_login("code", "forged-state", CONFIG, now=NOW)
    query = start_login()
    with pytest.raises(spotify.SpotifyError):
        spotify.complete_login("code", query["state"], CONFIG, now=NOW + spotify.LOGIN_TTL_SECONDS + 1)


def test_playlist_creation(monkeypatch):
    fake = FakeSpotify(monkeypatch)
    fake.add("POST", "/me/playlists", 201, {"id": "p1", "external_urls": {"spotify": "https://open.spotify.com/playlist/p1"}})
    fake.add("POST", "/playlists/p1/items", 201, {"snapshot_id": "s1"})
    token = spotify._with_expiry(user_token(), NOW)

    outcome = spotify.save_playlist(token, "chill", ["t1", "t2", "t1", ""], CONFIG, now=NOW)

    assert outcome.ok and outcome.added == 2
    assert outcome.playlist_url == "https://open.spotify.com/playlist/p1"
    assert "MoodTune: Chill" in outcome.message
    create, add = fake.calls
    assert create["json"]["name"] == "MoodTune: Chill" and create["json"]["public"] is False
    assert create["json"]["description"] == "Recommended by MoodTune"
    assert add["json"] == {"uris": ["spotify:track:t1", "spotify:track:t2"]}
    assert add["headers"]["Authorization"] == "Bearer user-token"


def test_expired_user_token_is_refreshed_before_saving(monkeypatch):
    fake = FakeSpotify(monkeypatch)
    fake.add("POST", "/api/token", 200, {"access_token": "user-token-2", "expires_in": 3600})
    fake.add("POST", "/me/playlists", 201, {"id": "p1"})
    fake.add("POST", "/playlists/p1/items", 201, {})
    token = spotify._with_expiry(user_token(expires_in=60), NOW - 3600)

    outcome = spotify.save_playlist(token, "happy", ["t1"], CONFIG, now=NOW)

    assert outcome.ok
    assert fake.calls[0]["form"] == {"grant_type": "refresh_token", "refresh_token": "refresh-1", "client_id": "cid"}
    assert outcome.token["access_token"] == "user-token-2"
    assert outcome.token["refresh_token"] == "refresh-1"  # kept when Spotify doesn't send a new one


def test_failed_refresh_logs_the_user_out(monkeypatch):
    FakeSpotify(monkeypatch).add("POST", "/api/token", 400, {"error": "invalid_grant"})
    token = spotify._with_expiry(user_token(expires_in=60), NOW - 3600)

    outcome = spotify.save_playlist(token, "happy", ["t1"], CONFIG, now=NOW)

    assert not outcome.ok and outcome.token is None and "log in again" in outcome.message


def test_not_allowlisted_403_shows_message(monkeypatch):
    FakeSpotify(monkeypatch).add("POST", "/me/playlists", 403, {"error": {"status": 403}})
    token = spotify._with_expiry(user_token(), NOW)

    outcome = spotify.save_playlist(token, "chill", ["t1"], CONFIG, now=NOW)

    assert not outcome.ok and outcome.not_allowlisted
    assert outcome.message == ("Saving playlists is limited to invited testers while MoodTune is in "
                               "Spotify's Development Mode")


def test_nothing_to_save_makes_no_calls(monkeypatch):
    fake = FakeSpotify(monkeypatch)
    outcome = spotify.save_playlist(spotify._with_expiry(user_token(), NOW), "chill", [], CONFIG, now=NOW)
    assert not outcome.ok and fake.calls == []


def test_tokens_are_never_logged(monkeypatch, caplog):
    caplog.set_level("DEBUG")
    fake = FakeSpotify(monkeypatch).add("POST", "/api/token", 200, app_token("secret-app-token"))
    fake.add("GET", "/search", 500, {})
    spotify.find_track("Sunrise City", "Neon Echo", CONFIG, now=NOW)
    FakeSpotify(monkeypatch).add("POST", "/me/playlists", 500, {})
    spotify.save_playlist(spotify._with_expiry(user_token(), NOW), "chill", ["t1"], CONFIG, now=NOW)
    assert caplog.records  # the failure was logged ...
    assert "secret-app-token" not in caplog.text and "user-token" not in caplog.text  # ... without tokens


# ---------------------------------------------------------------- Level 1: songs with a Spotify ID in the catalog

def test_known_id_links_directly_and_fetches_art_without_search(monkeypatch):
    fake = FakeSpotify(monkeypatch).add("POST", "/api/token", 200, app_token())
    fake.add("GET", "/tracks/abc123", 200, track("abc123"))

    links = spotify.link_songs([{"title": "Sunrise City", "artist": "Neon Echo", "spotify_id": "abc123"}], CONFIG)
    again = spotify.known_track("abc123", CONFIG)  # cached

    assert links[0].matched and links[0].track_id == "abc123"
    assert links[0].url == "https://open.spotify.com/track/abc123"
    assert links[0].image_url == "https://i.scdn.co/image/big" and again == links[0]
    assert ("GET", "/search") not in fake.paths() and fake.paths().count(("GET", "/tracks/abc123")) == 1


def test_known_id_still_links_when_spotify_fails_or_is_not_configured():
    # conftest makes every HTTP call raise OSError
    failed = spotify.known_track("abc123", CONFIG)
    unconfigured = spotify.known_track("abc123", spotify.SpotifyConfig())
    for link in (failed, unconfigured):
        assert link.matched and link.track_id == "abc123" and link.image_url == ""
        assert link.url == "https://open.spotify.com/track/abc123"


def test_real_catalog_has_a_spotify_id_for_every_song():
    from src.recommender import load_songs
    songs = load_songs("data/songs.csv")
    assert songs and all(len(s["spotify_id"]) == 22 for s in songs)
