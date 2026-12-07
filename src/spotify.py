"""
Spotify integration for VibeMatch, in two levels.

Level 1 (every visitor): link each recommended song to Spotify.
    Uses the Client Credentials flow (app-only token, no user login) and the
    Search endpoint. A result is accepted only when its artist matches the
    catalog artist. If Spotify is not configured, Search is blocked for this
    app (403) or anything fails, the song gets an open.spotify.com/search link
    instead. Level 1 never raises: recommendations must never break.

Level 2 (users allowlisted in the Spotify app's Development Mode):
    "Save to Spotify" logs the user in with the Authorization Code flow with
    PKCE (scope playlist-modify-private), creates a private playlist named
    "MoodTune: <mood>" (MoodTune is the app's name on Spotify) and adds the matched tracks. A 403 means the user is
    not allowlisted; the caller shows NOT_ALLOWLISTED_MESSAGE.

Tokens are never logged. User tokens live only in the caller's session
(st.session_state in app.py); this module keeps only the app-only token and
short-lived PKCE login state (verifier + what to save, no tokens).

Settings (st.secrets, shell environment, or .env):
    SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, SPOTIFY_REDIRECT_URI
"""

import base64
import hashlib
import json
import logging
import re
import secrets
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from src.rag import setting

logger = logging.getLogger(__name__)

ACCOUNTS = "https://accounts.spotify.com"
API = "https://api.spotify.com/v1"
SCOPE = "playlist-modify-private"
DEFAULT_REDIRECT_URI = "http://127.0.0.1:8501"
TIMEOUT_SECONDS = 10
EXPIRY_MARGIN_SECONDS = 60      # refresh tokens this long before they expire
SEARCH_BLOCK_SECONDS = 3600     # after a 403 from Search, stop trying for an hour
LOGIN_TTL_SECONDS = 600         # a "Save to Spotify" login link works for 10 minutes

# The name users see on Spotify: the app's name in the Spotify dashboard and on its login screen,
# playlist names and descriptions, and the not-allowlisted message.
SPOTIFY_APP_NAME = "MoodTune"

NOT_ALLOWLISTED_MESSAGE = (
    f"Saving playlists is limited to invited testers while {SPOTIFY_APP_NAME} is in Spotify's Development Mode"
)


class SpotifyError(Exception):
    """A Spotify call failed. status is the HTTP status (0 for network errors)."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


@dataclass
class SpotifyConfig:
    client_id: str = ""
    client_secret: str = ""
    redirect_uri: str = DEFAULT_REDIRECT_URI

    @property
    def can_search(self) -> bool:      # Level 1 needs the app's id and secret
        return bool(self.client_id and self.client_secret)

    @property
    def can_save(self) -> bool:        # Level 2 (PKCE) needs only the id
        return bool(self.client_id)


@dataclass
class TrackLink:
    """Where a recommended song points on Spotify."""
    url: str
    matched: bool = False
    track_id: str = ""
    image_url: str = ""


@dataclass
class SaveResult:
    ok: bool
    message: str
    playlist_url: str = ""
    added: int = 0
    not_allowlisted: bool = False
    token: Optional[Dict] = None       # possibly refreshed user token, for the caller's session


# ---------------------------------------------------------------- settings

def read_secret(name: str) -> str:
    """A value from Streamlit's st.secrets, or "" when there is none (or no Streamlit)."""
    try:
        import streamlit as st
        return str(st.secrets.get(name, "") or "").strip()
    except Exception:  # no secrets.toml, or not running under Streamlit
        return ""


def load_config() -> SpotifyConfig:
    def get(name: str, default: str = "") -> str:
        return read_secret(name) or setting(name, default)

    return SpotifyConfig(
        client_id=get("SPOTIFY_CLIENT_ID"),
        client_secret=get("SPOTIFY_CLIENT_SECRET"),
        redirect_uri=get("SPOTIFY_REDIRECT_URI", DEFAULT_REDIRECT_URI),
    )


# ---------------------------------------------------------------- HTTP

def http_request(method: str, url: str, *, headers: Optional[Dict] = None, params: Optional[Dict] = None,
                 form: Optional[Dict] = None, json_body=None) -> Tuple[int, Dict]:
    """One HTTP call. Returns (status, parsed JSON or {}). Raises OSError on network errors.
    Tests replace this function, so nothing else in this module touches the network."""
    if not url.startswith((ACCOUNTS + "/", API + "/")):  # only ever talk to Spotify over https
        raise ValueError("refusing a non-Spotify URL")
    if params:
        url = f"{url}?{urlencode(params)}"
    headers = dict(headers or {})
    data = None
    if form is not None:
        data = urlencode(form).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    elif json_body is not None:
        data = json.dumps(json_body).encode()
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            status, body = response.status, response.read()
    except HTTPError as error:
        status, body = error.code, error.read()
    try:
        payload = json.loads(body) if body else {}
    except ValueError:
        payload = {}
    return status, payload if isinstance(payload, dict) else {}


def _with_expiry(payload: Dict, now: float) -> Dict:
    token = dict(payload)
    token["expires_at"] = now + float(payload.get("expires_in", 3600))
    return token


def _expired(token: Optional[Dict], now: float) -> bool:
    return not token or token.get("expires_at", 0) - EXPIRY_MARGIN_SECONDS <= now


# ---------------------------------------------------------------- Level 1: links for every visitor

_lock = threading.Lock()
_app_token: Dict = {}
_search_cache: Dict[Tuple[str, str], TrackLink] = {}
_search_blocked_until = 0.0


def reset_caches() -> None:
    """Forget the app token, cached search results and the Search block (used by tests)."""
    global _search_blocked_until
    with _lock:
        _app_token.clear()
        _search_cache.clear()
        _pending_logins.clear()
        _search_blocked_until = 0.0


def search_link(title: str, artist: str) -> str:
    """Fallback: a Spotify search page for the song, works without any API access."""
    return "https://open.spotify.com/search/" + quote(f"{title} {artist}", safe="")


def normalize_artist(name: str) -> str:
    """'The Créekside  Pickers' -> 'creeksidepickers': ignore case, accents, punctuation and a leading 'the'."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().casefold().strip()
    text = re.sub(r"^the\s+", "", text)
    return re.sub(r"[^a-z0-9]", "", text)


def artist_matches(catalog_artist: str, track: Dict) -> bool:
    wanted = normalize_artist(catalog_artist)
    return bool(wanted) and any(normalize_artist(a.get("name", "")) == wanted for a in track.get("artists", []))


def get_app_token(config: SpotifyConfig, now: Optional[float] = None, force: bool = False) -> str:
    """Client Credentials token, cached until shortly before it expires."""
    now = time.time() if now is None else now
    with _lock:
        if not force and not _expired(_app_token, now):
            return _app_token["access_token"]
    basic = base64.b64encode(f"{config.client_id}:{config.client_secret}".encode()).decode()
    status, payload = http_request("POST", f"{ACCOUNTS}/api/token", headers={"Authorization": f"Basic {basic}"},
                                   form={"grant_type": "client_credentials"})
    if status != 200 or "access_token" not in payload:
        raise SpotifyError(f"Spotify token request failed (HTTP {status})", status)
    with _lock:
        _app_token.clear()
        _app_token.update(_with_expiry(payload, now))
        return _app_token["access_token"]


def _search(title: str, artist: str, config: SpotifyConfig, now: float) -> TrackLink:
    params = {"q": f'track:"{title}" artist:"{artist}"', "type": "track", "limit": 1}
    status, payload = 0, {}
    for attempt in range(2):  # a 401 means the cached token expired early: refresh once and retry
        token = get_app_token(config, now, force=attempt > 0)
        status, payload = http_request("GET", f"{API}/search", headers={"Authorization": f"Bearer {token}"},
                                       params=params)
        if status != 401:
            break
    if status != 200:
        raise SpotifyError(f"Spotify search failed (HTTP {status})", status)
    for track in payload.get("tracks", {}).get("items", [])[:1]:
        if artist_matches(artist, track) and track.get("id"):
            images = track.get("album", {}).get("images", [])
            return TrackLink(
                url=track.get("external_urls", {}).get("spotify") or f"https://open.spotify.com/track/{track['id']}",
                matched=True, track_id=track["id"], image_url=images[0].get("url", "") if images else "",
            )
    return TrackLink(url=search_link(title, artist))


def find_track(title: str, artist: str, config: Optional[SpotifyConfig] = None,
               now: Optional[float] = None) -> TrackLink:
    """Level 1 for one song. Never raises: any problem gives the search-page fallback."""
    global _search_blocked_until
    config = config or load_config()
    now = time.time() if now is None else now
    key = (title.casefold().strip(), artist.casefold().strip())
    with _lock:
        if key in _search_cache:
            return _search_cache[key]
        blocked = now < _search_blocked_until
    if not config.can_search or blocked:
        return TrackLink(url=search_link(title, artist))
    try:
        link = _search(title, artist, config, now)
    except SpotifyError as error:
        if error.status == 403:
            logger.warning("Spotify Search is not available for this app (403); using search links for an hour")
            with _lock:
                _search_blocked_until = now + SEARCH_BLOCK_SECONDS
        else:
            logger.warning("Spotify lookup failed for %r: %s", title, error)
        return TrackLink(url=search_link(title, artist))  # transient: not cached, retried next time
    except Exception as error:  # network errors, bad JSON, anything else
        logger.warning("Spotify lookup failed for %r: %s", title, type(error).__name__)
        return TrackLink(url=search_link(title, artist))
    with _lock:
        _search_cache[key] = link  # matches and confirmed non-matches are both cached
    return link


def known_track(track_id: str, config: Optional[SpotifyConfig] = None, now: Optional[float] = None) -> TrackLink:
    """Level 1 for a song whose Spotify ID is already in the catalog: link it directly, no
    Search needed. The album art needs one GET /tracks/{id} call; if that fails the link still works."""
    config = config or load_config()
    now = time.time() if now is None else now
    url = f"https://open.spotify.com/track/{track_id}"
    key = ("#id", track_id)
    with _lock:
        if key in _search_cache:
            return _search_cache[key]
    if not config.can_search:
        return TrackLink(url=url, matched=True, track_id=track_id)
    try:
        status, track = 0, {}
        for attempt in range(2):
            token = get_app_token(config, now, force=attempt > 0)
            status, track = http_request("GET", f"{API}/tracks/{quote(track_id, safe='')}",
                                         headers={"Authorization": f"Bearer {token}"})
            if status != 401:
                break
    except Exception as error:
        logger.warning("Spotify track lookup failed for %s: %s", track_id, type(error).__name__)
        return TrackLink(url=url, matched=True, track_id=track_id)
    if status != 200:
        logger.warning("Spotify track lookup failed for %s (HTTP %s)", track_id, status)
        return TrackLink(url=url, matched=True, track_id=track_id)
    images = track.get("album", {}).get("images", [])
    link = TrackLink(url=track.get("external_urls", {}).get("spotify") or url, matched=True, track_id=track_id,
                     image_url=images[0].get("url", "") if images else "")
    with _lock:
        _search_cache[key] = link
    return link


def link_songs(songs: List[Dict], config: Optional[SpotifyConfig] = None) -> List[TrackLink]:
    """Level 1 for a list of songs: the catalog's Spotify ID when it has one, else Search."""
    config = config or load_config()
    return [known_track(song["spotify_id"], config) if song.get("spotify_id")
            else find_track(song["title"], song["artist"], config) for song in songs]


# ---------------------------------------------------------------- Level 2: Save to Spotify (PKCE)

_pending_logins: Dict[str, Dict] = {}


def make_pkce() -> Tuple[str, str]:
    """(code_verifier, code_challenge) for PKCE with S256."""
    verifier = secrets.token_urlsafe(64)  # 86 characters, within the 43-128 allowed
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


def playlist_name(mood: str) -> str:
    return f"{SPOTIFY_APP_NAME}: {(mood or 'mix').strip().title()}"


def begin_save(mood: str, track_ids: List[str], config: SpotifyConfig, now: Optional[float] = None) -> str:
    """Remember what to save and return the Spotify login URL.

    The PKCE verifier is kept on the server under a random `state`, because the
    login redirect opens a new browser tab, which is a new Streamlit session."""
    now = time.time() if now is None else now
    verifier, challenge = make_pkce()
    state = secrets.token_urlsafe(24)
    with _lock:
        for old in [s for s, p in _pending_logins.items() if p["created"] + LOGIN_TTL_SECONDS < now]:
            del _pending_logins[old]
        _pending_logins[state] = {"verifier": verifier, "mood": mood, "track_ids": list(track_ids), "created": now}
    query = urlencode({
        "client_id": config.client_id, "response_type": "code", "redirect_uri": config.redirect_uri,
        "code_challenge_method": "S256", "code_challenge": challenge, "scope": SCOPE, "state": state,
    })
    return f"{ACCOUNTS}/authorize?{query}"


def complete_login(code: str, state: str, config: SpotifyConfig, now: Optional[float] = None) -> Tuple[Dict, Dict]:
    """Handle the redirect back from Spotify: exchange the code for a user token.
    Returns (token, pending save). Raises SpotifyError. Each state works once."""
    now = time.time() if now is None else now
    with _lock:
        pending = _pending_logins.pop(state, None)
    if not pending or pending["created"] + LOGIN_TTL_SECONDS < now:
        raise SpotifyError("This Spotify login link has expired or was already used. Click Save to Spotify again.")
    status, payload = http_request("POST", f"{ACCOUNTS}/api/token", form={
        "grant_type": "authorization_code", "code": code, "redirect_uri": config.redirect_uri,
        "client_id": config.client_id, "code_verifier": pending["verifier"],
    })
    if status != 200 or "access_token" not in payload:
        raise SpotifyError(f"Spotify login failed (HTTP {status})", status)
    return _with_expiry(payload, now), pending


def refresh_user_token(token: Dict, config: SpotifyConfig, now: Optional[float] = None) -> Dict:
    now = time.time() if now is None else now
    if not token.get("refresh_token"):
        raise SpotifyError("Spotify login expired. Click Save to Spotify to log in again.", 401)
    status, payload = http_request("POST", f"{ACCOUNTS}/api/token", form={
        "grant_type": "refresh_token", "refresh_token": token["refresh_token"], "client_id": config.client_id,
    })
    if status != 200 or "access_token" not in payload:
        raise SpotifyError("Spotify login expired. Click Save to Spotify to log in again.", 401)
    fresh = _with_expiry(payload, now)
    fresh.setdefault("refresh_token", token["refresh_token"])  # Spotify may not send a new one
    return fresh


def _user_call(method: str, url: str, token: Dict, config: SpotifyConfig, now: float,
               json_body=None) -> Tuple[int, Dict, Dict]:
    """A user-token API call that refreshes the token once on expiry. Returns (status, payload, token)."""
    if _expired(token, now):
        token = refresh_user_token(token, config, now)
    for attempt in range(2):
        status, payload = http_request(method, url, headers={"Authorization": f"Bearer {token['access_token']}"},
                                       json_body=json_body)
        if status != 401 or attempt:
            return status, payload, token
        token = refresh_user_token(token, config, now)
    return status, payload, token


def save_playlist(token: Dict, mood: str, track_ids: List[str], config: SpotifyConfig,
                  now: Optional[float] = None) -> SaveResult:
    """Create the private playlist 'MoodTune: <mood>' and add the tracks. Never raises."""
    now = time.time() if now is None else now
    ids = list(dict.fromkeys(t for t in track_ids if t))
    if not ids:
        return SaveResult(False, "None of these songs were found on Spotify, so there is nothing to save.", token=token)
    name = playlist_name(mood)
    try:
        status, playlist, token = _user_call("POST", f"{API}/me/playlists", token, config, now, json_body={
            "name": name, "public": False, "description": f"Recommended by {SPOTIFY_APP_NAME}",
        })
        if status == 403:
            return SaveResult(False, NOT_ALLOWLISTED_MESSAGE, not_allowlisted=True, token=token)
        if status not in (200, 201) or "id" not in playlist:
            return SaveResult(False, f"Spotify could not create the playlist (HTTP {status}).", token=token)
        for start in range(0, len(ids), 100):  # Spotify adds at most 100 items per request
            uris = [f"spotify:track:{t}" for t in ids[start:start + 100]]
            status, _, token = _user_call("POST", f"{API}/playlists/{playlist['id']}/items", token, config, now,
                                          json_body={"uris": uris})
            if status == 403:
                return SaveResult(False, NOT_ALLOWLISTED_MESSAGE, not_allowlisted=True, token=token)
            if status not in (200, 201):
                return SaveResult(False, f"Created “{name}” but Spotify would not add the songs (HTTP {status}).",
                                  token=token)
    except SpotifyError as error:
        return SaveResult(False, str(error), token=None if error.status == 401 else token)
    except Exception as error:  # network errors
        logger.warning("Saving a Spotify playlist failed: %s", type(error).__name__)
        return SaveResult(False, "Could not reach Spotify. Try again in a moment.", token=token)
    url = playlist.get("external_urls", {}).get("spotify") or f"https://open.spotify.com/playlist/{playlist['id']}"
    return SaveResult(True, f"Saved {len(ids)} songs to your private playlist “{name}”.",
                      playlist_url=url, added=len(ids), token=token)
