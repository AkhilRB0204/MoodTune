"""Gemini provider and the Auto provider order. The google-genai SDK is replaced by a fake:
no test makes a network call."""

from types import SimpleNamespace

import pytest
from google.genai import types

from src import rag
from src.agent import ask_agent
from src.llm import GeminiClient, LLMError, RateLimitError
from src.rag import ask, choose_client, load_knowledge_base
from src.recommender import load_songs

SONGS = load_songs("tests/fixtures/demo_songs.csv")
KB = load_knowledge_base("data/knowledge_base.json")
GOOD = ('- "Library Rain" by Paper Lanterns: calm lofi.\n'
        '- "Midnight Coding" by LoRoom: steady and low energy.\n'
        '- "Focus Flow" by LoRoom: made for focus.')


class SDKError(Exception):
    """Stands in for google.genai.errors.APIError (has .code)."""

    def __init__(self, code, message="error"):
        super().__init__(f"{code} {message}")
        self.code = code


def reply(*parts, finish="STOP"):
    content = types.Content(role="model", parts=list(parts))
    return SimpleNamespace(candidates=[SimpleNamespace(content=content, finish_reason=finish)])


class FakeSDK:
    """The part of google.genai.Client that GeminiClient uses: models.generate_content and models.get."""

    def __init__(self, *responses, get_error=None):
        self.responses = list(responses)
        self.calls = []
        self.get_error = get_error
        self.models = SimpleNamespace(generate_content=self._generate, get=self._get)

    def _generate(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def _get(self, *, model):
        if self.get_error:
            raise self.get_error
        return SimpleNamespace(name=model)


def gemini(*responses, **kwargs):
    sdk = FakeSDK(*responses, **kwargs)
    return GeminiClient(api_key="unused", sdk_client=sdk), sdk


# ---------------------------------------------------------------- the adapter

def test_text_answer_becomes_end_turn_and_system_prompt_is_passed():
    client, sdk = gemini(reply(types.Part(text=GOOD)))
    result = ask("chill lofi music for studying", SONGS, KB, client=client)

    assert result.source == "claude" and result.answer == GOOD  # "claude" = written by the AI model (RAG)
    call = sdk.calls[0]
    assert call["model"] == "gemini-3.5-flash"
    assert call["config"].system_instruction == rag.SYSTEM_PROMPT
    assert call["config"].thinking_config.thinking_level == "MINIMAL"  # thinking would eat the token limit
    assert "<request>" in call["contents"][0].parts[0].text
    assert client.display_name.startswith("Gemini (gemini-3.5-flash")


def test_real_sdk_client_has_a_time_limit_and_no_retries():
    """Without a timeout the SDK waited as long as Google took (minutes); a slow or rate-limited request
    must reach MoodTune quickly so it can fall back offline."""
    options = GeminiClient(api_key="test-key")._sdk._api_client._http_options  # builds the client, no network
    assert options.retry_options.attempts == 1
    assert options.timeout == 60_000


def test_gemini_2_models_turn_thinking_off():
    sdk = FakeSDK(reply(types.Part(text="hi")))
    GeminiClient(api_key="unused", model="gemini-2.5-flash", sdk_client=sdk).create(
        messages=[{"role": "user", "content": "x"}])
    assert sdk.calls[0]["config"].thinking_config.thinking_budget == 0


def test_function_calls_round_trip_through_the_agent():
    call_part = types.Part(function_call=types.FunctionCall(
        name="find_songs", args={"genre": "lofi", "mood": "chill", "energy": 0.4, "reason": "study targets"}),
        thought_signature=b"sig")
    client, sdk = gemini(reply(call_part), reply(types.Part(text=GOOD)))

    result = ask_agent("lofi for studying", SONGS, KB, client=client)

    assert result.source == "agent" and result.answer == GOOD
    tools = sdk.calls[0]["config"].tools[0].function_declarations
    assert {t.name for t in tools} == {"search_notes", "find_songs", "check_picks"}
    assert sdk.calls[0]["config"].automatic_function_calling.disable is True
    second = sdk.calls[1]["contents"]
    assert second[1].role == "model" and second[1].parts[0] is call_part  # thought signature kept
    response_part = second[2].parts[0].function_response
    assert response_part.name == "find_songs" and "Library Rain" in response_part.response["result"]


def test_max_tokens_and_safety_finish_reasons():
    client, _ = gemini(reply(types.Part(text="cut"), finish="MAX_TOKENS"), reply(finish="SAFETY"),
                       SimpleNamespace(candidates=[]))
    assert client.create(messages=[{"role": "user", "content": "x"}]).stop_reason == "max_tokens"
    assert client.create(messages=[{"role": "user", "content": "x"}]).stop_reason == "refusal"
    assert client.create(messages=[{"role": "user", "content": "x"}]).stop_reason == "refusal"


def test_sdk_errors_become_llm_errors_and_429_is_a_rate_limit():
    client, _ = gemini(SDKError(429, "RESOURCE_EXHAUSTED"), SDKError(500), ConnectionError("down"))
    for expected in (RateLimitError, LLMError, LLMError):
        with pytest.raises(expected):
            client.create(messages=[{"role": "user", "content": "x"}])


# ---------------------------------------------------------------- failing mid-request falls back to offline

def test_rate_limit_mid_request_falls_back_to_offline_and_says_so():
    client, _ = gemini(SDKError(429, "RESOURCE_EXHAUSTED"))
    result = ask("chill lofi music for studying", SONGS, KB, client=client)

    assert result.source == "fallback"
    assert any("API error (RateLimitError)" in line for line in result.log)
    assert any("template answer" in line for line in result.log)
    offline = ask("chill lofi music for studying", SONGS, KB, client=None)
    assert result.answer == offline.answer


def test_agent_failure_mid_request_falls_back_to_offline():
    call_part = types.Part(function_call=types.FunctionCall(name="search_notes", args={"query": "study", "reason": "r"}))
    client, _ = gemini(reply(call_part), SDKError(429, "RESOURCE_EXHAUSTED"))
    result = ask_agent("lofi for studying", SONGS, KB, client=client)
    assert result.source == "fallback" and any("RateLimitError" in line for line in result.log)


def test_app_tells_the_user_about_a_rate_limit(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from tests.test_app import APP

    client, _ = gemini(SDKError(429, "RESOURCE_EXHAUSTED"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("src.rag._build_client", lambda provider, *a: client if provider == "gemini" else None)
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    [box for box in app.text_input if box.label == "Your request"][0].input("chill lofi music for studying")
    app.button[0].click().run()

    assert not app.exception
    assert any("rate limit mid-request" in w.value and "offline" in w.value for w in app.warning)


# ---------------------------------------------------------------- key handling and the Auto order

def test_key_comes_from_env_or_streamlit_secrets(monkeypatch):
    assert rag.find_gemini_key() == ""
    monkeypatch.setattr(rag, "read_secret", lambda name: "from-secrets" if name == "GEMINI_API_KEY" else "")
    assert rag.find_gemini_key() == "from-secrets"
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert rag.find_gemini_key() == "from-env"


def test_key_is_never_hardcoded_and_env_example_lists_it():
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    assert "GEMINI_API_KEY=" in (root / ".env.example").read_text()
    assert ".env" in (root / ".gitignore").read_text().split()
    source = (root / "src" / "llm.py").read_text() + (root / "src" / "rag.py").read_text()
    assert "AIza" not in source  # Google API keys start with AIza


def fake_builder(monkeypatch, working=("gemini", "claude", "ollama"), reachable=True):
    """Replace real clients: each provider gets a fake that passes or fails its check."""
    def build(provider, claude_key="", gemini_key=""):
        if provider == "gemini" and not gemini_key or provider == "claude" and not claude_key:
            return None
        ok = provider in working
        return SimpleNamespace(display_name=provider.title(), check=lambda: (ok, f"{provider} broken"),
                               reachable=lambda: reachable)
    monkeypatch.setattr(rag, "_build_client", build)


def test_auto_prefers_gemini_then_claude_then_ollama_then_offline(monkeypatch):
    fake_builder(monkeypatch)
    assert choose_client("auto").client.display_name == "Ollama"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    assert choose_client("auto").client.display_name == "Claude"
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    choice = choose_client("auto")
    assert choice.client.display_name == "Gemini" and choice.caption == "Auto: using Gemini" and not choice.error


def test_auto_skips_a_failing_provider_without_an_error(monkeypatch):
    fake_builder(monkeypatch, working=("claude",))
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    choice = choose_client("auto")
    assert choice.client.display_name == "Claude" and choice.error == ""


def test_auto_with_nothing_available_is_offline_without_an_error():
    choice = choose_client("auto")  # no keys; conftest points Ollama at a closed port
    assert choice.client is None and choice.error == ""
    assert "offline" in choice.caption and "Ollama isn't running" in choice.caption


def test_explicit_provider_errors_explain_the_fix(monkeypatch):
    gemini_choice = choose_client("gemini")
    assert gemini_choice.client is None and "GEMINI_API_KEY" in gemini_choice.error
    assert "\n" not in gemini_choice.error
    ollama_choice = choose_client("ollama")
    assert ollama_choice.client is None and "Ollama is not running" in ollama_choice.error


def test_gemini_check_explains_a_bad_key():
    client, _ = gemini(get_error=SDKError(400, "API key not valid. Please pass a valid API key."))
    ok, message = client.check()
    assert not ok and "GEMINI_API_KEY" in message and "aistudio.google.com/apikey" in message


def test_first_load_never_shows_an_ollama_error():
    from streamlit.testing.v1 import AppTest
    from tests.test_app import APP

    app = AppTest.from_file(APP, default_timeout=30)
    app.run()

    assert not app.exception
    assert [r for r in app.radio if r.label == "AI model"][0].value == "Auto (recommended)"
    assert not app.error
    assert any(c.value.startswith("Active: Auto: offline") for c in app.caption)


def test_picking_ollama_explicitly_shows_its_error():
    from streamlit.testing.v1 import AppTest
    from tests.test_app import APP

    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    [r for r in app.radio if r.label == "AI model"][0].set_value("Free local model (Ollama)").run()
    assert any("Ollama is not running" in e.value for e in app.error)
