"""
AI model adapters: a free local model through Ollama (https://ollama.com) and
Google Gemini (free-tier gemini-3.5-flash through the google-genai package).

Both mimic the small part of the Anthropic client that src/rag.py and
src/agent.py use (client.beta.messages.create), translating requests and
responses to the provider's format. That way the RAG pipeline and the agent
run unchanged on Gemini, a free local model or Claude.
"""

import json
import logging
import os
import re
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import Dict, List, Tuple

DEFAULT_OLLAMA_MODEL = "qwen3:4b-instruct"  # answers directly (no hidden reasoning)
DEFAULT_OLLAMA_URL = "http://localhost:11434"
TIMEOUT_SECONDS = 180

logger = logging.getLogger("vibematch.llm")


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"  # free tier; gemini-2.5-flash is closed to new keys
PING_SECONDS = 1.0  # how long "Auto" waits to see if Ollama is running
GEMINI_TIMEOUT_SECONDS = 60  # per Gemini request; a slower reply falls back to the offline answer


class LLMError(Exception):
    """Any failure talking to an AI model (not running, bad key, bad reply, network)."""


class RateLimitError(LLMError):
    """The provider refused the request because of a rate limit or quota (HTTP 429)."""


class OllamaClient:
    """Minimal Anthropic-compatible client backed by a local Ollama model."""

    def __init__(self, model: str = None, base_url: str = None):
        self.model = model or os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
        self.base_url = (base_url or os.environ.get("OLLAMA_URL") or DEFAULT_OLLAMA_URL).rstrip("/")
        self.display_name = f"{self.model} (free local model via Ollama)"
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))
        self._calls = 0

    # ------------------------------------------------------------ HTTP
    def _request(self, path: str, payload: Dict = None) -> Dict:
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.base_url + path, data=data, headers={"Content-Type": "application/json"},
            method="POST" if data else "GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:300]
            raise LLMError(f"Ollama returned HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise LLMError(f"Could not reach Ollama at {self.base_url}: {error}") from error
        except json.JSONDecodeError as error:
            raise LLMError(f"Ollama sent invalid JSON: {error}") from error

    def reachable(self, timeout: float = PING_SECONDS) -> bool:
        """Quick test that the Ollama server answers at all (used by the Auto provider)."""
        try:
            with urllib.request.urlopen(self.base_url + "/api/tags", timeout=timeout):
                return True
        except Exception:
            return False

    def check(self) -> Tuple[bool, str]:
        """Confirm Ollama is running and the model is downloaded."""
        try:
            tags = self._request("/api/tags")
        except LLMError:
            return False, ("Ollama is not running. Start the Ollama app (or run `ollama serve`), "
                           "then try again.")
        names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"The model {self.model} is not downloaded yet. Run: ollama pull {self.model}"
        return True, f"Using {self.display_name}"

    # ------------------------------------------------------------ translation
    @staticmethod
    def _to_ollama_messages(system: str, messages: List[Dict]) -> List[Dict]:
        out = [{"role": "system", "content": system}] if system else []
        tool_names = {}  # tool_use id -> tool name, for labelling tool results
        for message in messages:
            role, content = message["role"], message["content"]
            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue
            if role == "assistant":
                text, calls = [], []
                for block in content:
                    if getattr(block, "type", None) == "text":
                        text.append(block.text)
                    elif getattr(block, "type", None) == "tool_use":
                        tool_names[block.id] = block.name
                        calls.append({"function": {"name": block.name, "arguments": block.input}})
                entry = {"role": "assistant", "content": "\n".join(text)}
                if calls:
                    entry["tool_calls"] = calls
                out.append(entry)
            else:  # user turn carrying tool results
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        out.append({
                            "role": "tool",
                            "tool_name": tool_names.get(block["tool_use_id"], ""),
                            "content": str(block["content"]),
                        })
                    elif isinstance(block, dict) and block.get("type") == "text":
                        out.append({"role": "user", "content": block["text"]})
        return out

    @staticmethod
    def _to_ollama_tools(tools: List[Dict]) -> List[Dict]:
        return [
            {"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["input_schema"],
            }}
            for t in tools
        ]

    # ------------------------------------------------------------ API
    def create(self, *, system: str = "", messages: List[Dict], tools: List[Dict] = None,
               max_tokens: int = 1024, **_ignored) -> SimpleNamespace:
        """Same shape as Anthropic's messages.create: returns .stop_reason and .content blocks."""
        payload = {
            "model": self.model,
            "messages": self._to_ollama_messages(system, messages),
            "stream": False,
            "think": False,  # answer directly; no hidden reasoning text
            "options": {"temperature": 0.2, "num_predict": min(max_tokens, 600)},  # short answers only
        }
        if tools:
            payload["tools"] = self._to_ollama_tools(tools)
        reply = self._request("/api/chat", payload)
        message = reply.get("message") or {}

        content = []
        text = re.sub(r"<think>.*?</think>", "", message.get("content", ""), flags=re.S).strip()
        if text:
            content.append(SimpleNamespace(type="text", text=text))
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            self._calls += 1
            content.append(SimpleNamespace(
                type="tool_use", id=f"call_{self._calls}", name=function.get("name", ""), input=arguments or {},
            ))

        if any(block.type == "tool_use" for block in content):
            stop_reason = "tool_use"
        elif reply.get("done_reason") == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"
        logger.info("Ollama %s replied: stop_reason=%s, %d block(s)", self.model, stop_reason, len(content))
        return SimpleNamespace(stop_reason=stop_reason, content=content)


class GeminiClient:
    """Minimal Anthropic-compatible client backed by Google Gemini (google-genai package).

    The API key comes from the caller (GEMINI_API_KEY via env, .env or Streamlit secrets);
    it is never logged. Every failure is raised as LLMError, and HTTP 429 (free-tier
    rate limit or quota) as RateLimitError, so callers fall back to the offline template."""

    def __init__(self, api_key: str, model: str = None, sdk_client=None):
        if not api_key and sdk_client is None:
            raise LLMError("No Gemini API key")
        self.model = model or DEFAULT_GEMINI_MODEL
        self.display_name = f"Gemini ({self.model}, free tier)"
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))
        self._calls = 0
        if sdk_client is None:
            try:
                from google import genai
            except ImportError as error:
                raise LLMError("The google-genai package is not installed: pip install google-genai") from error
            from google.genai import types
            # A time limit and a single attempt: with no timeout the SDK waits as long as Google takes
            # (one evaluation request took over 6 minutes), but a slow or rate-limited request should
            # fall back to the offline answer quickly and say so.
            sdk_client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
                timeout=GEMINI_TIMEOUT_SECONDS * 1000, retry_options=types.HttpRetryOptions(attempts=1)))
        self._sdk = sdk_client

    @staticmethod
    def _translate_error(error: Exception) -> LLMError:
        code = getattr(error, "code", None)
        name = type(error).__name__
        if code == 429 or "RESOURCE_EXHAUSTED" in str(error):
            return RateLimitError(f"Gemini rate limit or quota reached (HTTP 429): {name}")
        if code in (400, 401, 403) and ("API key" in str(error) or "API_KEY" in str(error) or code in (401, 403)):
            return LLMError(f"Gemini rejected the API key (HTTP {code})")
        return LLMError(f"Gemini request failed ({name}{f', HTTP {code}' if code else ''})")

    def check(self) -> Tuple[bool, str]:
        """Confirm the key works with one free metadata request (no tokens used)."""
        try:
            self._sdk.models.get(model=self.model)
        except Exception as error:
            problem = self._translate_error(error)
            if isinstance(problem, RateLimitError):
                return False, "Gemini's free-tier rate limit is reached. Wait a minute, or pick another model."
            if "API key" in str(problem):
                return False, ("Gemini rejected GEMINI_API_KEY. Create a key at aistudio.google.com/apikey "
                               "and put it in .env as GEMINI_API_KEY=...")
            return False, "Could not reach Gemini. Check your internet connection, then click Rerun."
        return True, f"Using {self.display_name}"

    # ------------------------------------------------------------ translation
    @staticmethod
    def _to_gemini_contents(messages: List[Dict]) -> List:
        from google.genai import types

        contents, tool_names = [], {}
        for message in messages:
            role, content = message["role"], message["content"]
            if isinstance(content, str):
                contents.append(types.Content(role="model" if role == "assistant" else "user",
                                              parts=[types.Part(text=content)]))
                continue
            parts = []
            for block in content:
                kind = getattr(block, "type", None) or (block.get("type") if isinstance(block, dict) else None)
                if role == "assistant":
                    if getattr(block, "gemini_part", None) is not None:
                        parts.append(block.gemini_part)  # keeps Gemini's thought signature
                        if kind == "tool_use":
                            tool_names[block.id] = block.name
                    elif kind == "text":
                        parts.append(types.Part(text=block.text))
                    elif kind == "tool_use":
                        tool_names[block.id] = block.name
                        parts.append(types.Part.from_function_call(name=block.name, args=block.input))
                elif kind == "tool_result":
                    parts.append(types.Part.from_function_response(
                        name=tool_names.get(block["tool_use_id"], "tool"),
                        response={"error" if block.get("is_error") else "result": str(block["content"])},
                    ))
                elif kind == "text":
                    parts.append(types.Part(text=block["text"]))
            if parts:
                contents.append(types.Content(role="model" if role == "assistant" else "user", parts=parts))
        return contents

    def create(self, *, system: str = "", messages: List[Dict], tools: List[Dict] = None,
               max_tokens: int = 1024, **_ignored) -> SimpleNamespace:
        """Same shape as Anthropic's messages.create: returns .stop_reason and .content blocks."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system or None,
            max_output_tokens=min(max_tokens, 1024),
            temperature=0.2,
        )
        # Answer directly: thinking tokens count against max_output_tokens and cut answers short.
        # Gemini 2.x turns thinking off with budget 0; newer models reject that and take a level.
        if self.model.startswith("gemini-2"):
            config.thinking_config = types.ThinkingConfig(thinking_budget=0)
        else:
            config.thinking_config = types.ThinkingConfig(thinking_level="minimal")
        if tools:
            config.tools = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["input_schema"])
                for t in tools
            ])]
            config.automatic_function_calling = types.AutomaticFunctionCallingConfig(disable=True)
        try:
            response = self._sdk.models.generate_content(
                model=self.model, contents=self._to_gemini_contents(messages), config=config)
        except LLMError:
            raise
        except Exception as error:  # SDK errors, network errors, anything
            raise self._translate_error(error) from error

        candidates = getattr(response, "candidates", None) or []
        if not candidates:  # blocked prompt: treat like a refusal
            return SimpleNamespace(stop_reason="refusal", content=[])
        candidate = candidates[0]
        content = []
        for part in getattr(candidate.content, "parts", None) or []:
            if getattr(part, "thought", False):
                continue
            call = getattr(part, "function_call", None)
            if call is not None:
                self._calls += 1
                content.append(SimpleNamespace(type="tool_use", id=call.id or f"gemini_{self._calls}",
                                               name=call.name, input=dict(call.args or {}), gemini_part=part))
            elif getattr(part, "text", None):
                content.append(SimpleNamespace(type="text", text=part.text, gemini_part=part))

        finish = str(getattr(candidate, "finish_reason", "") or "")
        if any(block.type == "tool_use" for block in content):
            stop_reason = "tool_use"
        elif "MAX_TOKENS" in finish:
            stop_reason = "max_tokens"
        elif any(reason in finish for reason in ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII")):
            stop_reason = "refusal"
        else:
            stop_reason = "end_turn"
        logger.info("Gemini %s replied: stop_reason=%s, %d block(s)", self.model, stop_reason, len(content))
        return SimpleNamespace(stop_reason=stop_reason, content=content)


def llm_errors() -> Tuple[type, ...]:
    """Exception types that mean 'the model call failed' for any provider."""
    errors: Tuple[type, ...] = (LLMError,)
    try:
        import anthropic
        errors += (anthropic.APIError,)
    except ImportError:
        pass
    return errors
