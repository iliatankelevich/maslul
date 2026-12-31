"""Hermetic provider tests — inject a fake SDK client and assert the normalization logic
(text, usage, finish_reason) without any network call or credentials. These exercise the
real message-builder + response-mapping code in each provider; only the transport is faked.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from xai_sdk.chat import chat_pb2

from maslul.errors import ConfigError
from maslul.providers import build_provider
from maslul.providers.anthropic import AnthropicProvider
from maslul.providers.gemini import GeminiProvider
from maslul.providers.meta import MetaProvider
from maslul.providers.openai import OpenAIProvider
from maslul.providers.xai import XAIProvider
from maslul.types import (
    ContextCache,
    MediaPart,
    Message,
    ModelSpec,
    Request,
    ToolCall,
    ToolDef,
)


def _req() -> Request:
    return Request(messages=[Message(role="user", content="hello")], system=["be terse"])


# --- Anthropic ---------------------------------------------------------------------------


class _FakeAnthropic:
    def __init__(self, resp: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self._create)
        self._resp = resp

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._resp


async def test_anthropic_normalizes_text_usage_and_finish_reason() -> None:
    resp = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="…"),
            SimpleNamespace(type="text", text="hi there"),
        ],
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_read_input_tokens=2,
            cache_creation_input_tokens=1,
        ),
        stop_reason="end_turn",
    )
    fake = _FakeAnthropic(resp)
    out = await AnthropicProvider(client=fake).complete(
        ModelSpec(provider="anthropic", model="claude-haiku-4-5"), _req()
    )
    assert out.text == "hi there"  # only text blocks
    assert out.provider == "anthropic"
    assert (out.usage.input_tokens, out.usage.output_tokens) == (10, 5)
    assert out.usage.cache_read_input_tokens == 2
    assert out.finish_reason == "end_turn"
    # system is folded into a single string; messages are mapped to role/content dicts
    assert fake.calls[0]["system"] == "be terse"
    assert fake.calls[0]["messages"] == [{"role": "user", "content": "hello"}]


# --- Gemini ------------------------------------------------------------------------------


class _FakeGemini:
    def __init__(self, resp: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._gen))
        self._resp = resp

    async def _gen(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._resp


async def test_gemini_normalizes_text_usage_and_finish_reason() -> None:
    resp = SimpleNamespace(
        text="hi from gemini",
        usage_metadata=SimpleNamespace(
            prompt_token_count=7,
            candidates_token_count=3,
            cached_content_token_count=1,
        ),
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
    )
    out = await GeminiProvider(client=_FakeGemini(resp)).complete(
        ModelSpec(provider="gemini", model="gemini-2.5-flash"), _req()
    )
    assert out.text == "hi from gemini"
    assert out.provider == "gemini"
    # Gemini's prompt_token_count (7) *includes* the cached token; maslul's Usage fields are
    # disjoint, so input_tokens is the billable remainder: 7 - 1 = 6. See Usage / split_input.
    assert (out.usage.input_tokens, out.usage.output_tokens) == (6, 3)
    assert out.usage.cache_read_input_tokens == 1
    assert out.usage.input_tokens + out.usage.cache_read_input_tokens == 7  # the true prompt size
    assert out.finish_reason == "STOP"


@pytest.mark.parametrize(("thoughts", "expected"), [(338, 339), (None, 1)])
async def test_gemini_output_tokens_include_thoughts(thoughts: int | None, expected: int) -> None:
    """Gemini reports thinking as ``thoughts_token_count``, outside ``candidates_token_count``, and
    bills it as output, so a thinking model's output is their sum. A model that did not think
    reports ``None``."""
    resp = SimpleNamespace(
        text="391",
        usage_metadata=SimpleNamespace(
            prompt_token_count=20,
            candidates_token_count=1,
            thoughts_token_count=thoughts,
            cached_content_token_count=0,
        ),
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
    )
    out = await GeminiProvider(client=_FakeGemini(resp)).complete(
        ModelSpec(provider="gemini", model="gemini-3.8-flash"), _req()
    )
    assert out.usage.output_tokens == expected


async def test_gemini_applies_tier_options_but_not_request_provider_options() -> None:
    resp = SimpleNamespace(text="ok", usage_metadata=None, candidates=[])
    fake = _FakeGemini(resp)
    spec = ModelSpec(
        provider="gemini", model="gemini-2.5-flash", options={"top_p": 0.5, "temperature": 0.9}
    )
    req = Request(
        messages=[Message(role="user", content="hello")],
        temperature=0.1,
        provider_options={"system": [{"type": "text", "text": "anthropic-shaped"}]},
    )
    await GeminiProvider(client=fake).complete(spec, req)
    config = fake.calls[0]["config"]
    assert config.top_p == 0.5
    assert config.temperature == 0.9  # tier options override the normalized request field


# --- xAI --------------------------------------------------------------------------------


class _FakeXAIChat:
    def __init__(self, resp: Any) -> None:
        self._resp = resp

    async def sample(self) -> Any:
        return self._resp


class _FakeXAI:
    def __init__(self, resp: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(create=self._create)
        self._resp = resp

    def _create(self, **kwargs: Any) -> _FakeXAIChat:
        self.calls.append(kwargs)
        return _FakeXAIChat(self._resp)


async def test_xai_normalizes_text_usage_and_finish_reason() -> None:
    resp = SimpleNamespace(
        content="hi from grok",
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2, cached_prompt_text_tokens=0),
        finish_reason="stop",
    )
    fake = _FakeXAI(resp)
    out = await XAIProvider(client=fake).complete(
        ModelSpec(provider="xai", model="grok-4.3"), _req()
    )
    assert out.text == "hi from grok"
    assert out.provider == "xai"
    assert (out.usage.input_tokens, out.usage.output_tokens) == (4, 2)
    assert out.finish_reason == "stop"
    assert fake.calls[0]["model"] == "grok-4.3"


async def test_xai_output_tokens_include_reasoning() -> None:
    """xAI reports ``reasoning_tokens`` beside ``completion_tokens`` and bills both as output. The
    numbers are a live grok-4.3 call at ``reasoning="high"``."""
    resp = SimpleNamespace(
        content="391",
        usage=SimpleNamespace(
            prompt_tokens=196,
            completion_tokens=1,
            reasoning_tokens=338,
            cached_prompt_text_tokens=128,
        ),
        finish_reason="stop",
    )
    out = await XAIProvider(client=_FakeXAI(resp)).complete(
        ModelSpec(provider="xai", model="grok-4.3"), _req()
    )
    assert out.usage.output_tokens == 339
    assert (out.usage.input_tokens, out.usage.cache_read_input_tokens) == (68, 128)


async def test_xai_passes_stop_and_tier_options() -> None:
    resp = SimpleNamespace(content="ok", usage=None, finish_reason=None)
    fake = _FakeXAI(resp)
    spec = ModelSpec(
        provider="xai", model="grok-4.3", options={"top_p": 0.5, "reasoning_effort": "low"}
    )
    req = Request(
        messages=[Message(role="user", content="hello")],
        stop=["END"],
        provider_options={"system": "anthropic-shaped"},
    )
    await XAIProvider(client=fake).complete(spec, req)
    call = fake.calls[0]
    assert call["stop"] == ["END"]
    assert (call["top_p"], call["reasoning_effort"]) == (0.5, "low")
    assert "system" not in call  # request-level provider_options are not applied on xAI


# --- build_provider factory --------------------------------------------------------------


async def test_build_provider_dispatches_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    # async so a running event loop exists — xai_sdk.AsyncClient grabs it at construction.
    monkeypatch.setenv("MASLUL_DUMMY_KEY", "dummy")
    cfg = {"api_key_env": "MASLUL_DUMMY_KEY"}
    assert isinstance(build_provider("anthropic", cfg), AnthropicProvider)
    assert isinstance(build_provider("gemini", cfg), GeminiProvider)
    assert isinstance(build_provider("xai", cfg), XAIProvider)
    assert isinstance(build_provider("openai", cfg), OpenAIProvider)
    assert isinstance(build_provider("meta", cfg), MetaProvider)


async def test_build_provider_accepts_deprecated_grok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MASLUL_DUMMY_KEY", "dummy")
    with pytest.warns(DeprecationWarning, match="'grok' is deprecated"):
        provider = build_provider("grok", {"api_key_env": "MASLUL_DUMMY_KEY"})
    assert isinstance(provider, XAIProvider)
    assert provider.name == "xai"


def test_grok_module_is_a_deprecated_alias() -> None:
    import importlib
    import sys

    sys.modules.pop("maslul.providers.grok", None)
    with pytest.warns(DeprecationWarning, match="maslul.providers.grok is deprecated"):
        grok = importlib.import_module("maslul.providers.grok")
    assert grok.GrokProvider is XAIProvider


def test_build_provider_unknown_raises() -> None:
    with pytest.raises(ConfigError):
        build_provider("cohere", {})


def test_build_provider_unconfigured_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # No api_key_env and no fallback env var → ConfigError (so degrade mode can skip it).
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="anthropic not configured"):
        build_provider("anthropic", {})


# --- tool-use translation (M2) -----------------------------------------------------------
# Each asserts both directions: parsing a tool-call response into Response.tool_calls, and
# translating an assistant tool-call turn + tool result back into the SDK's shape.

_TOOL = ToolDef(name="add", description="add", input_schema={"type": "object"})
_HISTORY = [
    Message(role="user", content="2+3?"),
    Message(role="assistant", tool_calls=[ToolCall(id="c1", name="add", input={"a": 2, "b": 3})]),
    Message(role="tool", content="5", tool_call_id="c1", name="add"),
]


async def test_anthropic_tool_use_translation() -> None:
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="c1", name="add", input={"a": 2, "b": 3})],
        usage=SimpleNamespace(
            input_tokens=1,
            output_tokens=1,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        stop_reason="tool_use",
    )
    fake = _FakeAnthropic(resp)
    provider = AnthropicProvider(client=fake)
    spec = ModelSpec(provider="anthropic", model="claude-haiku-4-5")

    out = await provider.complete(
        spec, Request(messages=[Message(role="user", content="2+3?")], tools=[_TOOL])
    )
    assert [(c.id, c.name, c.input) for c in out.tool_calls] == [("c1", "add", {"a": 2, "b": 3})]
    assert fake.calls[0]["tools"][0]["name"] == "add"

    await provider.complete(spec, Request(messages=_HISTORY))
    sent = fake.calls[1]["messages"]
    assert sent[1]["role"] == "assistant" and sent[1]["content"][0]["type"] == "tool_use"
    assert sent[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "5"}],
    }


def _gemini_call_resp(signature: bytes | None) -> SimpleNamespace:
    """A Gemini response whose function call lives on a PART — which is where the thought signature
    lives too. The old fake exposed only `resp.function_calls`, so it could not have caught the
    signature being dropped: the shortcut accessor cannot see it."""
    part = SimpleNamespace(
        function_call=SimpleNamespace(name="add", args={"a": 2, "b": 3}),
        thought_signature=signature,
    )
    return SimpleNamespace(
        text=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=1, candidates_token_count=1, cached_content_token_count=0
        ),
        candidates=[
            SimpleNamespace(
                finish_reason=SimpleNamespace(name="STOP"),
                content=SimpleNamespace(parts=[part]),
            )
        ],
    )


async def test_gemini_tool_use_translation() -> None:
    fake = _FakeGemini(_gemini_call_resp(None))
    provider = GeminiProvider(client=fake)
    spec = ModelSpec(provider="gemini", model="gemini-2.5-flash")

    out = await provider.complete(
        spec, Request(messages=[Message(role="user", content="2+3?")], tools=[_TOOL])
    )
    assert [(c.name, c.input) for c in out.tool_calls] == [("add", {"a": 2, "b": 3})]
    assert fake.calls[0]["config"].tools[0].function_declarations[0].name == "add"

    await provider.complete(spec, Request(messages=_HISTORY))
    contents = fake.calls[1]["contents"]
    assert contents[1].role == "model" and contents[1].parts[0].function_call.name == "add"
    assert contents[2].role == "tool" and contents[2].parts[0].function_response.name == "add"


async def test_gemini_thought_signature_survives_the_tool_loop() -> None:
    """Gemini 3 mints a thought signature on the functionCall part and demands it back on replay.
    Drop it and the NEXT request 400s — so the loop dies on iteration two, nowhere near the cause.
    Capture it off the part, carry it on the ToolCall, re-attach it on the way back."""
    fake = _FakeGemini(_gemini_call_resp(b"sig-abc"))
    provider = GeminiProvider(client=fake)
    spec = ModelSpec(provider="gemini", model="gemini-3.5-flash")

    out = await provider.complete(
        spec, Request(messages=[Message(role="user", content="2+3?")], tools=[_TOOL])
    )
    assert out.tool_calls[0].signature == b"sig-abc"  # captured off the PART, not the call

    # Replay it exactly as the router's tool loop does: the model's own call + the tool's result.
    await provider.complete(
        spec,
        Request(
            messages=[
                Message(role="user", content="2+3?"),
                Message(role="assistant", tool_calls=out.tool_calls),
                Message(role="tool", content="5", tool_call_id=out.tool_calls[0].id, name="add"),
            ],
            tools=[_TOOL],
        ),
    )
    replayed = fake.calls[1]["contents"][1].parts[0]
    assert replayed.function_call.name == "add"
    assert replayed.thought_signature == b"sig-abc"  # ← without this, Gemini 3 rejects the request


async def test_gemini_tool_call_without_a_signature_replays_cleanly() -> None:
    # Older Gemini mints no signature. None must stay None — not "", not b"" — so the part is sent
    # exactly as it was before this feature existed.
    fake = _FakeGemini(_gemini_call_resp(None))
    provider = GeminiProvider(client=fake)
    spec = ModelSpec(provider="gemini", model="gemini-2.5-flash")
    out = await provider.complete(
        spec, Request(messages=[Message(role="user", content="2+3?")], tools=[_TOOL])
    )
    assert out.tool_calls[0].signature is None
    await provider.complete(spec, Request(messages=_HISTORY, tools=[_TOOL]))
    assert fake.calls[1]["contents"][1].parts[0].thought_signature is None


async def test_gemini_mints_a_distinct_id_for_each_call_without_one() -> None:
    # A fallback can replay this transcript to a provider that matches results by id, where two
    # calls of one tool sharing an id (the tool's name, as they used to) cannot be told apart.
    resp = _gemini_call_resp(b"sig")
    first = resp.candidates[0].content.parts[0]
    resp.candidates[0].content.parts.append(
        SimpleNamespace(function_call=first.function_call, thought_signature=None)
    )
    provider = GeminiProvider(client=_FakeGemini(resp))
    out = await provider.complete(
        ModelSpec(provider="gemini", model="gemini-3.5-flash"),
        Request(messages=[Message(role="user", content="2+3, twice?")], tools=[_TOOL]),
    )
    ids = [c.id for c in out.tool_calls]
    assert len(set(ids)) == 2 and all(i.startswith("add-") for i in ids)


async def test_gemini_keeps_an_id_the_model_sent() -> None:
    resp = _gemini_call_resp(None)
    resp.candidates[0].content.parts[0].function_call.id = "call-7"
    out = await GeminiProvider(client=_FakeGemini(resp)).complete(
        ModelSpec(provider="gemini", model="gemini-3.5-flash"),
        Request(messages=[Message(role="user", content="2+3?")], tools=[_TOOL]),
    )
    assert out.tool_calls[0].id == "call-7"


def _foreign_turn(*, earlier_turn: bool = False) -> list[Message]:
    # Another provider's calls: no signature on any of them.
    calls = [
        ToolCall(id="toolu_1", name="add", input={"a": 2, "b": 3}),
        ToolCall(id="toolu_2", name="add", input={"a": 1, "b": 1}),
    ]
    messages = [
        Message(role="user", content="2+3 and 1+1?"),
        Message(role="assistant", tool_calls=calls),
        Message(role="tool", content="5", tool_call_id="toolu_1", name="add"),
        Message(role="tool", content="2", tool_call_id="toolu_2", name="add"),
    ]
    if earlier_turn:
        messages += [
            Message(role="assistant", content="5 and 2."),
            Message(role="user", content="ok"),
        ]
    return messages


async def test_gemini_3_replays_an_unsigned_call_with_the_documented_skip_value() -> None:
    """Gemini 3 400s on a step of the current turn whose first functionCall has no signature, which
    is every step another provider wrote: a fallback that resumes a tool loop sends exactly that.
    Vertex documents one value that skips the check; the SDK must put it on the wire verbatim."""
    from google.genai import _common

    fake = _FakeGemini(_gemini_call_resp(None))
    spec = ModelSpec(provider="gemini", model="gemini-3.8-pro")
    await GeminiProvider(client=fake).complete(
        spec, Request(messages=_foreign_turn(), tools=[_TOOL])
    )
    first, second = fake.calls[0]["contents"][1].parts
    wire = _common.encode_unserializable_types({"sig": first.thought_signature})
    assert wire == {"sig": "skip_thought_signature_validator"}
    assert second.thought_signature is None  # only a step's first call carries one


async def test_gemini_3_leaves_signed_calls_and_earlier_turns_alone() -> None:
    fake = _FakeGemini(_gemini_call_resp(None))
    spec = ModelSpec(provider="gemini", model="gemini-3.8-pro")
    provider = GeminiProvider(client=fake)
    await provider.complete(spec, Request(messages=_foreign_turn(earlier_turn=True), tools=[_TOOL]))
    assert fake.calls[0]["contents"][1].parts[0].thought_signature is None  # not enforced there

    signed = [
        Message(role="user", content="2+3?"),
        Message(
            role="assistant", tool_calls=[ToolCall(id="c1", name="add", input={}, signature=b"own")]
        ),
        Message(role="tool", content="5", tool_call_id="c1", name="add"),
    ]
    await provider.complete(spec, Request(messages=signed, tools=[_TOOL]))
    assert fake.calls[1]["contents"][1].parts[0].thought_signature == b"own"


@pytest.mark.parametrize(
    ("model", "enforced"),
    [
        ("gemini-3.8-flash", True),
        ("gemini-3-pro-preview", True),
        ("publishers/google/models/gemini-3.5-flash-lite", True),
        ("gemini-12-ultra", True),
        ("gemini-2.5-flash", False),
        ("projects/p/locations/l/endpoints/123", False),
    ],
)
async def test_gemini_skip_value_follows_the_model_generation(model: str, enforced: bool) -> None:
    fake = _FakeGemini(_gemini_call_resp(None))
    spec = ModelSpec(provider="gemini", model=model)
    await GeminiProvider(client=fake).complete(
        spec, Request(messages=_foreign_turn(), tools=[_TOOL])
    )
    assert (fake.calls[0]["contents"][1].parts[0].thought_signature is not None) is enforced


async def test_gemini_parallel_tool_results_collapse_into_one_turn() -> None:
    """Gemini counts PARTS per turn, not ids: a model turn with N functionCall parts must be
    answered by ONE turn with N functionResponse parts. One content per result 400s the moment a
    model calls two tools at once ("the number of function response parts is equal to the number of
    function call parts of the function call turn") — which is a normal thing for a model to do."""
    fake = _FakeGemini(_gemini_call_resp(None))
    provider = GeminiProvider(client=fake)
    calls = [
        ToolCall(id="c1", name="add", input={"a": 2, "b": 3}),
        ToolCall(id="c2", name="mul", input={"a": 2, "b": 3}),
    ]
    await provider.complete(
        ModelSpec(provider="gemini", model="gemini-3.5-flash"),
        Request(
            messages=[
                Message(role="user", content="2+3 and 2*3?"),
                Message(role="assistant", tool_calls=calls),
                Message(role="tool", content="5", tool_call_id="c1", name="add"),
                Message(role="tool", content="6", tool_call_id="c2", name="mul"),
            ],
            tools=[_TOOL],
        ),
    )
    contents = fake.calls[0]["contents"]
    assert [c.role for c in contents] == ["user", "model", "tool"]
    assert len(contents[1].parts) == len(contents[2].parts) == 2
    assert [p.function_response.name for p in contents[2].parts] == ["add", "mul"]


async def test_xai_tool_use_translation() -> None:
    resp = SimpleNamespace(
        content="",
        tool_calls=[
            SimpleNamespace(
                id="c1", function=SimpleNamespace(name="add", arguments='{"a": 2, "b": 3}')
            )
        ],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, cached_prompt_text_tokens=0),
        finish_reason="tool_calls",
    )
    fake = _FakeXAI(resp)
    provider = XAIProvider(client=fake)
    spec = ModelSpec(provider="xai", model="grok-4.3")

    out = await provider.complete(
        spec, Request(messages=[Message(role="user", content="2+3?")], tools=[_TOOL])
    )
    assert [(c.id, c.name, c.input) for c in out.tool_calls] == [("c1", "add", {"a": 2, "b": 3})]
    assert fake.calls[0]["tools"][0].function.name == "add"

    await provider.complete(spec, Request(messages=_HISTORY))
    sent = fake.calls[1]["messages"]
    assistant_msgs = [m for m in sent if list(getattr(m, "tool_calls", []))]
    assert assistant_msgs and assistant_msgs[0].tool_calls[0].function.name == "add"
    tool_msgs = [m for m in sent if getattr(m, "tool_call_id", "")]
    assert tool_msgs and tool_msgs[0].tool_call_id == "c1"


class _ScriptedAnthropic:
    """Returns a scripted sequence of responses (for the pause_turn server-tool loop)."""

    def __init__(self, responses: list[Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responses = list(responses)
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._responses.pop(0)


async def test_anthropic_resumes_server_tool_pause_and_collects_sources() -> None:
    paused = SimpleNamespace(
        content=[SimpleNamespace(type="server_tool_use", id="s1", name="web_search", input={})],
        usage=SimpleNamespace(
            input_tokens=5,
            output_tokens=2,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        stop_reason="pause_turn",
    )
    final = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text="~14M.",
                citations=[SimpleNamespace(url="https://example.com/tokyo")],
            )
        ],
        usage=SimpleNamespace(
            input_tokens=6,
            output_tokens=4,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        stop_reason="end_turn",
    )
    fake = _ScriptedAnthropic([paused, final])
    out = await AnthropicProvider(client=fake).complete(
        ModelSpec(provider="anthropic", model="claude-sonnet-4-6"),
        Request(
            messages=[Message(role="user", content="population of Tokyo?")],
            server_tools=[{"type": "web_search_20250305", "name": "web_search"}],
        ),
    )
    assert out.text == "~14M."
    assert out.sources == ["https://example.com/tokyo"]
    assert out.finish_reason == "end_turn"
    assert out.usage.output_tokens == 6  # 2 (paused) + 4 (final), accumulated across resume
    assert len(fake.calls) == 2  # the paused turn was resumed
    assert fake.calls[0]["tools"] == [{"type": "web_search_20250305", "name": "web_search"}]
    assert fake.calls[1]["messages"][-1]["role"] == "assistant"  # raw content echoed back


# --- structured output + vision translation (M3) -----------------------------------------
# Assert each provider forwards response_format (json schema) and attaches media to the SDK
# request. (The provider returns JSON text; Router decodes it into Response.structured.)

_SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
    "additionalProperties": False,
}


def _vision_req() -> Request:
    return Request(
        messages=[Message(role="user", content="is it ok?")],
        response_format=_SCHEMA,
        media=[MediaPart(mime_type="image/png", data=b"\x89PNGfake")],
    )


async def test_anthropic_structured_and_media_translation() -> None:
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text='{"ok": true}')],
        usage=SimpleNamespace(
            input_tokens=1,
            output_tokens=1,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        stop_reason="end_turn",
    )
    fake = _FakeAnthropic(resp)
    await AnthropicProvider(client=fake).complete(
        ModelSpec(provider="anthropic", model="claude-haiku-4-5"), _vision_req()
    )
    sent = fake.calls[0]
    assert sent["output_config"]["format"] == {"type": "json_schema", "schema": _SCHEMA}
    user_content = sent["messages"][0]["content"]
    assert any(b.get("type") == "image" for b in user_content)


async def test_gemini_structured_and_media_translation() -> None:
    resp = SimpleNamespace(
        text='{"ok": true}',
        usage_metadata=SimpleNamespace(
            prompt_token_count=1, candidates_token_count=1, cached_content_token_count=0
        ),
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
    )
    fake = _FakeGemini(resp)
    await GeminiProvider(client=fake).complete(
        ModelSpec(provider="gemini", model="gemini-2.5-flash"), _vision_req()
    )
    cfg = fake.calls[0]["config"]
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema == _SCHEMA
    parts = fake.calls[0]["contents"][0].parts
    assert any(getattr(p, "inline_data", None) is not None for p in parts)


async def test_xai_structured_and_media_translation() -> None:
    resp = SimpleNamespace(
        content='{"ok": true}',
        tool_calls=[],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, cached_prompt_text_tokens=0),
        finish_reason="stop",
    )
    fake = _FakeXAI(resp)
    await XAIProvider(client=fake).complete(
        ModelSpec(provider="xai", model="grok-4.3"), _vision_req()
    )
    kwargs = fake.calls[0]
    rf = kwargs["response_format"]
    assert rf.format_type == chat_pb2.FormatType.FORMAT_TYPE_JSON_SCHEMA
    assert json.loads(rf.schema) == _SCHEMA
    user_msg = kwargs["messages"][-1]
    assert any(c.HasField("image_url") for c in user_msg.content)


# --- normalized web search → each provider's native grounding; citations → Response.sources ---


async def test_anthropic_web_search_flag_synthesizes_server_tool() -> None:
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")],
        usage=SimpleNamespace(
            input_tokens=1,
            output_tokens=1,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        stop_reason="end_turn",
    )
    fake = _FakeAnthropic(resp)
    await AnthropicProvider(client=fake).complete(
        ModelSpec(provider="anthropic", model="claude-sonnet-4-6"),
        Request(
            messages=[Message(role="user", content="news?")],
            web_search=True,
            web_search_max_uses=3,
        ),
    )
    assert {"type": "web_search_20250305", "name": "web_search", "max_uses": 3} in fake.calls[0][
        "tools"
    ]


async def test_anthropic_web_search_not_double_added_when_passed_raw() -> None:
    resp = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")],
        usage=SimpleNamespace(
            input_tokens=1,
            output_tokens=1,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        stop_reason="end_turn",
    )
    fake = _FakeAnthropic(resp)
    await AnthropicProvider(client=fake).complete(
        ModelSpec(provider="anthropic", model="claude-sonnet-4-6"),
        Request(
            messages=[Message(role="user", content="news?")],
            web_search=True,
            server_tools=[{"type": "web_search_20250305", "name": "web_search"}],
        ),
    )
    web = [t for t in fake.calls[0]["tools"] if str(t.get("type", "")).startswith("web_search")]
    assert len(web) == 1  # the flag did not double-add the raw tool


async def test_gemini_web_search_adds_google_search_and_maps_sources() -> None:
    resp = SimpleNamespace(
        text="grounded",
        usage_metadata=SimpleNamespace(
            prompt_token_count=1, candidates_token_count=1, cached_content_token_count=0
        ),
        candidates=[
            SimpleNamespace(
                finish_reason=SimpleNamespace(name="STOP"),
                grounding_metadata=SimpleNamespace(
                    grounding_chunks=[SimpleNamespace(web=SimpleNamespace(uri="https://ex.com/a"))]
                ),
            )
        ],
    )
    fake = _FakeGemini(resp)
    out = await GeminiProvider(client=fake).complete(
        ModelSpec(provider="gemini", model="gemini-2.5-flash"),
        Request(messages=[Message(role="user", content="news?")], web_search=True),
    )
    cfg = fake.calls[0]["config"]
    assert any(getattr(t, "google_search", None) is not None for t in cfg.tools)
    assert out.sources == ["https://ex.com/a"]


async def test_xai_web_search_adds_server_tool_and_maps_citations() -> None:
    resp = SimpleNamespace(
        content="grounded",
        tool_calls=[],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, cached_prompt_text_tokens=0),
        finish_reason="stop",
        citations=["https://ex.com/b", "https://ex.com/b"],  # de-duped
    )
    fake = _FakeXAI(resp)
    out = await XAIProvider(client=fake).complete(
        ModelSpec(provider="xai", model="grok-4.3"),
        Request(messages=[Message(role="user", content="news?")], web_search=True),
    )
    # xAI Agent Tools API: web_search is a server-side Tool entry (not the deprecated SearchParams).
    assert any(t.HasField("web_search") for t in fake.calls[0]["tools"])
    assert out.sources == ["https://ex.com/b"]


# --- OpenAI ------------------------------------------------------------------------------


class _FakeOpenAI:
    def __init__(self, resp: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._resp = resp

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._resp


def _oai_resp(
    content: str | None = "",
    tool_calls: Any = None,
    annotations: Any = None,
    finish: str = "stop",
) -> Any:
    message = SimpleNamespace(content=content, tool_calls=tool_calls, annotations=annotations)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(
            prompt_tokens=4,
            completion_tokens=2,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1),
        ),
    )


async def test_openai_normalizes_text_usage_and_finish_reason() -> None:
    fake = _FakeOpenAI(_oai_resp(content="hi from openai"))
    out = await OpenAIProvider(client=fake).complete(
        ModelSpec(provider="openai", model="gpt-4o"), _req()
    )
    assert out.text == "hi from openai"
    assert out.provider == "openai"
    # OpenAI's prompt_tokens (4) *includes* the cached token; maslul's Usage fields are disjoint,
    # so input_tokens is the billable remainder: 4 - 1 = 3. See Usage / split_input.
    assert (out.usage.input_tokens, out.usage.output_tokens) == (3, 2)
    assert out.usage.cache_read_input_tokens == 1
    assert out.usage.input_tokens + out.usage.cache_read_input_tokens == 4  # the true prompt size
    assert out.finish_reason == "stop"
    assert fake.calls[0]["messages"][0] == {"role": "system", "content": "be terse"}


async def test_openai_tool_use_translation() -> None:
    tc = SimpleNamespace(
        id="c1", function=SimpleNamespace(name="add", arguments='{"a": 2, "b": 3}')
    )
    fake = _FakeOpenAI(_oai_resp(content=None, tool_calls=[tc], finish="tool_calls"))
    provider = OpenAIProvider(client=fake)
    spec = ModelSpec(provider="openai", model="gpt-4o")

    out = await provider.complete(
        spec, Request(messages=[Message(role="user", content="2+3?")], tools=[_TOOL])
    )
    assert [(c.id, c.name, c.input) for c in out.tool_calls] == [("c1", "add", {"a": 2, "b": 3})]
    assert fake.calls[0]["tools"][0]["function"]["name"] == "add"

    await provider.complete(spec, Request(messages=_HISTORY))
    sent = fake.calls[1]["messages"]
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in sent)
    tool_msg = next(m for m in sent if m.get("role") == "tool")
    assert tool_msg["tool_call_id"] == "c1" and tool_msg["content"] == "5"


async def test_openai_structured_and_media_translation() -> None:
    fake = _FakeOpenAI(_oai_resp(content='{"ok": true}'))
    await OpenAIProvider(client=fake).complete(
        ModelSpec(provider="openai", model="gpt-4o"), _vision_req()
    )
    kwargs = fake.calls[0]
    assert kwargs["response_format"]["json_schema"]["schema"] == _SCHEMA
    user_content = kwargs["messages"][-1]["content"]
    assert any(b.get("type") == "image_url" for b in user_content)


async def test_openai_web_search_sets_options_and_maps_citations() -> None:
    ann = SimpleNamespace(type="url_citation", url_citation=SimpleNamespace(url="https://ex.com/c"))
    fake = _FakeOpenAI(_oai_resp(content="grounded", annotations=[ann, ann]))  # de-duped
    out = await OpenAIProvider(client=fake).complete(
        ModelSpec(provider="openai", model="gpt-4o-search-preview"),
        Request(messages=[Message(role="user", content="news?")], web_search=True),
    )
    assert fake.calls[0]["web_search_options"] == {}
    assert out.sources == ["https://ex.com/c"]


# --- Gemini explicit context cache (prompt-caching plan, phase 4) --------------------------


class _FakeCaches:
    """Records ``create``/``delete`` and can be told to fail creation, the way Vertex does when the
    prefix is under the model's 4,096-token minimum."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.created: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self._fail = fail
        self._n = 0

    async def create(self, **kwargs: Any) -> Any:
        if self._fail is not None:
            raise self._fail
        self.created.append(kwargs)
        self._n += 1
        return SimpleNamespace(name=f"cachedContents/{self._n}")

    async def delete(self, *, name: str) -> None:
        self.deleted.append(name)


class _FakeGeminiWithCaches(_FakeGemini):
    def __init__(
        self, resp: Any, *, fail: Exception | None = None, gen_fail_once: Exception | None = None
    ) -> None:
        super().__init__(resp)
        self.caches = _FakeCaches(fail)
        self._gen_fail_once = gen_fail_once
        self.aio = SimpleNamespace(
            models=SimpleNamespace(generate_content=self._gen), caches=self.caches
        )

    async def _gen(self, **kwargs: Any) -> Any:
        if self._gen_fail_once is not None:
            err, self._gen_fail_once = self._gen_fail_once, None
            self.calls.append(kwargs)
            raise err
        return await super()._gen(**kwargs)


def _cache_resp() -> SimpleNamespace:
    return SimpleNamespace(
        text="ok",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=2, cached_content_token_count=8
        ),
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
    )


def _cached_req(**over: Any) -> Request:
    base: dict[str, Any] = {
        "messages": [Message(role="user", content="hello")],
        "system": ["a stable persona"],
        "context_cache": ContextCache(system=True, ttl_seconds=300),
    }
    base.update(over)
    return Request(**base)


_SPEC = ModelSpec(provider="gemini", model="gemini-3.8-flash")


async def test_gemini_context_cache_is_opt_in_via_ttl() -> None:
    """`system=True` alone is a free layout hint; creating server-side state needs a TTL."""
    fake = _FakeGeminiWithCaches(_cache_resp())
    await GeminiProvider(client=fake).complete(
        _SPEC, _cached_req(context_cache=ContextCache(system=True))
    )
    assert fake.caches.created == []
    sent = fake.calls[0]["config"]
    assert sent.cached_content is None
    assert sent.system_instruction == "a stable persona"  # still sent inline, uncached


async def test_gemini_no_context_cache_is_byte_for_byte_unchanged() -> None:
    fake = _FakeGeminiWithCaches(_cache_resp())
    await GeminiProvider(client=fake).complete(_SPEC, _req())
    assert fake.caches.created == []
    assert fake.calls[0]["config"].cached_content is None
    assert fake.calls[0]["config"].system_instruction == "be terse"


async def test_gemini_explicit_cache_moves_system_and_tools_into_the_cache() -> None:
    """Vertex rejects `cached_content` sent alongside `tools`/`system_instruction`, so the stable
    half must move wholesale — asserted here because a split would 400 only in production."""
    fake = _FakeGeminiWithCaches(_cache_resp())
    req = _cached_req(
        tools=[ToolDef(name="t", description="d", input_schema={"type": "object"})],
        web_search=True,
    )
    await GeminiProvider(client=fake).complete(_SPEC, req)

    assert len(fake.caches.created) == 1
    created = fake.caches.created[0]["config"]
    assert created.system_instruction == "a stable persona"
    assert created.tools is not None and len(created.tools) == 2  # function decls + google_search
    sent = fake.calls[0]["config"]
    assert sent.cached_content == "cachedContents/1"
    assert sent.system_instruction is None
    assert sent.tools is None


async def test_gemini_reuses_one_cache_across_identical_calls() -> None:
    fake = _FakeGeminiWithCaches(_cache_resp())
    provider = GeminiProvider(client=fake)
    for _ in range(3):
        await provider.complete(_SPEC, _cached_req())
    assert len(fake.caches.created) == 1
    assert [c["config"].cached_content for c in fake.calls] == ["cachedContents/1"] * 3


async def test_gemini_web_search_flag_does_not_share_a_cache() -> None:
    """The search tool lives *inside* the cache, so two chats differing only by whether search is
    on must not share a handle — otherwise one of them silently gets the other's tool set."""
    fake = _FakeGeminiWithCaches(_cache_resp())
    provider = GeminiProvider(client=fake)
    await provider.complete(_SPEC, _cached_req(web_search=False))
    await provider.complete(_SPEC, _cached_req(web_search=True))
    assert len(fake.caches.created) == 2


async def test_gemini_falls_back_to_an_uncached_call_when_the_cache_cannot_be_made() -> None:
    """Under the model's minimum Vertex 400s. That must cost full price, never the request."""
    fake = _FakeGeminiWithCaches(
        _cache_resp(), fail=RuntimeError("400 minimum token count is 4096")
    )
    out = await GeminiProvider(client=fake).complete(_SPEC, _cached_req())
    assert out.text == "ok"
    sent = fake.calls[0]["config"]
    assert sent.cached_content is None
    assert sent.system_instruction == "a stable persona"


async def test_gemini_retries_uncached_when_the_cache_expired_server_side() -> None:
    """TTL expiry is a race we introduced; the caller should never see it."""
    gone = RuntimeError("404 CachedContent not found")
    fake = _FakeGeminiWithCaches(_cache_resp(), gen_fail_once=gone)
    out = await GeminiProvider(client=fake).complete(_SPEC, _cached_req())
    assert out.text == "ok"
    assert len(fake.calls) == 2
    assert fake.calls[0]["config"].cached_content == "cachedContents/1"
    assert fake.calls[1]["config"].cached_content is None
    assert fake.calls[1]["config"].system_instruction == "a stable persona"
