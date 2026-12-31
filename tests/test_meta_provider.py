"""Hermetic Meta (Muse Spark) provider tests — a fake Responses client, no network.

The Meta driver is the one Responses-API provider, so its translation surface differs
from the OpenAI driver's Chat Completions shapes: input items instead of messages,
``instructions`` instead of a system message, flat function tools, ``text.format``
structured output, ``web_search`` grounding with ``url_citation`` annotations, and the
encrypted reasoning item that must ride ``ToolCall.signature`` across the tool loop.
"""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from typing import Any, cast

import httpx
import openai
import pytest

from maslul import Level, Router
from maslul.errors import AuthError, ConfigError, ProviderError, RateLimited, Timeout
from maslul.providers import build_provider
from maslul.providers.meta import DEFAULT_BASE_URL, MetaProvider
from maslul.types import (
    ContextCache,
    MediaPart,
    Message,
    ModelSpec,
    Request,
    ToolCall,
    ToolDef,
)

_SPEC = ModelSpec(provider="meta", model="muse-spark-1.3")
_TOOL = ToolDef(name="add", description="add", input_schema={"type": "object"})


class _FakeMeta:
    """Records ``responses.create`` kwargs; ``resp`` may be one response or a list of
    responses consumed in order (for the tool loop)."""

    def __init__(self, resp: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self.retrieved: list[str] = []
        self.responses = SimpleNamespace(create=self._create)
        self.models = SimpleNamespace(retrieve=self._retrieve)
        self._resps = list(resp) if isinstance(resp, list) else [resp]

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._resps.pop(0) if len(self._resps) > 1 else self._resps[0]

    async def _retrieve(self, model: str) -> Any:
        self.retrieved.append(model)
        return SimpleNamespace(id=model)


def _message(text: str, annotations: Any = None) -> Any:
    return SimpleNamespace(
        type="message",
        role="assistant",
        content=[SimpleNamespace(type="output_text", text=text, annotations=annotations or [])],
    )


def _resp(output: Any = None, *, status: str = "completed", usage: Any = None, **over: Any) -> Any:
    return SimpleNamespace(
        output=output if output is not None else [_message("hi from muse")],
        status=status,
        usage=usage
        if usage is not None
        else SimpleNamespace(
            input_tokens=10,
            input_tokens_details=SimpleNamespace(cached_tokens=4),
            output_tokens=7,
            output_tokens_details=SimpleNamespace(reasoning_tokens=5),
        ),
        **over,
    )


def _req(**over: Any) -> Request:
    return Request(messages=[Message(role="user", content="hello")], system=["be terse"], **over)


async def test_meta_normalizes_text_usage_and_finish_reason() -> None:
    fake = _FakeMeta(_resp())
    out = await MetaProvider(client=fake).complete(_SPEC, _req())
    assert out.text == "hi from muse"
    assert (out.provider, out.model) == ("meta", "muse-spark-1.3")
    # input_tokens (10) *includes* the cached 4; maslul's fields are disjoint.
    assert (out.usage.input_tokens, out.usage.cache_read_input_tokens) == (6, 4)
    assert out.usage.input_tokens + out.usage.cache_read_input_tokens == 10
    # output_tokens already includes the 5 reasoning tokens — not added again.
    assert out.usage.output_tokens == 7
    assert out.finish_reason == "stop"
    call = fake.calls[0]
    assert call["model"] == "muse-spark-1.3"
    assert call["instructions"] == "be terse"
    assert call["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}]
    # Stateless + encrypted reasoning requested, so the tool loop can replay it.
    assert call["store"] is False
    assert call["include"] == ["reasoning.encrypted_content"]
    # Muse Spark reasons by default, so the default cap is reasoning-sized.
    assert call["max_output_tokens"] == 16000


async def test_meta_reasoning_effort_drops_sampling_and_ignores_seed_top_k_stop() -> None:
    fake = _FakeMeta(_resp())
    await MetaProvider(client=fake).complete(
        _SPEC,
        _req(reasoning="high", temperature=0.2, top_p=0.9, top_k=40, seed=7, stop=["END"]),
    )
    call = fake.calls[0]
    assert call["reasoning"] == {"effort": "high"}
    assert not {"temperature", "top_p", "top_k", "seed", "stop"} & call.keys()


async def test_meta_sampling_maps_without_reasoning() -> None:
    fake = _FakeMeta(_resp())
    await MetaProvider(client=fake).complete(
        _SPEC, _req(temperature=0.2, top_p=0.9, max_tokens=512)
    )
    call = fake.calls[0]
    assert (call["temperature"], call["top_p"], call["max_output_tokens"]) == (0.2, 0.9, 512)
    assert "reasoning" not in call


async def test_meta_tool_use_translation_and_reasoning_replay() -> None:
    """The encrypted reasoning item rides the first tool call's signature (summary text
    stripped) and replays ahead of the function_call on the next turn."""
    reasoning = SimpleNamespace(
        type="reasoning",
        id="rs_1",
        encrypted_content="ENCRYPTED",
        summary=[SimpleNamespace(type="summary_text", text="secret thoughts")],
    )
    calls = [
        SimpleNamespace(
            type="function_call", call_id="c1", name="add", arguments='{"a": 2, "b": 3}'
        ),
        SimpleNamespace(
            type="function_call", call_id="c2", name="add", arguments='{"a": 4, "b": 5}'
        ),
    ]
    fake = _FakeMeta(_resp([reasoning, *calls]))
    provider = MetaProvider(client=fake)
    out = await provider.complete(
        _SPEC,
        Request(messages=[Message(role="user", content="2+3 and 4+5?")], tools=[_TOOL]),
    )
    assert [(c.id, c.name, c.input) for c in out.tool_calls] == [
        ("c1", "add", {"a": 2, "b": 3}),
        ("c2", "add", {"a": 4, "b": 5}),
    ]
    assert out.finish_reason == "tool_calls"
    assert out.text == ""  # reasoning is never surfaced as text
    # One reasoning item for the whole parallel batch: only the first call carries it.
    assert out.tool_calls[0].signature is not None
    assert b"secret thoughts" not in out.tool_calls[0].signature
    assert out.tool_calls[1].signature is None
    assert fake.calls[0]["tools"] == [
        {
            "type": "function",
            "name": "add",
            "description": "add",
            "parameters": {"type": "object"},
            "strict": False,
        }
    ]

    history = [
        Message(role="user", content="2+3 and 4+5?"),
        Message(role="assistant", tool_calls=out.tool_calls),
        Message(role="tool", content="5", tool_call_id="c1", name="add"),
        Message(role="tool", content="9", tool_call_id="c2", name="add"),
    ]
    await provider.complete(_SPEC, Request(messages=history, tools=[_TOOL]))
    sent = fake.calls[1]["input"]
    assert sent[1] == {
        "type": "reasoning",
        "encrypted_content": "ENCRYPTED",
        "summary": [],
        "id": "rs_1",
    }
    assert sent[2]["type"] == "function_call" and sent[2]["call_id"] == "c1"
    assert json.loads(sent[2]["arguments"]) == {"a": 2, "b": 3}
    assert sent[3]["type"] == "function_call" and sent[3]["call_id"] == "c2"
    assert sent[4] == {"type": "function_call_output", "call_id": "c1", "output": "5"}
    assert sent[5] == {"type": "function_call_output", "call_id": "c2", "output": "9"}


async def test_meta_tool_loop_through_the_router() -> None:
    """End to end: the router executes the tool and the second call replays reasoning."""
    first = _resp(
        [
            SimpleNamespace(type="reasoning", id="rs_1", encrypted_content="ENC", summary=[]),
            SimpleNamespace(
                type="function_call", call_id="c1", name="add", arguments='{"a": 21, "b": 21}'
            ),
        ]
    )
    fake = _FakeMeta([first, _resp([_message("42")])])
    router = Router(
        {"maslul": {"tiers": {"hard": {"model": "meta:muse-spark-1.3"}}}},
        providers={"meta": MetaProvider(client=fake)},
    )

    async def add(call: ToolCall) -> str:
        return str(call.input["a"] + call.input["b"])

    resp = await router.complete(
        Request(
            messages=[Message(role="user", content="21+21?")],
            tools=[_TOOL],
            tool_executor=add,
        ),
        level=Level.HARD,
    )
    assert resp.text == "42"
    assert [c.name for c in resp.tool_calls] == ["add"]
    kinds = [item.get("type") or item.get("role") for item in fake.calls[1]["input"]]
    assert kinds == ["user", "reasoning", "function_call", "function_call_output"]


async def test_meta_foreign_signature_is_not_replayed() -> None:
    """A cross-provider fallback can hand Meta a Gemini thought signature (arbitrary
    bytes); it must be dropped, not replayed as a reasoning item."""
    fake = _FakeMeta(_resp())
    history = [
        Message(role="user", content="2+3?"),
        Message(
            role="assistant",
            tool_calls=[ToolCall(id="c1", name="add", input={"a": 2}, signature=b"\x00\xffraw")],
        ),
        Message(role="tool", content="5", tool_call_id="c1"),
    ]
    await MetaProvider(client=fake).complete(_SPEC, Request(messages=history))
    assert all(item.get("type") != "reasoning" for item in fake.calls[0]["input"])


async def test_meta_tool_choice_modes_and_named_tool() -> None:
    for choice, expected in [
        ("auto", "auto"),
        ("required", "required"),
        ("none", "none"),
        ("add", {"type": "function", "name": "add"}),
    ]:
        fake = _FakeMeta(_resp())
        await MetaProvider(client=fake).complete(_SPEC, _req(tools=[_TOOL], tool_choice=choice))
        assert fake.calls[0]["tool_choice"] == expected


async def test_meta_structured_and_media_translation() -> None:
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    fake = _FakeMeta(_resp([_message('{"ok": true}')]))
    out = await MetaProvider(client=fake).complete(
        _SPEC,
        Request(
            messages=[Message(role="user", content="is it ok?")],
            response_format=schema,
            media=[
                MediaPart(mime_type="image/png", data=b"\x89PNGfake"),
                MediaPart(mime_type="application/pdf", data=b"%PDF-fake"),
            ],
        ),
    )
    assert out.text == '{"ok": true}'
    call = fake.calls[0]
    assert call["text"] == {
        "format": {"type": "json_schema", "name": "response", "schema": schema, "strict": False}
    }
    content = call["input"][0]["content"]
    image_b64 = base64.standard_b64encode(b"\x89PNGfake").decode()
    assert {"type": "input_image", "image_url": f"data:image/png;base64,{image_b64}"} in content
    pdf_b64 = base64.standard_b64encode(b"%PDF-fake").decode()
    assert {
        "type": "input_file",
        "filename": "document.pdf",
        "file_data": f"data:application/pdf;base64,{pdf_b64}",
    } in content


async def test_meta_unsupported_media_is_a_provider_error() -> None:
    """Audio/video have no documented Meta input shape here; refuse (so the router can
    fall back) instead of mis-sending them as images."""
    fake = _FakeMeta(_resp())
    with pytest.raises(ProviderError, match="does not support media type 'audio/mpeg'"):
        await MetaProvider(client=fake).complete(
            _SPEC,
            Request(
                messages=[Message(role="user", content="transcribe")],
                media=[MediaPart(mime_type="audio/mpeg", data=b"fake")],
            ),
        )
    assert fake.calls == []


async def test_meta_web_search_adds_grounding_tool_and_maps_citations() -> None:
    ann = SimpleNamespace(type="url_citation", url="https://ex.com/a", title="A")
    fake = _FakeMeta(_resp([_message("grounded", annotations=[ann, ann])]))  # de-duped
    out = await MetaProvider(client=fake).complete(
        _SPEC, _req(web_search=True, web_search_max_uses=3)
    )
    assert fake.calls[0]["tools"] == [{"type": "web_search"}]
    assert out.sources == ["https://ex.com/a"]


async def test_meta_web_search_not_double_added_and_server_tools_merge_raw() -> None:
    fake = _FakeMeta(_resp())
    await MetaProvider(client=fake).complete(
        _SPEC,
        _req(
            web_search=True,
            tools=[_TOOL],
            server_tools=[{"type": "web_search"}, {"type": "code_interpreter"}],
        ),
    )
    types = [t["type"] for t in fake.calls[0]["tools"]]
    assert types == ["function", "web_search", "code_interpreter"]


async def test_meta_scoped_provider_options_and_tier_options_override() -> None:
    fake = _FakeMeta(_resp())
    spec = ModelSpec(
        provider="meta", model="muse-spark-1.3", options={"temperature": 0.9, "top_p": 0.5}
    )
    await MetaProvider(client=fake).complete(
        spec,
        _req(
            temperature=0.1,
            provider_options={
                "meta": {"temperature": 0.3},
                "anthropic": {"temperature": 0.7},
                "system": [{"type": "text", "text": "anthropic-shaped"}],
            },
        ),
    )
    call = fake.calls[0]
    assert call["temperature"] == 0.3  # scoped request options win over tier options
    assert call["top_p"] == 0.5  # tier options override the generic request fields
    assert "system" not in call  # unscoped keys are ignored, like Gemini/xAI


async def test_meta_context_cache_is_layout_only() -> None:
    """media=True moves media to the first user message, ahead of its text; key/ttl send
    no prompt-cache knobs (Meta documents none for this API)."""
    chat = [
        Message(role="user", content="first"),
        Message(role="assistant", content="ok"),
        Message(role="user", content="what does it say?"),
    ]
    fake = _FakeMeta(_resp())
    await MetaProvider(client=fake).complete(
        _SPEC,
        Request(
            messages=chat,
            media=[MediaPart(mime_type="application/pdf", data=b"%PDF-fake")],
            context_cache=ContextCache(media=True, ttl_seconds=3600, key="doc-1"),
        ),
    )
    call = fake.calls[0]
    first = call["input"][0]["content"]
    assert first[0]["type"] == "input_file"  # media first, in the stable prefix
    assert first[1] == {"type": "input_text", "text": "first"}
    assert not {"prompt_cache_key", "prompt_cache_retention"} & call.keys()

    plain = _FakeMeta(_resp())
    await MetaProvider(client=plain).complete(
        _SPEC,
        Request(messages=chat, media=[MediaPart(mime_type="application/pdf", data=b"%PDF-fake")]),
    )
    last = plain.calls[0]["input"][-1]["content"]
    assert last[0] == {"type": "input_text", "text": "what does it say?"}
    assert last[1]["type"] == "input_file"  # no cache declared: media stays last, after text


async def test_meta_incomplete_and_failed_statuses() -> None:
    fake = _FakeMeta(
        _resp(
            [_message("partial")],
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        )
    )
    out = await MetaProvider(client=fake).complete(_SPEC, _req())
    assert (out.text, out.finish_reason) == ("partial", "max_output_tokens")

    failed = _FakeMeta(_resp([], status="failed", error=SimpleNamespace(message="model exploded")))
    with pytest.raises(ProviderError, match="model exploded"):
        await MetaProvider(client=failed).complete(_SPEC, _req())


def _sdk_error(cls: type, status: int) -> Exception:
    request = httpx.Request("POST", "https://api.meta.ai/v1/responses")
    response = httpx.Response(status, request=request)
    return cls("boom", response=response, body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_sdk_error(openai.RateLimitError, 429), RateLimited),
        (_sdk_error(openai.AuthenticationError, 401), AuthError),
        (_sdk_error(openai.PermissionDeniedError, 403), AuthError),
        (_sdk_error(openai.InternalServerError, 500), ProviderError),
    ],
)
async def test_meta_error_mapping(error: Exception, expected: type) -> None:
    class _Boom:
        def __init__(self) -> None:
            self.responses = SimpleNamespace(create=self._create)

        async def _create(self, **kwargs: Any) -> Any:
            raise error

    with pytest.raises(expected):
        await MetaProvider(client=_Boom()).complete(_SPEC, _req())


async def test_meta_timeout_mapping() -> None:
    request = httpx.Request("POST", "https://api.meta.ai/v1/responses")

    class _Boom:
        def __init__(self) -> None:
            self.responses = SimpleNamespace(create=self._create)

        async def _create(self, **kwargs: Any) -> Any:
            raise openai.APITimeoutError(cast(Any, request))

    with pytest.raises(Timeout):
        await MetaProvider(client=_Boom()).complete(_SPEC, _req())


async def test_meta_healthcheck_retrieves_the_model() -> None:
    fake = _FakeMeta(_resp())
    await MetaProvider(client=fake).healthcheck(_SPEC)
    assert fake.retrieved == ["muse-spark-1.3"]
    assert fake.calls == []  # no completion spent on a healthcheck


def test_meta_spec_parses() -> None:
    assert ModelSpec.parse("meta:muse-spark-1.3") == _SPEC


def test_build_provider_meta_env_and_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "dummy")
    provider = build_provider("meta", {})
    assert isinstance(provider, MetaProvider)
    assert provider.name == "meta"
    assert str(provider._client.base_url).rstrip("/") == DEFAULT_BASE_URL

    monkeypatch.setenv("MY_META_KEY", "dummy2")
    custom = build_provider(
        "meta", {"api_key_env": "MY_META_KEY", "base_url": "https://example.test/v1"}
    )
    assert isinstance(custom, MetaProvider)
    assert str(custom._client.base_url).rstrip("/") == "https://example.test/v1"


def test_build_provider_meta_unconfigured_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="meta not configured"):
        build_provider("meta", {})
    # Direct construction likewise refuses — and never falls back to OPENAI_API_KEY.
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-vendor")
    with pytest.raises(ConfigError, match="meta not configured"):
        MetaProvider()
