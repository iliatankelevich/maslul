"""Live provider smoke tests — make one real, cheap API call per provider.

Each is gated on its credentials and skips cleanly when absent,
so the default ``pytest`` run is hermetic on a machine with no keys. Override the model per
provider with the ``MASLUL_*_MODEL`` env vars when the catalog moves.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from maslul import Level, Router
from maslul.types import MediaPart, Message, ModelSpec, Request, Response, ToolDef

requires_anthropic = pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"
)
requires_gemini = pytest.mark.skipif(
    not (os.getenv("MASLUL_VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")),
    reason="no Vertex project configured (set MASLUL_VERTEX_PROJECT)",
)
requires_xai = pytest.mark.skipif(not os.getenv("XAI_API_KEY"), reason="XAI_API_KEY not set")
requires_openai = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set"
)
requires_meta = pytest.mark.skipif(not os.getenv("MODEL_API_KEY"), reason="MODEL_API_KEY not set")


def _prompt() -> Request:
    # Headroom matters: thinking models (e.g. gemini-2.5-flash) spend tokens reasoning before
    # any visible text, so too small a budget yields an empty MAX_TOKENS response.
    return Request(
        messages=[Message(role="user", content="Reply with exactly the word: pong")],
        max_tokens=512,
    )


@requires_anthropic
async def test_anthropic_live() -> None:
    from maslul.providers.anthropic import AnthropicProvider

    provider = AnthropicProvider()
    spec = ModelSpec(
        provider="anthropic", model=os.getenv("MASLUL_ANTHROPIC_MODEL", "claude-haiku-4-5")
    )
    resp = await provider.complete(spec, _prompt())
    assert resp.text.strip()
    assert resp.usage.output_tokens > 0
    assert resp.provider == "anthropic"
    await provider.healthcheck(spec)


@requires_gemini
async def test_gemini_live() -> None:
    from maslul.providers.gemini import GeminiProvider

    project = os.getenv("MASLUL_VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
    provider = GeminiProvider(
        vertex_project=project, vertex_location=os.getenv("MASLUL_VERTEX_LOCATION", "global")
    )
    spec = ModelSpec(provider="gemini", model=os.getenv("MASLUL_GEMINI_MODEL", "gemini-2.5-flash"))
    resp = await provider.complete(spec, _prompt())
    assert resp.text.strip()
    assert resp.usage.output_tokens > 0
    await provider.healthcheck(spec)


@requires_xai
async def test_xai_live() -> None:
    from maslul.providers.xai import XAIProvider

    provider = XAIProvider()
    spec = ModelSpec(provider="xai", model=os.getenv("MASLUL_XAI_MODEL", "grok-4.3"))
    resp = await provider.complete(spec, _prompt())
    assert resp.text.strip()
    assert resp.usage.output_tokens > 0
    await provider.healthcheck(spec)


def _router(provider_name: str, provider: Any, model: str) -> Router:
    config = {
        "maslul": {
            "default_level": "hard",
            "tiers": {"hard": {"provider": provider_name, "model": model}},
        }
    }
    return Router(config, providers={provider_name: provider})


_ADD_TOOL = ToolDef(
    name="add",
    description="Add two integers a and b.",
    input_schema={
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
)


async def _calculator_round_trip(
    provider_name: str, provider: Any, model: str, max_tokens: int = 256
) -> None:
    """End-to-end M2: the router drives a real calculator tool round-trip through ``provider``."""
    router = _router(provider_name, provider, model)

    calls: list[str] = []

    async def add(call: Any) -> str:  # noqa: ANN401 - ToolCall, kept loose for the test
        calls.append(call.name)
        return str(call.input["a"] + call.input["b"])

    req = Request(
        messages=[
            Message(
                role="user",
                content="Use the add tool to compute 21 + 21, then state the resulting number.",
            )
        ],
        tools=[_ADD_TOOL],
        tool_executor=add,
        max_tokens=max_tokens,
    )
    resp = await router.complete(req, level=Level.HARD)
    assert calls == ["add"]
    assert "42" in resp.text
    assert any(c.name == "add" for c in resp.tool_calls)


@requires_anthropic
async def test_anthropic_tool_loop_live() -> None:
    from maslul.providers.anthropic import AnthropicProvider

    model = os.getenv("MASLUL_ANTHROPIC_MODEL", "claude-haiku-4-5")
    await _calculator_round_trip("anthropic", AnthropicProvider(), model)


@requires_xai
async def test_xai_tool_loop_live() -> None:
    # Exercises the stateless reconstruction of the assistant tool-call turn (the M2 risk).
    from maslul.providers.xai import XAIProvider

    model = os.getenv("MASLUL_XAI_MODEL", "grok-4.3")
    await _calculator_round_trip("xai", XAIProvider(), model)


_MUL_TOOL = ToolDef(
    name="mul",
    description="Multiply two integers a and b.",
    input_schema={
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
)


@requires_gemini
async def test_gemini_parallel_tool_loop_live() -> None:
    """The regression this exists for: Gemini answers a two-call turn with ONE content holding two
    ``functionResponse`` parts. One content per result is a hard 400 ("the number of function
    response parts is equal to the number of function call parts"), and only a model that actually
    decides to call two tools at once reaches it — no unit test can prove the wire format is right.
    """
    from maslul.providers.gemini import GeminiProvider

    project = os.getenv("MASLUL_VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
    provider = GeminiProvider(
        vertex_project=project, vertex_location=os.getenv("MASLUL_VERTEX_LOCATION", "global")
    )
    model = os.getenv("MASLUL_GEMINI_MODEL", "gemini-3.5-flash")
    router = _router("gemini", provider, model)

    calls: list[str] = []

    async def run(call: Any) -> str:  # noqa: ANN401 - ToolCall, kept loose for the test
        calls.append(call.name)
        a, b = call.input["a"], call.input["b"]
        return str(a + b if call.name == "add" else a * b)

    resp = await router.complete(
        Request(
            messages=[
                Message(
                    role="user",
                    content="Compute 21 + 21 with the add tool and 21 * 2 with the mul tool. "
                    "Call both tools in the same turn, then state both results.",
                )
            ],
            tools=[_ADD_TOOL, _MUL_TOOL],
            tool_executor=run,
            max_tokens=512,
        ),
        level=Level.HARD,
    )
    assert sorted(calls) == ["add", "mul"]
    assert "42" in resp.text


# --- M3: structured output + vision ------------------------------------------------------

_CITY_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
    "required": ["city", "country"],
    "additionalProperties": False,
}


def _solid_png(rgb: tuple[int, int, int], size: int = 32) -> bytes:
    """A valid solid-color RGB PNG, built with stdlib only (no Pillow) for the vision test.

    32x32 (1024px) clears xAI's 512-pixel minimum; Anthropic/Gemini accept smaller too."""
    import struct
    import zlib

    def chunk(typ: bytes, data: bytes) -> bytes:
        body = typ + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)  # 8-bit, color type 2 (RGB)
    raw = (b"\x00" + bytes(rgb) * size) * size  # each row: filter byte 0 + pixels
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


async def _structured_round_trip(
    provider_name: str, provider: Any, model: str, max_tokens: int = 512
) -> None:
    router = _router(provider_name, provider, model)
    req = Request(
        messages=[
            Message(role="user", content="Extract the city and country from: Paris is in France.")
        ],
        response_format=_CITY_SCHEMA,
        max_tokens=max_tokens,
    )
    resp = await router.complete(req, level=Level.HARD)
    assert isinstance(resp.structured, dict), f"no structured output: {resp.text!r}"
    blob = str(resp.structured).lower()
    assert "paris" in blob and "france" in blob


async def _vision_round_trip(
    provider_name: str, provider: Any, model: str, max_tokens: int = 512
) -> None:
    router = _router(provider_name, provider, model)
    req = Request(
        messages=[Message(role="user", content="What color fills this image? One word.")],
        media=[MediaPart(mime_type="image/png", data=_solid_png((0, 0, 255)))],
        max_tokens=max_tokens,
    )
    resp = await router.complete(req, level=Level.HARD)
    assert "blue" in resp.text.lower(), f"expected 'blue', got: {resp.text!r}"


@requires_anthropic
async def test_anthropic_structured_live() -> None:
    from maslul.providers.anthropic import AnthropicProvider

    await _structured_round_trip(
        "anthropic", AnthropicProvider(), os.getenv("MASLUL_ANTHROPIC_MODEL", "claude-haiku-4-5")
    )


@requires_anthropic
async def test_anthropic_vision_live() -> None:
    from maslul.providers.anthropic import AnthropicProvider

    await _vision_round_trip(
        "anthropic", AnthropicProvider(), os.getenv("MASLUL_ANTHROPIC_MODEL", "claude-haiku-4-5")
    )


@requires_gemini
async def test_gemini_structured_live() -> None:
    from maslul.providers.gemini import GeminiProvider

    project = os.getenv("MASLUL_VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
    provider = GeminiProvider(vertex_project=project)
    await _structured_round_trip(
        "gemini", provider, os.getenv("MASLUL_GEMINI_MODEL", "gemini-2.5-flash")
    )


@requires_gemini
async def test_gemini_vision_live() -> None:
    from maslul.providers.gemini import GeminiProvider

    project = os.getenv("MASLUL_VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
    provider = GeminiProvider(vertex_project=project)
    await _vision_round_trip(
        "gemini", provider, os.getenv("MASLUL_GEMINI_MODEL", "gemini-2.5-flash")
    )


@requires_xai
async def test_xai_structured_live() -> None:
    from maslul.providers.xai import XAIProvider

    await _structured_round_trip("xai", XAIProvider(), os.getenv("MASLUL_XAI_MODEL", "grok-4.3"))


@requires_xai
async def test_xai_vision_live() -> None:
    from maslul.providers.xai import XAIProvider

    await _vision_round_trip("xai", XAIProvider(), os.getenv("MASLUL_XAI_MODEL", "grok-4.3"))


# --- web search parity (live, per provider) ----------------------------------------------
# The whole point of the normalized flag: one `web_search=True` grounds the answer on EVERY
# provider (Anthropic web_search tool / Gemini Google Search / xAI Agent Tools web_search),
# citations in Response.sources — so the caller never picks a provider-specific mechanism.


async def _web_search_round_trip(
    provider_name: str, provider: Any, model: str, max_tokens: int = 1024
) -> None:
    router = _router(provider_name, provider, model)
    req = Request(
        messages=[
            Message(role="user", content="Who is the current CEO of OpenAI? Cite your source.")
        ],
        web_search=True,
        max_tokens=max_tokens,
    )
    resp = await router.complete(req, level=Level.HARD)
    assert resp.text.strip()
    assert resp.sources, f"expected grounding sources, got none: {resp.text!r}"


@requires_gemini
async def test_gemini_web_search_live() -> None:
    from maslul.providers.gemini import GeminiProvider

    project = os.getenv("MASLUL_VERTEX_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
    provider = GeminiProvider(vertex_project=project)
    await _web_search_round_trip(
        "gemini", provider, os.getenv("MASLUL_GEMINI_MODEL", "gemini-2.5-flash")
    )


@requires_xai
async def test_xai_web_search_live() -> None:
    from maslul.providers.xai import XAIProvider

    await _web_search_round_trip("xai", XAIProvider(), os.getenv("MASLUL_XAI_MODEL", "grok-4.3"))


# --- OpenAI (live) — the full provider surface in one place ------------------------------


def _openai_provider() -> Any:
    from maslul.providers.openai import OpenAIProvider

    return OpenAIProvider()


@requires_openai
async def test_openai_live() -> None:
    provider = _openai_provider()
    spec = ModelSpec(provider="openai", model=os.getenv("MASLUL_OPENAI_MODEL", "gpt-4o-mini"))
    resp = await provider.complete(spec, _prompt())
    assert resp.text.strip()
    assert resp.usage.output_tokens > 0
    await provider.healthcheck(spec)


@requires_openai
async def test_openai_tool_loop_live() -> None:
    await _calculator_round_trip(
        "openai", _openai_provider(), os.getenv("MASLUL_OPENAI_MODEL", "gpt-4o-mini")
    )


@requires_openai
async def test_openai_structured_live() -> None:
    await _structured_round_trip(
        "openai", _openai_provider(), os.getenv("MASLUL_OPENAI_MODEL", "gpt-4o-mini")
    )


@requires_openai
async def test_openai_vision_live() -> None:
    await _vision_round_trip(
        "openai", _openai_provider(), os.getenv("MASLUL_OPENAI_MODEL", "gpt-4o-mini")
    )


@requires_openai
async def test_openai_web_search_live() -> None:
    # Web search needs a search-capable model.
    model = os.getenv("MASLUL_OPENAI_SEARCH_MODEL", "gpt-4o-search-preview")
    await _web_search_round_trip("openai", _openai_provider(), model)


# --- Meta / Muse Spark (live) — Responses API surface -----------------------------------
# Reasoning tokens count against max_tokens and Muse Spark thinks by default, so these
# pass a roomier cap than the other providers' round-trips.


def _meta_provider() -> Any:
    from maslul.providers.meta import MetaProvider

    return MetaProvider()


def _meta_model() -> str:
    return os.getenv("MASLUL_META_MODEL", "muse-spark-1.3")


@requires_meta
async def test_meta_live() -> None:
    provider = _meta_provider()
    spec = ModelSpec(provider="meta", model=_meta_model())
    resp = await provider.complete(
        spec,
        Request(
            messages=[Message(role="user", content="Reply with exactly the word: pong")],
            max_tokens=4096,
        ),
    )
    assert resp.text.strip()
    assert resp.usage.output_tokens > 0
    assert resp.provider == "meta"
    await provider.healthcheck(spec)


@requires_meta
async def test_meta_tool_loop_live() -> None:
    # Exercises the encrypted-reasoning replay: the second turn must carry the reasoning
    # item ahead of the function_call, or the stateless Responses call is rejected.
    await _calculator_round_trip("meta", _meta_provider(), _meta_model(), max_tokens=4096)


@requires_meta
async def test_meta_structured_live() -> None:
    await _structured_round_trip("meta", _meta_provider(), _meta_model(), max_tokens=4096)


@requires_meta
async def test_meta_vision_live() -> None:
    await _vision_round_trip("meta", _meta_provider(), _meta_model(), max_tokens=4096)


@requires_meta
async def test_meta_web_search_live() -> None:
    await _web_search_round_trip("meta", _meta_provider(), _meta_model(), max_tokens=4096)


# --- M4: classify strategies (live, Anthropic) -------------------------------------------
# A cheap haiku classifier with a sonnet HARD tier — also a real two-model usage breakdown.

_CLASSIFIER = "claude-haiku-4-5"
_FAST = "claude-haiku-4-5"
_HARD = "claude-sonnet-4-6"


def _strategy_router(strategy: str) -> Router:
    from maslul.providers.anthropic import AnthropicProvider

    config = {
        "maslul": {
            "strategy": strategy,
            "default_level": "hard",
            "min_tokens_to_classify": 1,
            "tiers": {
                "simple": {"provider": "anthropic", "model": _FAST},
                "medium": {"provider": "anthropic", "model": _FAST},
                "hard": {"provider": "anthropic", "model": _HARD},
            },
            "classifier": {"provider": "anthropic", "model": _CLASSIFIER},
        }
    }
    # Disable the hard-signal pre-stage so the LLM strategy itself is exercised (otherwise an
    # intent verb like "prove" would short-circuit to HARD before the classifier is consulted).
    return Router(
        config,
        providers={"anthropic": AnthropicProvider()},
        hard_signal=lambda _req: False,
    )


@requires_anthropic
async def test_anthropic_classify_strategy_live() -> None:
    router = _strategy_router("classify")
    resp = await router.complete(
        Request(
            messages=[Message(role="user", content="Prove there are infinitely many primes.")],
            max_tokens=512,
        )
    )
    assert resp.classification_usage is not None  # a separate classify call ran
    assert resp.level_used is Level.HARD  # a proof is hard
    assert {r.model for r in resp.usage_records} == {_CLASSIFIER, _HARD}  # per-model breakdown


@requires_anthropic
async def test_anthropic_classify_and_answer_live() -> None:
    router = _strategy_router("classify_and_answer")
    resp = await router.complete(
        Request(
            messages=[Message(role="user", content="What is 2 + 2? Reply with only the number.")],
            max_tokens=512,
        )
    )
    assert "4" in resp.text
    assert resp.level_used is None  # the floor model answered inline (no escalation)


@requires_anthropic
async def test_anthropic_verify_cascade_live() -> None:
    from maslul.providers.anthropic import AnthropicProvider

    config = {
        "maslul": {
            "strategy": "verify_cascade",
            "default_level": "hard",
            "tiers": {
                "simple": {"provider": "anthropic", "model": _FAST},
                "hard": {"provider": "anthropic", "model": _HARD},
            },
        }
    }
    seen: list[str] = []

    def reject(_req: Request, resp: Response) -> bool:  # always escalate; record the cheap model
        seen.append(resp.model)
        return False

    router = Router(config, providers={"anthropic": AnthropicProvider()}, verifier=reject)
    resp = await router.complete(
        Request(
            messages=[Message(role="user", content="Name the capital of France.")], max_tokens=512
        )
    )
    assert seen == [_FAST]  # the verifier saw the cheap (haiku) answer
    assert resp.level_used is Level.HARD  # escalated to the most capable tier
    assert resp.model == _HARD
    assert {r.model for r in resp.usage_records} == {_FAST, _HARD}  # both attributed


@requires_anthropic
async def test_anthropic_web_search_live() -> None:
    """Server-side web search via the normalized ``web_search`` flag: the turn pauses mid-search;
    maslul must resume it (not return a truncated pause_turn) and surface the citations."""
    from maslul.providers.anthropic import AnthropicProvider

    model = os.getenv("MASLUL_ANTHROPIC_MODEL", "claude-sonnet-4-6")
    router = _router("anthropic", AnthropicProvider(), model)
    req = Request(
        messages=[
            Message(
                role="user",
                content="Use web search to find the current weather in Tokyo right now, "
                "then answer in one short sentence.",
            )
        ],
        web_search=True,
        web_search_max_uses=3,
        max_tokens=1024,
    )
    resp = await router.complete(req, level=Level.HARD)
    assert resp.text.strip()
    assert resp.finish_reason != "pause_turn"  # the paused search turn was resumed, not truncated
    assert resp.sources  # the web search surfaced citations
