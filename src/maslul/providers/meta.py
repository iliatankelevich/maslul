"""Meta provider — Muse Spark via the Meta Model API, through the ``openai`` SDK.

The Meta Model API is OpenAI-SDK compatible (``https://api.meta.ai/v1``, key in
``MODEL_API_KEY``), but this driver deliberately uses the **Responses API**
(``client.responses.create``) rather than the Chat Completions surface the OpenAI
provider uses: Responses is where Meta's ``web_search`` grounding tool and encrypted
reasoning continuity live, and both are first-class maslul features
(``Request.web_search`` and the router's tool-use loop).

**Reasoning replay.** Muse Spark reasons before it calls a tool, and the stateless
Responses contract wants that reasoning item back, unmodified, ahead of the
``function_call`` it produced. So requests ask for ``reasoning.encrypted_content``
(with ``store=False`` — maslul rebuilds the conversation from normalized messages
every turn and keeps no server-side state), and the returned reasoning item is
stashed, opaque, in :attr:`~maslul.ToolCall.signature` — the same slot Gemini's
thought signature uses — and replayed verbatim before the corresponding
``function_call``. Only the encrypted blob is kept: summary/content text is stripped,
so no reasoning text ever surfaces in a :class:`~maslul.Response`.

**Prompt caching.** No prompt-cache knobs are sent: Meta does not document an
affinity key or retention control for this API, and inventing one (``prompt_cache_key``
is an OpenAI-ism) would fake the feature. :class:`~maslul.ContextCache` is honoured
through **layout** only — ``media=True`` moves media to the first user message, ahead
of its text, into the stable prefix — and ``key``/``ttl_seconds`` are documented
no-ops. Cached tokens, when Meta reports them in
``usage.input_tokens_details.cached_tokens``, normalize into
``Usage.cache_read_input_tokens`` (subtracted from the prompt total, per maslul's
disjoint convention).

**Parameters.** ``reasoning`` maps to ``reasoning={"effort": ...}``. As on the OpenAI
provider, ``temperature``/``top_p`` are dropped while ``reasoning`` is set rather than
sent to a likely 400. ``seed``, ``top_k`` and ``stop`` have no Responses equivalent and
are ignored. The default output cap is the reasoning-sized one even without an explicit
``reasoning`` level: Muse Spark thinks by default, and reasoning tokens count against
``max_output_tokens``, so a 1,024 cap would truncate most answers.

Importing this module requires the ``meta`` extra (``pip install maslul[meta]``),
which pulls in the ``openai`` SDK.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

import openai
from openai import AsyncOpenAI

from maslul.errors import AuthError, ConfigError, ProviderError, RateLimited, Timeout
from maslul.providers._common import (
    generation_params,
    media_first,
    media_index,
    raw_options,
    split_input,
)
from maslul.types import (
    ContextCache,
    MediaPart,
    Message,
    ModelSpec,
    Request,
    Response,
    ToolCall,
    Usage,
)

#: The Meta Model API's OpenAI-compatible base URL.
DEFAULT_BASE_URL = "https://api.meta.ai/v1"
# Reasoning tokens count against max_output_tokens and Muse Spark reasons by default,
# so the default cap is reasoning-sized whether or not a level was requested.
_DEFAULT_MAX_OUTPUT_TOKENS = 16000


class MetaProvider:
    """Async Meta (Muse Spark) backend. Satisfies the :class:`~maslul.Provider` protocol."""

    name = "meta"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        """``client`` is for tests/advanced wiring; otherwise an ``AsyncOpenAI`` is built
        against the Meta Model API, resolving ``api_key`` or the ``MODEL_API_KEY``
        environment variable. (Never the SDK's own ``OPENAI_API_KEY`` fallback — that is
        a different vendor's key.)"""
        if client is not None:
            self._client: Any = client
            return
        key = api_key or os.environ.get("MODEL_API_KEY")
        if not key:
            raise ConfigError("meta not configured (set api_key or MODEL_API_KEY)")
        self._client = AsyncOpenAI(api_key=key, base_url=base_url or DEFAULT_BASE_URL)

    async def complete(self, spec: ModelSpec, req: Request) -> Response:
        params = generation_params(spec, req)
        kwargs: dict[str, Any] = {
            "model": spec.model,
            "input": _to_input(req.messages, req.media, req.context_cache),
            "max_output_tokens": params.max_tokens or _DEFAULT_MAX_OUTPUT_TOKENS,
            # Stateless: maslul rebuilds the conversation each turn, so nothing is stored
            # server-side, and the encrypted reasoning item is what carries continuity
            # across a tool round-trip (see the module docstring).
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if req.system:
            kwargs["instructions"] = "\n\n".join(req.system)
        tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
                "strict": False,
            }
            for t in (req.tools or [])
        ]
        tools += list(req.server_tools or [])
        # Normalized web search → Meta's server-side web_search grounding tool (unless the
        # caller already passed one raw via server_tools). web_search_max_uses has no
        # documented Meta equivalent and is ignored.
        if req.web_search and not _has_web_search(req.server_tools):
            tools.append({"type": "web_search"})
        if tools:
            kwargs["tools"] = tools
            if params.tool_choice is not None:
                kwargs["tool_choice"] = _tool_choice(params.tool_choice)
        if req.response_format is not None:
            kwargs["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "response",
                    "schema": req.response_format,
                    "strict": False,
                }
            }
        if params.reasoning is not None:
            # Sampling parameters are dropped while reasoning, mirroring the OpenAI
            # provider: reasoning models refuse them, so sending them risks a 400.
            kwargs["reasoning"] = {"effort": params.reasoning}
        else:
            if params.temperature is not None:
                kwargs["temperature"] = params.temperature
            if params.top_p is not None:
                kwargs["top_p"] = params.top_p
        # seed, top_k and stop have no Responses equivalent and are ignored.
        # Raw options override the generic ones above: the tier's responses.create()
        # keywords, then the request's provider_options — only its "meta" entry, since
        # callers put Anthropic-shaped values in the unscoped form, which a
        # mixed-provider router can send here.
        kwargs.update(spec.options)
        kwargs.update(raw_options(self.name, req.provider_options, unscoped=False))
        try:
            resp = await self._client.responses.create(**kwargs)
        except Exception as e:  # noqa: BLE001 - normalized below
            raise _map_error(e) from e
        return _to_response(spec, resp)

    async def healthcheck(self, spec: ModelSpec) -> None:
        # A model lookup verifies reachability + auth without spending output tokens.
        try:
            await self._client.models.retrieve(spec.model)
        except Exception as e:  # noqa: BLE001 - normalized below
            raise _map_error(e) from e


def _tool_choice(choice: str) -> Any:
    """Generic tool choice → Responses': the three modes pass through, a tool name forces it."""
    if choice in ("auto", "required", "none"):
        return choice
    return {"type": "function", "name": choice}


def _has_web_search(server_tools: list[dict[str, Any]] | None) -> bool:
    """True if a raw web_search server tool was already supplied (avoid double-adding)."""
    return any(str(t.get("type", "")).startswith("web_search") for t in (server_tools or []))


def _to_input(
    messages: list[Message],
    media: list[MediaPart] | None,
    cache: ContextCache | None = None,
) -> list[dict[str, Any]]:
    """Normalized messages → Responses input items.

    ``media`` attaches to the last user message, or the **first** when
    ``ContextCache(media=True)`` moves it into the stable prefix (see
    ``_common.media_index``) — layout is the whole of Meta's caching story here.
    An assistant tool-call turn replays as its text (if any), then per call the
    encrypted reasoning item captured in ``ToolCall.signature`` (if any), then the
    ``function_call``; tool results are ``function_call_output`` items keyed by
    ``call_id``.
    """
    media_at = media_index(messages, media, cache)
    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if m.role == "tool":
            out.append(
                {"type": "function_call_output", "call_id": m.tool_call_id, "output": m.content}
            )
        elif m.role == "assistant" and m.tool_calls:
            if m.content:
                out.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": m.content}],
                    }
                )
            for tc in m.tool_calls:
                out.extend(_reasoning_items(tc.signature))
                out.append(
                    {
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": json.dumps(tc.input),
                    }
                )
        elif i == media_at and media:
            text = [{"type": "input_text", "text": m.content}] if m.content else []
            parts = [_media_part(p) for p in media]
            # Media before the text when caching it, so the volatile question stays out
            # of the cacheable prefix (see _common.media_first).
            content = [*parts, *text] if media_first(cache) else [*text, *parts]
            out.append({"role": m.role, "content": content})
        elif m.role == "assistant":
            out.append(
                {"role": "assistant", "content": [{"type": "output_text", "text": m.content}]}
            )
        else:
            out.append({"role": m.role, "content": [{"type": "input_text", "text": m.content}]})
    return out


def _media_part(part: MediaPart) -> dict[str, Any]:
    """An image or PDF as a Responses content part. Anything else (audio, video, …) is
    refused rather than mis-sent as an image: Meta documents no input shape for it on
    this API, and a ``ProviderError`` lets the router fall back to a tier that can
    take it (e.g. Gemini)."""
    b64 = base64.standard_b64encode(part.data).decode()
    if part.mime_type.startswith("image/"):
        return {"type": "input_image", "image_url": f"data:{part.mime_type};base64,{b64}"}
    if part.mime_type == "application/pdf":
        return {
            "type": "input_file",
            "filename": "document.pdf",
            "file_data": f"data:application/pdf;base64,{b64}",
        }
    raise ProviderError(f"meta provider does not support media type {part.mime_type!r}")


def _reasoning_items(signature: bytes | None) -> list[dict[str, Any]]:
    """The encrypted reasoning item(s) stashed in a ``ToolCall.signature``, ready to replay.

    Validated, not trusted blindly: a cross-provider fallback can hand this driver a
    signature another provider minted (Gemini's thought signature is arbitrary bytes),
    and replaying that as a reasoning item would be garbage. Anything that is not a
    JSON reasoning item carrying ``encrypted_content`` is dropped.
    """
    if not signature:
        return []
    try:
        parsed = json.loads(signature)
    except (ValueError, TypeError):
        return []
    items = parsed if isinstance(parsed, list) else [parsed]
    return [
        item
        for item in items
        if isinstance(item, dict)
        and item.get("type") == "reasoning"
        and isinstance(item.get("encrypted_content"), str)
        and item["encrypted_content"]
    ]


def _to_response(spec: ModelSpec, resp: Any) -> Response:
    """Responses output items → a normalized :class:`~maslul.Response`.

    Reasoning items are never surfaced as text; the first one's encrypted blob rides
    the first tool call's ``signature`` so the loop can replay it (one reasoning item
    precedes a whole parallel batch, so attaching it to every call would replay it
    several times).
    """
    if getattr(resp, "status", None) == "failed":
        error = getattr(resp, "error", None)
        message = _get(error, "message") or "meta response failed"
        raise ProviderError(str(message))
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    sources: list[str] = []
    pending_signature: bytes | None = None
    for item in getattr(resp, "output", None) or []:
        kind = _get(item, "type")
        if kind == "reasoning":
            if pending_signature is None:
                pending_signature = _signature(item)
        elif kind == "function_call":
            tool_calls.append(
                ToolCall(
                    id=_get(item, "call_id") or _get(item, "id") or "",
                    name=_get(item, "name") or "",
                    input=_arguments(_get(item, "arguments")),
                    signature=pending_signature,
                )
            )
            pending_signature = None
        elif kind == "message":
            for part in _get(item, "content") or []:
                part_type = _get(part, "type")
                if part_type == "output_text":
                    text_parts.append(_get(part, "text") or "")
                    for ann in _get(part, "annotations") or []:
                        if _get(ann, "type") != "url_citation":
                            continue
                        # Responses annotations carry the URL flat; Chat Completions
                        # nests it under url_citation. Accept either.
                        nested = _get(ann, "url_citation")
                        url = _get(ann, "url") or _get(nested, "url")
                        if url and url not in sources:
                            sources.append(url)
                elif part_type == "refusal":
                    text_parts.append(_get(part, "refusal") or "")
        elif kind == "web_search_call":
            action = _get(item, "action")
            for source in _get(action, "sources") or []:
                url = source if isinstance(source, str) else _get(source, "url")
                if url and url not in sources:
                    sources.append(url)
    text = "".join(text_parts)
    if not text:
        # The SDK's convenience aggregate, for responses whose items we didn't walk.
        text = getattr(resp, "output_text", None) or ""
    return Response(
        text=text,
        level_used=None,
        provider="meta",
        model=spec.model,
        usage=_usage(getattr(resp, "usage", None)),
        tool_calls=tool_calls,
        finish_reason=_finish_reason(resp, tool_calls),
        sources=sources,
        raw=resp,
    )


def _signature(item: Any) -> bytes | None:
    """A reasoning item → the opaque bytes stashed in ``ToolCall.signature``.

    Only what replay needs is kept — ``type``, ``id``, ``encrypted_content`` and an
    empty ``summary`` — so no reasoning summary text is carried around.
    """
    encrypted = _get(item, "encrypted_content")
    if not isinstance(encrypted, str) or not encrypted:
        return None
    kept: dict[str, Any] = {"type": "reasoning", "encrypted_content": encrypted, "summary": []}
    item_id = _get(item, "id")
    if item_id:
        kept["id"] = item_id
    return json.dumps(kept).encode()


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _finish_reason(resp: Any, tool_calls: list[ToolCall]) -> str | None:
    if tool_calls:
        return "tool_calls"
    status = getattr(resp, "status", None)
    if status == "incomplete":
        details = getattr(resp, "incomplete_details", None)
        return _get(details, "reason") or "incomplete"
    if status == "completed":
        return "stop"
    return status


def _usage(u: Any) -> Usage:
    """``input_tokens`` is cached-**inclusive** on the Responses API; maslul's convention
    is disjoint, so the cached count is subtracted back out (see :class:`~maslul.Usage`).
    ``output_tokens`` already includes reasoning tokens."""
    if u is None:
        return Usage()
    details = _get(u, "input_tokens_details")
    billable, cached = split_input(
        _get(u, "input_tokens") or 0,
        _get(details, "cached_tokens") or 0,
    )
    return Usage(
        input_tokens=billable,
        output_tokens=_get(u, "output_tokens") or 0,
        cache_read_input_tokens=cached,
    )


def _get(obj: Any, key: str) -> Any:
    """``obj[key]`` for dicts, ``obj.key`` for SDK objects — output items arrive as the
    latter, but raw/server-tool shapes and test fakes may use either."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _map_error(e: Exception) -> Exception:
    """Normalize an SDK exception to a :class:`~maslul.MaslulError`; pass others through.
    Same mapping as the OpenAI provider — it is the same SDK."""
    if isinstance(e, openai.RateLimitError):
        return RateLimited(str(e))
    if isinstance(e, openai.APITimeoutError):
        return Timeout(str(e))
    if isinstance(e, openai.AuthenticationError | openai.PermissionDeniedError):
        return AuthError(str(e))
    if isinstance(e, openai.APIError):
        return ProviderError(str(e))
    return e
