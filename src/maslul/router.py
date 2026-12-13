"""The router — picks a model for each request and returns a normalized :class:`Response`.

Routing decision order (plan §1.3), highest precedence first:

    0. ``model=`` pinned        → that exact provider:model, no routing
    1. ``level=`` pinned        → that tier
    2. deterministic bypass     → injectable predicate picks a tier (e.g. greetings → SIMPLE)
    3. hard-signal detector     → HARD (UP-only; never routes down)
    4. ambiguous middle         → a caller-supplied classifier, else the configured Strategy

Strategies for the middle: ``ROUTE_DEFAULT`` (default-to-capable), ``CLASSIFY`` (a cheap
dedicated classifier model labels the level, cached + budget-guarded, then dispatch to that
tier), ``CLASSIFY_AND_ANSWER`` (the classifier model answers directly, or emits the escalation
sentinel to bump to a stronger tier), and ``VERIFY_CASCADE`` (answer cheap, then a caller-
supplied verifier accepts it or escalates to the most capable tier).

The tool-use loop (M2) and structured-output decode (M3) run underneath whichever model
routing selects. Every model call (classify + answer + tool iterations) is recorded into the
response's per-model usage breakdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import random
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

from maslul.cache import Embedder, ResponseCache
from maslul.config import RouterConfig
from maslul.errors import AuthError, ConfigError, MaslulError, ProviderError, RateLimited, Timeout
from maslul.providers import Provider, build_provider
from maslul.types import (
    BypassPredicate,
    Classifier,
    CompleteHook,
    ErrorHook,
    HardSignal,
    Level,
    MediaPart,
    Message,
    ModelSpec,
    ModelUsage,
    Request,
    Response,
    RouteHook,
    RoutingDecision,
    Strategy,
    ToolCall,
    ToolExecutor,
    Usage,
    Verifier,
    canonical_provider,
)

_T = TypeVar("_T")

# Guard against a runaway tool loop.
_MAX_TOOL_ITERATIONS = 8
# Where an escalation goes when its sentinel names no known level.
_DEFAULT_ESCALATION = Level.HARD
# Headroom for a classify call — small, but enough for a thinking classifier to reason then label.
_CLASSIFY_MAX_TOKENS = 512

#: Emitted verbatim by a CLASSIFY_AND_ANSWER model that declines to answer and wants escalation.
ESCALATE_SENTINEL = "⟦MASLUL::ESCALATE::hard⟧"
_ESCALATE_RE = re.compile(r"^\s*⟦MASLUL::ESCALATE::(\w+)⟧")

_LEVEL_BY_NAME = {"simple": Level.SIMPLE, "medium": Level.MEDIUM, "hard": Level.HARD}
_LEVEL_SCHEMA = {
    "type": "object",
    "properties": {"level": {"type": "string", "enum": ["simple", "medium", "hard"]}},
    "required": ["level"],
    "additionalProperties": False,
}
_CLASSIFY_INSTRUCTIONS = (
    "You are a routing classifier. Decide how much *reasoning capability* the assistant needs "
    "to answer the user's request CORRECTLY — judge intrinsic difficulty, not how long the "
    "answer should be (a short prompt can be very hard; a long paste can be trivial). "
    "simple = trivial lookups, greetings, reformatting; medium = moderate or short multi-step "
    "reasoning; hard = deep reasoning, research, proofs, analysis, ambiguous or high-stakes. "
    "When unsure, pick the harder level. Respond with the level only."
)
_CLASSIFY_AND_ANSWER_GUIDANCE = (
    "Answer the user's request directly if you can do so correctly. If answering it correctly "
    "needs a more capable model, do NOT attempt it — reply with EXACTLY this and nothing "
    f"else: {ESCALATE_SENTINEL}"
)


class Router:
    """Routes a :class:`Request` to a provider/model and returns a normalized :class:`Response`.

    ``providers`` may be injected (the ``FakeProvider`` in tests); when omitted, the providers
    named by the configured tiers and classifier are auto-built from ``[maslul.providers.*]``.

    Injectable routing hooks: ``bypass_predicate`` (a deterministic tier fast-path),
    ``hard_signal`` (UP-only escalation; defaults to :func:`default_hard_signal`), and
    ``classifier`` (the caller's own classification method for the ambiguous middle).
    Observability hooks ``on_route`` / ``on_complete`` may be passed here or registered later;
    ``on_complete`` receives each :class:`Response` with its per-model ``usage_records``.
    """

    def __init__(
        self,
        config: RouterConfig | Mapping[str, Any],
        providers: Mapping[str, Provider] | None = None,
        *,
        missing_provider: str = "error",
        embed: Embedder | None = None,
        bypass_predicate: BypassPredicate | None = None,
        hard_signal: HardSignal | None = None,
        classifier: Classifier | None = None,
        verifier: Verifier | None = None,
        on_route: RouteHook | None = None,
        on_complete: CompleteHook | None = None,
        on_error: ErrorHook | None = None,
    ) -> None:
        """``missing_provider`` controls what happens when a tier (or the classifier) references a
        provider that can't be used — its credentials aren't configured, or its injected instance
        is absent. ``"error"`` (default) surfaces it; ``"degrade"`` remaps each such tier to the
        nearest available tier and drops an unavailable classifier (downgrading a classify strategy)
        — so a deploy runs with only the providers it actually configured."""
        self._config = (
            config if isinstance(config, RouterConfig) else RouterConfig.from_dict(config)
        )
        if providers is None:
            providers = self._auto_build(missing_provider == "degrade")
        self._providers: dict[str, Provider] = {
            canonical_provider(name): p for name, p in providers.items()
        }
        if missing_provider == "degrade":
            self._degrade_to_available()
        self._cache = ResponseCache(self._config.cache, embed)
        self._bypass = bypass_predicate
        self._hard_signal = hard_signal or default_hard_signal
        self._classifier = classifier
        self._verifier = verifier
        self._on_route: list[RouteHook] = [on_route] if on_route else []
        self._on_complete: list[CompleteHook] = [on_complete] if on_complete else []
        self._on_error: list[ErrorHook] = [on_error] if on_error else []
        self._classify_cache: dict[str, Level] = {}

    @classmethod
    def from_toml(
        cls,
        path: str | os.PathLike[str],
        providers: Mapping[str, Provider] | None = None,
        **hooks: Any,
    ) -> Router:
        """Build a router from a TOML config file. Omit ``providers`` to auto-build them from
        the ``[maslul.providers.*]`` config; pass routing/observability hooks (and
        ``missing_provider``) as keywords."""
        return cls(RouterConfig.from_toml(path), providers, **hooks)

    def _auto_build(self, degrade: bool) -> dict[str, Provider]:
        """Build the providers referenced by the tiers/classifier from ``[maslul.providers.*]``.
        In ``degrade`` mode an unbuildable provider (missing credential or SDK) is skipped rather
        than raised."""
        built: dict[str, Provider] = {}
        for name in self._provider_names():
            try:
                built[name] = build_provider(name, self._config.providers.get(name, {}))
            except (ConfigError, ImportError):
                if not degrade:
                    raise
        return built

    def _degrade_to_available(self) -> None:
        """Remap any tier whose provider isn't available to the nearest available tier (escalating),
        and drop an unavailable classifier (downgrading a classify strategy to route_default)."""
        available = set(self._providers)
        tiers = self._config.tiers
        usable = {lvl: spec for lvl, spec in tiers.items() if spec.provider in available}
        if not usable:
            raise ConfigError("no configured tier has an available provider")
        for level in list(tiers):
            if tiers[level].provider in available:
                continue
            higher = [lvl for lvl in usable if lvl > level]
            tiers[level] = usable[min(higher)] if higher else usable[max(usable)]
        classifier = self._config.classifier
        if classifier is not None and classifier.provider not in available:
            self._config.classifier = None
            if self._config.strategy in (Strategy.CLASSIFY, Strategy.CLASSIFY_AND_ANSWER):
                self._config.strategy = Strategy.ROUTE_DEFAULT

    def on_route(self, callback: RouteHook) -> None:
        """Register a callback fired with ``(request, RoutingDecision)`` before each model call."""
        self._on_route.append(callback)

    def on_complete(self, callback: CompleteHook) -> None:
        """Register a callback fired with the final :class:`Response` (incl. usage_records)."""
        self._on_complete.append(callback)

    def on_error(self, callback: ErrorHook) -> None:
        """Register a callback fired on each failed model attempt (retry or fallback)."""
        self._on_error.append(callback)

    @property
    def config(self) -> RouterConfig:
        return self._config

    async def complete(
        self,
        req: Request,
        *,
        level: Level | None = None,
        model: str | ModelSpec | None = None,
        strategy: Strategy | None = None,
    ) -> Response:
        """Route ``req`` to a model and run it.

        ``model=`` pins an exact ``provider:model`` (skips routing); ``level=`` pins a tier;
        otherwise the routing brain decides (bypass → hard-signal → strategy/classifier). With
        ``req.tools`` + ``req.tool_executor`` the provider-agnostic tool loop runs underneath.

        A tool-free request may be served from the response cache (returned with zeroed usage +
        ``cached=True``), skipping routing and the model call entirely.
        """
        cacheable = self._cache.enabled and not req.tools and req.tool_executor is None
        cache_key = _cache_key(req, model, level) if cacheable else ""
        if cacheable:
            hit = await self._cache.get(cache_key)
            if hit is not None:
                for cb in self._on_complete:
                    cb(hit)
                return hit
        strat = strategy or self._config.strategy
        # One tool turn per request, shared by every model call that serves it: a strategy that
        # answers at one tier and then hands the request to another (VERIFY_CASCADE) resumes the
        # tools already run instead of running them again.
        turn = _ToolTurn(list(req.messages)) if _has_tools(req) else None
        decision, prepared = await self._route(
            req, level=level, model=model, strategy=strat, turn=turn
        )
        for cb in self._on_route:
            cb(req, decision)
        if prepared is not None:  # a strategy answered inline (already finalized)
            resp = prepared
        else:
            resp = await self._execute(
                decision.spec, decision.level, req, decision.classification, turn=turn
            )
        resp.level_used = decision.level
        if cacheable:
            await self._cache.put(cache_key, resp)
        for cb in self._on_complete:
            cb(resp)
        return resp

    async def _route(
        self,
        req: Request,
        *,
        level: Level | None,
        model: str | ModelSpec | None,
        strategy: Strategy,
        turn: _ToolTurn | None = None,
    ) -> tuple[RoutingDecision, Response | None]:
        if model is not None:  # 0. explicit model pin
            spec = model if isinstance(model, ModelSpec) else ModelSpec.parse(model)
            return RoutingDecision(spec, None, "model_pinned"), None
        if level is not None:  # 1. explicit level pin
            return RoutingDecision(self._spec_for_level(level), level, "level_pinned"), None
        if self._bypass is not None:  # 2. deterministic bypass (any tier)
            bypass_level = self._bypass(req)
            if bypass_level is not None:
                return RoutingDecision(
                    self._spec_for_level(bypass_level), bypass_level, "bypass"
                ), None
        if self._hard_signal(req):  # 3. hard-signal (UP-only)
            return RoutingDecision(
                self._spec_for_level(Level.HARD), Level.HARD, "hard_signal"
            ), None
        return await self._resolve_middle(req, strategy, turn)  # 4. ambiguous middle

    async def _resolve_middle(
        self, req: Request, strategy: Strategy, turn: _ToolTurn | None = None
    ) -> tuple[RoutingDecision, Response | None]:
        """Resolve the ambiguous middle: a caller-supplied classifier wins; else the strategy."""
        if self._classifier is not None:
            result = self._classifier(req)
            if inspect.isawaitable(result):
                result = await result
            if result is not None:
                return RoutingDecision(self._spec_for_level(result), result, "classifier"), None
        if strategy is Strategy.ROUTE_DEFAULT:
            level = self._config.default_level
            return RoutingDecision(
                self._spec_for_level(level), level, "strategy:route_default"
            ), None
        if strategy is Strategy.CLASSIFY:
            return await self._classify(req), None
        if strategy is Strategy.CLASSIFY_AND_ANSWER:
            return await self._classify_and_answer(req)
        if strategy is Strategy.VERIFY_CASCADE:
            return await self._verify_cascade(req, turn)
        raise ConfigError(f"unhandled strategy {strategy.value!r}")

    async def _verify_cascade(
        self, req: Request, turn: _ToolTurn | None = None
    ) -> tuple[RoutingDecision, Response | None]:
        """VERIFY_CASCADE: answer at the cheapest tier, run the caller's verifier, and escalate
        to the most capable tier if it rejects — catching silent under-escalation.

        With client tools, the cheap answer runs in ``turn``, which the escalated answer then
        resumes: the stronger model sees the tool calls and results already in hand and continues
        from them, so no tool runs twice for one request."""
        if self._verifier is None:
            raise ConfigError("VERIFY_CASCADE needs a verifier (Router(verifier=...))")
        floor = min(self._config.tiers)
        floor_spec = self._spec_for_level(floor)
        cheap = await self._execute(floor_spec, floor, req, turn=turn)
        ok = self._verifier(req, cheap)
        if inspect.isawaitable(ok):
            ok = await ok
        target = max(self._config.tiers)
        if ok or target <= floor:  # accepted, or nothing stronger to escalate to
            return RoutingDecision(floor_spec, floor, "verify_cascade:accepted"), cheap
        record = ModelUsage(floor_spec.provider, floor_spec.model, cheap.usage)
        decision = RoutingDecision(
            self._spec_for_level(target), target, "verify_cascade:escalate", record
        )
        return decision, None

    async def _classify(self, req: Request) -> RoutingDecision:
        """CLASSIFY: a cheap dedicated classifier model labels the level (cached + budget-guarded),
        then we dispatch to that tier. Classify usage is attributed on the decision."""
        spec = self._require_classifier()
        text = _request_text(req)
        if _approx_tokens(text) < self._config.min_tokens_to_classify:  # budget guard
            level = self._config.default_level
            return RoutingDecision(self._spec_for_level(level), level, "classify:below_budget")
        cache_key = _classify_cache_key(spec, text)
        cached = self._classify_cache.get(cache_key)
        if cached is not None:
            return RoutingDecision(self._spec_for_level(cached), cached, "classify:cached")
        provider = self._provider_for(spec)
        classify_req = Request(
            messages=[Message(role="user", content=text)],
            system=[_CLASSIFY_INSTRUCTIONS],
            response_format=_LEVEL_SCHEMA,
            max_tokens=_CLASSIFY_MAX_TOKENS,
        )
        try:
            resp = await self._with_retries(
                req, spec, lambda: self._invoke(provider, spec, classify_req)
            )
        except AuthError:
            raise
        except ProviderError:
            # The classifier only picks a tier; when it keeps failing, route as ROUTE_DEFAULT
            # would rather than fail a request some tier could answer. Not cached: the next
            # request tries the classifier again. The failed attempts produced no usage.
            if not self._config.fallback:
                raise
            level = self._config.default_level
            return RoutingDecision(self._spec_for_level(level), level, "classify:classifier_failed")
        level = _parse_classified_level(resp.text)
        self._classify_cache[cache_key] = level
        record = ModelUsage(spec.provider, spec.model, resp.usage)
        return RoutingDecision(self._spec_for_level(level), level, "classify", record)

    async def _classify_and_answer(self, req: Request) -> tuple[RoutingDecision, Response | None]:
        """CLASSIFY_AND_ANSWER: the classifier model gets the *full-capability* turn — it answers
        directly (running the tool loop and any web search, exactly like a normal turn) or emits the
        escalation sentinel on its first response, in which case we re-dispatch the original request
        to a stronger tier. The escalate-or-answer decision is read from that first response before
        any tools run; an answer then continues the tool loop seeded by it (no extra model call)."""
        spec = self._require_classifier()
        provider = self._provider_for(spec)
        guided = _with_guidance(req, _CLASSIFY_AND_ANSWER_GUIDANCE)
        try:
            first = await self._with_retries(
                req, spec, lambda: self._invoke(provider, spec, guided)
            )
        except AuthError:
            raise
        except ProviderError:
            # No tool has run yet, so re-dispatching the original request is safe here, unlike
            # after the seed. The failed attempts produced no response, so they carry no usage.
            if not self._config.fallback:
                raise
            target_spec = self._spec_for_level(_DEFAULT_ESCALATION)
            if target_spec == spec:
                raise
            return RoutingDecision(
                target_spec, _DEFAULT_ESCALATION, "classify_and_answer:classifier_failed"
            ), None
        target = _parse_escalation(first.text)
        if target is not None:  # declined → escalate; the classifier call still cost tokens
            record = ModelUsage(spec.provider, spec.model, first.usage)
            decision = RoutingDecision(
                self._spec_for_level(target), target, "classify_and_answer:escalate", record
            )
            return decision, None
        # Answered: finish the turn at this tier — drive the tool loop if client tools are in play.
        if _has_tools(req):
            resp = await self._execute(spec, None, req, seed=first, chain=self._inline_chain(spec))
        else:
            ledger: dict[tuple[str, str], Usage] = {}
            _record(ledger, first)
            resp = self._finalize(req, first, ledger)
        return RoutingDecision(spec, None, "classify_and_answer:answered"), resp

    async def _execute(
        self,
        spec: ModelSpec,
        level: Level | None,
        req: Request,
        classification: ModelUsage | None = None,
        *,
        seed: Response | None = None,
        chain: Iterable[ModelSpec] | None = None,
        turn: _ToolTurn | None = None,
    ) -> Response:
        """Run the answer with resilience: try the model (retrying transient errors), and on
        persistent failure fall back to the next-higher tier. ``AuthError`` never retries or
        falls back — it's a configuration problem.

        A tool loop survives its failed attempts: the next one resumes from the results already in
        hand, so no tool runs twice for one request, and the usage of every model call that
        succeeded is counted. ``seed`` is a first response already fetched for ``spec``; it is used
        once, by the first attempt, and ``chain`` replaces the tier-derived fallback chain.
        ``turn`` is the request's tool turn when an earlier call already worked on it."""
        ledger: dict[tuple[str, str], Usage] = {}
        if classification is not None:
            _record_usage(
                ledger, classification.provider, classification.model, classification.usage
            )
        if turn is None and _has_tools(req):
            turn = _ToolTurn(list(req.messages))
        last: MaslulError | None = None
        for fallback_spec in chain if chain is not None else self._fallback_chain(spec, level):
            if turn is not None:
                turn.responses = 0

            async def attempt(fallback_spec: ModelSpec = fallback_spec) -> Response:
                # Handed over once: the loop records the seed on entry, so a retry that got it
                # again would count that model call twice.
                nonlocal seed
                attempt_seed, seed = seed, None
                return await self._execute_once(
                    fallback_spec, req, ledger, turn, classification, attempt_seed
                )

            try:
                return await self._with_retries(req, fallback_spec, attempt)
            except AuthError:
                raise
            except ProviderError as e:  # retries spent, or not retryable → the next model
                last = e
        raise last if last is not None else ProviderError("no model available to execute request")

    async def _execute_once(
        self,
        spec: ModelSpec,
        req: Request,
        ledger: dict[tuple[str, str], Usage],
        turn: _ToolTurn | None,
        classification: ModelUsage | None,
        seed: Response | None = None,
    ) -> Response:
        provider = self._provider_for(spec)
        if turn is None:
            resp = await self._invoke(provider, spec, req)
            _record(ledger, resp)
        else:
            resp = await self._run_tool_loop(spec, provider, req, ledger, seed=seed, turn=turn)
        return self._finalize(req, resp, ledger, classification)

    async def _with_retries(
        self, req: Request, spec: ModelSpec, call: Callable[[], Awaitable[_T]]
    ) -> _T:
        attempt = 0
        while True:
            try:
                return await call()
            except AuthError:
                raise
            except (RateLimited, Timeout) as e:  # transient → retry this model
                for cb in self._on_error:
                    cb(req, spec, e)
                if attempt >= self._config.max_retries:
                    raise
                await self._sleep_backoff(attempt)
                attempt += 1
            except ProviderError as e:  # not retryable here
                for cb in self._on_error:
                    cb(req, spec, e)
                raise

    async def _invoke(self, provider: Provider, spec: ModelSpec, req: Request) -> Response:
        """One provider call, bounded by the per-call timeout (mapped to a retryable Timeout)."""
        if self._config.request_timeout is None:
            return await provider.complete(spec, req)
        try:
            return await asyncio.wait_for(
                provider.complete(spec, req), self._config.request_timeout
            )
        except TimeoutError as e:
            raise Timeout(f"provider call exceeded {self._config.request_timeout}s") from e

    async def _sleep_backoff(self, attempt: int) -> None:
        base = self._config.retry_base_delay
        delay = min(self._config.retry_max_delay, base * (2**attempt))
        await asyncio.sleep(delay + random.uniform(0, delay))  # full jitter

    def _fallback_chain(self, spec: ModelSpec, level: Level | None) -> Sequence[ModelSpec]:
        """The primary spec, then (when fallback is enabled and a tier was chosen) each
        higher tier — which may be a different provider, giving cross-provider resilience."""
        chain = [spec]
        if self._config.fallback and level is not None:
            for higher in Level:
                if higher > level:
                    tier = self._config.tiers.get(higher)
                    if tier is not None and tier not in chain:
                        chain.append(tier)
        return chain

    # The classifier is not a tier, so there is no "next tier up" to derive. An answer it gave
    # itself falls back to where its escalation sentinel points by default (HARD), which is the
    # same place a declined turn goes, and only when fallback is enabled.
    def _inline_chain(self, spec: ModelSpec) -> Iterator[ModelSpec]:
        yield spec
        if self._config.fallback:
            # Resolved on demand: an unconfigured tier is a ConfigError, as for an escalation, but
            # only once a fallback is actually needed, not on every turn that would have worked.
            target = self._spec_for_level(_DEFAULT_ESCALATION)
            if target != spec:
                yield target

    def _finalize(
        self,
        req: Request,
        resp: Response,
        ledger: dict[tuple[str, str], Usage],
        classification: ModelUsage | None = None,
    ) -> Response:
        _apply_structured(req, resp)
        resp.usage = _total(ledger)
        resp.usage_records = [ModelUsage(p, m, u) for (p, m), u in ledger.items()]
        if classification is not None:
            resp.classification_usage = classification.usage
        return resp

    async def _run_tool_loop(
        self,
        spec: ModelSpec,
        provider: Provider,
        req: Request,
        ledger: dict[tuple[str, str], Usage],
        *,
        seed: Response | None = None,
        turn: _ToolTurn | None = None,
    ) -> Response:
        """Drive the provider-agnostic tool loop. ``seed`` is an already-fetched first response
        (e.g. CLASSIFY_AND_ANSWER's answer turn) — used as turn 1 instead of making a fresh call.
        ``turn`` is an earlier attempt's progress on the same request, which this one resumes."""
        executor = req.tool_executor
        assert executor is not None
        turn = turn if turn is not None else _ToolTurn(list(req.messages))
        resp = seed
        while True:
            await _answer_pending(turn, executor)
            if turn.responses >= _MAX_TOOL_ITERATIONS:
                raise ProviderError(f"tool loop exceeded {_MAX_TOOL_ITERATIONS} iterations")
            if resp is None:
                choice = req.tool_choice
                if turn.executed and choice not in (None, "auto", "none"):
                    # A forced choice ("required" or a tool name) is for the first turn only: kept,
                    # it would force another call every turn and the model could never answer.
                    choice = None
                resp = await self._invoke(
                    provider, spec, replace(req, messages=list(turn.messages), tool_choice=choice)
                )
            turn.responses += 1
            _record(ledger, resp)
            if not resp.tool_calls:
                resp.tool_calls = list(turn.executed)  # surface the full tool I/O of the turn
                return resp
            turn.messages.append(
                Message(role="assistant", content=resp.text, tool_calls=resp.tool_calls)
            )
            turn.pending = list(resp.tool_calls)
            resp = None

    def _require_classifier(self) -> ModelSpec:
        if self._config.classifier is None:
            raise ConfigError("this strategy needs a [maslul.classifier] config entry")
        return self._config.classifier

    def _provider_names(self) -> set[str]:
        """Provider names referenced by the configured tiers and classifier."""
        names = {spec.provider for spec in self._config.tiers.values()}
        if self._config.classifier is not None:
            names.add(self._config.classifier.provider)
        return names

    def _spec_for_level(self, level: Level) -> ModelSpec:
        try:
            return self._config.tiers[level]
        except KeyError as e:
            raise ConfigError(f"no tier configured for level {level.name}") from e

    def _provider_for(self, spec: ModelSpec) -> Provider:
        try:
            return self._providers[spec.provider]
        except KeyError as e:
            raise ConfigError(
                f"no provider registered for {spec.provider!r} "
                f"(registered: {sorted(self._providers)})"
            ) from e


@dataclass
class _ToolTurn:
    # One request's tool loop, kept across its retries and fallbacks. A model call that fails after
    # tools ran must not run them again: a repeated read is a wasted query, but a repeated write is
    # a side effect the user asked for once, applied twice. Every attempt resumes from here.
    messages: list[Message]
    executed: list[ToolCall] = field(default_factory=list)
    # Calls the last model response made that have no result yet: a tool that raised is retried,
    # its siblings that returned are not.
    pending: list[ToolCall] = field(default_factory=list)
    # Responses from the current tier's model. Its retries share the iteration budget, so a retry is
    # not a fresh one; a fallback tier gets its own, and continues the transcript.
    responses: int = 0


def _has_tools(req: Request) -> bool:
    """Whether the router drives a client tool loop for ``req``."""
    return bool(req.tools) and req.tool_executor is not None


async def _answer_pending(turn: _ToolTurn, executor: ToolExecutor) -> None:
    while turn.pending:
        call = turn.pending[0]
        result = await executor(call)
        turn.executed.append(call)
        turn.messages.append(
            Message(role="tool", content=result, tool_call_id=call.id, name=call.name)
        )
        del turn.pending[0]


# Intent verbs that mark genuinely hard work — Hebrew + English (plan §1.2).
_HARD_SIGNAL_KEYWORDS = re.compile(
    r"תחקור|תנתח|נתח|השווה|הוכח|חקור|"
    r"\banaly[sz]e\b|\bresearch\b|\bprove\b|\bderive\b|\bcompare\b|\bevaluate\b",
    re.IGNORECASE,
)
_LONG_CONTEXT_CHARS = 8000


def default_hard_signal(req: Request) -> bool:
    """UP-only heuristic: route to HARD when there are explicit complexity markers — attached
    media, a very long context, fenced code, or an intent verb (Hebrew or English). Never a
    ``short ⇒ simple`` rule (plan §1.1): absence of a signal means *undecided*, not *easy*."""
    if req.media:
        return True
    text = _request_text(req)
    if len(text) > _LONG_CONTEXT_CHARS or "```" in text:
        return True
    return bool(_HARD_SIGNAL_KEYWORDS.search(text))


def _request_text(req: Request) -> str:
    return "\n".join(m.content for m in req.messages if m.content)


def _cache_key(req: Request, model: str | ModelSpec | None, level: Level | None) -> str:
    """A stable key over the salient request parts + any explicit pin — so different content,
    schemas, web-search flags, media, raw provider options, or pins never collide on a cache hit.

    Media is keyed by a digest of its bytes, not its count: two photos with the same question are
    two different requests. ``provider_options`` and ``server_tools`` are keyed because they can
    change the answer as much as the prompt does (a pinned ``system`` replaces ``req.system`` on
    Anthropic)."""
    parts = [
        *(req.system or []),
        *(f"{m.role}:{m.content}" for m in req.messages),
        json.dumps(req.response_format, sort_keys=True) if req.response_format else "",
        f"web_search={req.web_search}",
        f"web_search_max_uses={req.web_search_max_uses}" if req.web_search_max_uses else "",
        f"media={len(req.media or [])}",
        *(_media_key(part) for part in req.media or []),
        _json_key("server_tools", req.server_tools),
        _json_key("provider_options", req.provider_options),
        _params_key(req),
        f"model={model}",
        f"level={level}",
    ]
    return " ".join(p for p in parts if p)


def _media_key(part: MediaPart) -> str:
    return f"{part.mime_type}:{hashlib.sha256(part.data).hexdigest()}"


def _json_key(name: str, value: Any) -> str:
    """``name=<canonical JSON>`` when ``value`` is set, else empty (so an unset field leaves the
    key as it was). A value JSON can't encode is keyed by its ``repr``."""
    if not value:
        return ""
    return f"{name}={json.dumps(value, sort_keys=True, default=repr)}"


def _params_key(req: Request) -> str:
    """The generic generation parameters that change the answer, when any are set (empty
    otherwise, so a plain request keeps the key it always had)."""
    params = {
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "top_k": req.top_k,
        "seed": req.seed,
        "stop": req.stop,
        "reasoning": req.reasoning,
    }
    set_params = {k: v for k, v in params.items() if v is not None}
    return f"params={json.dumps(set_params, sort_keys=True)}" if set_params else ""


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)  # rough; the budget guard only needs an order-of-magnitude


def _classify_cache_key(spec: ModelSpec, text: str) -> str:
    digest = hashlib.sha256(text.encode()).hexdigest()
    return f"{spec.provider}:{spec.model}:{digest}"


def _parse_classified_level(text: str) -> Level:
    """Read a classifier reply into a Level. Unknown/garbled → HARD (escalate up, never down)."""
    try:
        name = json.loads(text).get("level", "")
    except (ValueError, TypeError, AttributeError):
        name = text
    return _LEVEL_BY_NAME.get(str(name).strip().lower(), Level.HARD)


def _parse_escalation(text: str) -> Level | None:
    """The escalation sentinel names a target level; tolerate leading whitespace + a trailing
    reason line. Returns None when the text is a real answer (no sentinel)."""
    match = _ESCALATE_RE.match(text or "")
    if match is None:
        return None
    return _LEVEL_BY_NAME.get(match.group(1).lower(), _DEFAULT_ESCALATION)


def _with_guidance(req: Request, guidance: str) -> Request:
    """Prepend a system instruction so it reaches the model *regardless of how the system prompt is
    delivered*. It always goes into ``req.system`` (which Gemini/xAI/OpenAI read). When a caller
    pins the system via ``provider_options["system"]`` (or the scoped ``["anthropic"]["system"]``)
    — Anthropic's prompt-caching pattern, where that value *overrides* ``req.system`` — the
    guidance is prepended there too, or it would be silently dropped (this broke
    ``classify_and_answer`` self-escalation for cached Anthropic callers). The original system
    value is preserved; only a constant prefix is added."""
    system = [guidance, *(req.system or [])]
    options = _pin_guidance(req.provider_options, guidance)
    scoped = req.provider_options.get("anthropic")
    if isinstance(scoped, Mapping):  # the scoped form: {"anthropic": {"system": ...}}
        options["anthropic"] = _pin_guidance(scoped, guidance)
    return replace(req, system=system, provider_options=options)


def _pin_guidance(options: Mapping[str, Any], guidance: str) -> dict[str, Any]:
    """A copy of ``options`` with ``guidance`` prepended to its pinned ``system``, if it has one.
    Any shape other than a string or a list of content blocks is left alone; ``req.system`` still
    carries the guidance."""
    out = dict(options)
    pinned = out.get("system")
    if isinstance(pinned, str):
        out["system"] = f"{guidance}\n\n{pinned}"
    elif isinstance(pinned, list):
        # Anthropic structured system: a list of content blocks (often cache_control-marked).
        out["system"] = [{"type": "text", "text": guidance}, *pinned]
    return out


def _record(ledger: dict[tuple[str, str], Usage], resp: Response) -> None:
    _record_usage(ledger, resp.provider, resp.model, resp.usage)


def _record_usage(
    ledger: dict[tuple[str, str], Usage], provider: str, model: str, usage: Usage
) -> None:
    _accumulate(ledger.setdefault((provider, model), Usage()), usage)


def _total(ledger: dict[tuple[str, str], Usage]) -> Usage:
    total = Usage()
    for u in ledger.values():
        _accumulate(total, u)
    return total


def _accumulate(total: Usage, u: Usage) -> None:
    total.input_tokens += u.input_tokens
    total.output_tokens += u.output_tokens
    total.cache_read_input_tokens += u.cache_read_input_tokens
    total.cache_creation_input_tokens += u.cache_creation_input_tokens


def _apply_structured(req: Request, resp: Response) -> None:
    """When ``response_format`` was requested, parse the JSON answer into ``Response.structured``.
    The provider already constrained the model to emit JSON; here we just decode the text. A
    parse failure (e.g. a refusal) leaves ``structured`` as ``None`` for the caller to handle."""
    if req.response_format is None or resp.structured is not None or not resp.text:
        return
    with contextlib.suppress(ValueError, TypeError):
        resp.structured = json.loads(resp.text)
