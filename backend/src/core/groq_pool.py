"""Groq keys and models, tried in turn, so one spent quota does not take the model away.

Up to eight keys come from the environment (GROQ_API_KEY, GROQ_API_KEY_2 ..
GROQ_API_KEY_8), and up to two models: GROQ_MODEL, then GROQ_FALLBACK_MODEL.
Each (key, model) pair is a lane. A call takes the main model's ready lanes in
rotation, then the fallback model's. When Groq answers with 429 (rate limit or
spent quota), 401/403 (bad or revoked key), or does not answer in time, that
lane sits out for a while and the same call moves straight on to the next, so
the person waiting sees no stall.

Every model is built with max_retries=0. The SDK's own retry honours Groq's
retry-after, which on a spent quota is up to a minute per attempt, and that
wait is what made a turn look frozen.

Groq counts limits per account (organisation) and per model, not per key: keys
from one account share one budget, and each model has its own. So extra keys
only add capacity from other accounts, and the fallback model adds a second
budget on every account.
"""

import asyncio
import contextvars
import json
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Type

import groq
from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq
from pydantic import BaseModel, ValidationError

from src.config import settings
from src.core.logger import pipeline_logger

STAGE = "GROQ KEYS"

RATE_LIMIT_PAUSE = 60.0  # when Groq gives no retry-after
LONGEST_PAUSE = 15 * 60.0  # a daily quota's retry-after can be hours; look again sooner
BAD_KEY_PAUSE = 6 * 60 * 60.0
UNREACHABLE_PAUSE = 2.0
# With every lane resting, how long one call may wait in all for the soonest to
# come back, rather than give up on a limit that resets in a few seconds.
# Someone watching a chat answer should not wait long; a contract review runs
# in the background and is better late than reduced to the rules.
INTERACTIVE_WAIT = 20.0
BACKGROUND_WAIT = 45.0
# Groq being down or slow is not about the key; after this many such failures
# in one call, trying more keys only adds waiting.
MAX_TRANSPORT_FAILURES = 2
# A reply that is not valid JSON for the schema is usually a one-off; one more
# try (on the next lane) normally fixes it, a third rarely does.
MAX_GENERATION_FAILURES = 2
# Groq's error codes for a structured reply the model got wrong.
_GENERATION_CODES = {"tool_use_failed", "json_validate_failed"}

# Told how many seconds a call is about to wait for a key, so a caller with
# someone watching can say so instead of looking frozen.
on_wait: contextvars.ContextVar[Callable[[float], None] | None] = contextvars.ContextVar(
    "groq_on_wait", default=None
)


@dataclass(frozen=True)
class Lane:
    """One key on one model."""

    key: str
    model: str


class NoLaneReady(RuntimeError):
    """Every key on every model is resting for longer than the call may wait."""


def groq_kwargs(lane: Lane, *, quick: bool = False, **overrides: Any) -> Dict[str, Any]:
    """Arguments for a ChatGroq on this lane that fails fast, so the pool can move on.

    `quick` asks gpt-oss models for low reasoning effort: the first words of a
    chat answer arrive in about half the time and use less of the minute's budget.
    """
    kwargs: Dict[str, Any] = {
        "model": lane.model,
        "groq_api_key": lane.key,
        "temperature": 0.0,
        "max_retries": 0,
        "request_timeout": settings.GROQ_TIMEOUT_SECONDS,
    }
    if quick and "gpt-oss" in lane.model:
        kwargs["reasoning_effort"] = "low"
    return {**kwargs, **overrides}


# Models whose tool calls break on long, nested schemas: measured on
# gpt-oss-20b, the legal analyst's reply came back as a cut-off tool call every
# time, while the same model in JSON mode, told the schema, answered validly.
JSON_MODE_MODELS = ("gpt-oss",)


def structured(lane: Lane, schema: Type[BaseModel], *, quick: bool = False) -> Any:
    """A model on this lane whose `ainvoke(prompt)` returns a `schema` instance."""
    if any(name in lane.model for name in JSON_MODE_MODELS):
        llm = ChatGroq(**groq_kwargs(lane, quick=quick)).bind(response_format={"type": "json_object"})
        return _JsonReply(llm, schema)
    return ChatGroq(**groq_kwargs(lane, quick=quick)).with_structured_output(schema)


class _JsonReply:
    """Structured output by JSON mode: the schema goes in the prompt and the
    reply is checked against it. A reply that does not fit raises
    OutputParserException, which the pool treats as worth one more try."""

    def __init__(self, llm: Any, schema: Type[BaseModel]) -> None:
        self._llm = llm
        self._schema = schema

    def _prompt(self, prompt: str) -> str:
        shape = json.dumps(_without_titles(self._schema.model_json_schema()), separators=(",", ":"))
        return (
            f"{prompt}\n\n[REPLY FORMAT]\nReply with one JSON object, and nothing else, "
            f"that matches this JSON schema:\n{shape}"
        )

    async def ainvoke(self, prompt: str, **kwargs: Any) -> BaseModel:
        if not isinstance(prompt, str):
            raise TypeError("JSON-mode structured output takes a text prompt")
        reply = await self._llm.ainvoke(self._prompt(prompt), **kwargs)
        try:
            return self._schema.model_validate_json(reply.content)
        except ValidationError as error:
            raise OutputParserException(f"Reply did not fit {self._schema.__name__}: {error}") from error


def _without_titles(node: Any) -> Any:
    """The schema without its "title" entries, which tell the model nothing
    the field names do not, to keep the prompt inside the minute's budget."""
    if isinstance(node, dict):
        return {k: _without_titles(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
    if isinstance(node, list):
        return [_without_titles(v) for v in node]
    return node


def _retry_after(error: groq.APIStatusError) -> float | None:
    try:
        value = error.response.headers.get("retry-after")
        return float(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


def _error_code(error: BaseException) -> str | None:
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict):
            return inner.get("code")
    return None


def _short(model: str) -> str:
    return model.rsplit("/", 1)[-1]


class KeyPool:
    def __init__(self) -> None:
        self._resting_until: Dict[Lane, float] = {}
        self._turn = 0

    def keys(self) -> List[str]:
        return settings.groq_api_keys

    def available(self) -> bool:
        return bool(self.keys())

    def _lanes(self, start: int = 0) -> List[Lane]:
        keys = self.keys()
        rotated = keys[start:] + keys[:start]
        return [Lane(k, m) for m in settings.groq_models for k in rotated]

    def order(self) -> List[Lane]:
        """Lanes to try for one call: the main model's ready lanes in rotation,
        then the fallback model's. Resting lanes are left out."""
        keys = self.keys()
        if not keys:
            # No key at all: one attempt with an empty key, which fails at once
            # and lets the caller take its rule-based path.
            return [Lane("", settings.GROQ_MODEL)]
        start = self._turn % len(keys)
        self._turn += 1
        return self._ready_lanes(start)

    def _ready_lanes(self, start: int = 0) -> List[Lane]:
        return [lane for lane in self._lanes(start) if self.ready(lane)]

    def ready(self, lane: Lane) -> bool:
        return self._resting_until.get(lane, 0.0) <= time.monotonic()

    def wait_for_soonest(self, limit: float) -> float | None:
        """Seconds until some lane is usable again, if no more than `limit`."""
        lanes = self._lanes()
        if not lanes:
            return None
        ready_at = min(self._resting_until.get(lane, 0.0) for lane in lanes)
        soonest = max(ready_at - time.monotonic(), 0.0)
        return soonest if soonest <= limit else None

    def succeeded(self, lane: Lane) -> None:
        self._resting_until.pop(lane, None)
        if lane.model != settings.GROQ_MODEL:
            pipeline_logger.log_step(
                STAGE,
                f"Answered by the fallback model {_short(lane.model)}: "
                f"every key on {_short(settings.GROQ_MODEL)} is at its limit",
                status="WARNING",
            )

    def _rest(self, lanes: List[Lane], seconds: float, reason: str) -> None:
        lanes = [lane for lane in lanes if lane.key]
        if not lanes:
            return
        until = time.monotonic() + seconds
        for lane in lanes:
            self._resting_until[lane] = until
        keys = self.keys()
        first = lanes[0]
        position = keys.index(first.key) + 1 if first.key in keys else "?"
        what = (
            f"Key #{position} on {_short(first.model)}"
            if len(lanes) == 1
            else f"Key #{position}" if len({lane.key for lane in lanes}) == 1
            else f"Model {_short(first.model)}"
        )
        left = len(self._ready_lanes())
        then = f"{left} lane(s) left to try" if left else "nothing left until one rests out"
        pipeline_logger.log_step(
            STAGE, f"{what} rests {seconds:.0f}s ({reason}); {then}", status="WARNING"
        )

    def handle(self, lane: Lane, error: BaseException) -> str:
        """Bench what the failure belongs to.

        Returns 'lane' (limit, quota, bad key or unknown model: move on),
        'transport' (Groq slow or down), 'generation' (a malformed structured
        reply: worth one more try) or 'other' (raise it).
        """
        if isinstance(error, groq.RateLimitError):
            wait = _retry_after(error) or RATE_LIMIT_PAUSE
            self._rest([lane], min(max(wait, 1.0), LONGEST_PAUSE), "rate limit or quota")
            return "lane"
        if isinstance(error, (groq.AuthenticationError, groq.PermissionDeniedError)):
            same_key = [Lane(lane.key, m) for m in settings.groq_models]
            self._rest(same_key, BAD_KEY_PAUSE, f"key rejected: {type(error).__name__}")
            return "lane"
        if isinstance(error, groq.NotFoundError):
            same_model = [Lane(k, lane.model) for k in self.keys()]
            self._rest(same_model, BAD_KEY_PAUSE, "model not available on Groq")
            return "lane"
        if isinstance(
            error, (groq.APIConnectionError, groq.InternalServerError, asyncio.TimeoutError)
        ):
            self._rest([lane], UNREACHABLE_PAUSE, f"no answer: {type(error).__name__}")
            return "transport"
        if isinstance(error, OutputParserException) or (
            isinstance(error, groq.BadRequestError) and _error_code(error) in _GENERATION_CODES
        ):
            return "generation"
        return "other"


pool = KeyPool()


class _Attempts:
    """The lanes one call may still try. Kept per call: calls run concurrently."""

    def __init__(self, max_wait: float) -> None:
        self._queue = pool.order()
        self._failures = {"transport": 0, "generation": 0}
        self._wait_left = max_wait
        self.last_error: BaseException | None = None

    async def next_lane(self) -> Lane | None:
        while True:
            # A lane benched since this call began (by this call or another) is skipped.
            while self._queue:
                lane = self._queue.pop(0)
                if pool.ready(lane):
                    return lane
            wait = pool.wait_for_soonest(self._wait_left)
            if wait is None:
                return None
            self._wait_left -= wait
            notify = on_wait.get()
            if notify and wait >= 1:
                notify(wait)
            await asyncio.sleep(wait)
            self._queue = pool.order()
            if not self._queue:
                return None

    def may_continue(self, lane: Lane, error: BaseException) -> bool:
        kind = pool.handle(lane, error)
        if kind == "other":
            return False
        self.last_error = error
        if kind in self._failures:
            self._failures[kind] += 1
            limit = MAX_TRANSPORT_FAILURES if kind == "transport" else MAX_GENERATION_FAILURES
            if self._failures[kind] >= limit:
                return False
            if kind == "generation":
                # Not the lane's fault: try again without benching anything,
                # on the next lane when there is one.
                if not self._queue:
                    self._queue = [lane]
        return True

    def give_up(self) -> BaseException:
        if self.last_error is not None:
            return self.last_error
        if not pool.available():
            return NoLaneReady("No Groq key is configured.")
        return NoLaneReady("Every Groq key is at its limit on every model for now.")


class FailoverModel:
    """A LangChain model run on each Groq lane in turn until one answers.

    `build(lane)` makes the runnable for one lane, for example
    `lambda lane: structured(lane, Schema)` or `lambda lane: ChatGroq(**groq_kwargs(lane))`.
    Failures that belong to a lane (rate limit, quota, bad key, no answer) move
    on to the next lane; a malformed structured reply is tried once more;
    anything else is raised at once.
    `max_wait` is how long the call may wait in all when every lane is resting.
    """

    def __init__(self, build: Callable[[Lane], Any], max_wait: float = BACKGROUND_WAIT):
        self._build = build
        self._max_wait = max_wait

    async def ainvoke(self, input: Any, **kwargs: Any) -> Any:
        attempts = _Attempts(self._max_wait)
        while (lane := await attempts.next_lane()) is not None:
            try:
                result = await self._build(lane).ainvoke(input, **kwargs)
            except Exception as error:
                if not attempts.may_continue(lane, error):
                    raise
                continue
            pool.succeeded(lane)
            return result
        raise attempts.give_up()

    async def astream(self, input: Any, **kwargs: Any) -> AsyncIterator[Any]:
        """Stream from the first lane that answers. Once text has arrived, a
        failure is raised rather than retried, so no answer is sent twice."""
        attempts = _Attempts(self._max_wait)
        while (lane := await attempts.next_lane()) is not None:
            started = False
            try:
                async for chunk in self._build(lane).astream(input, **kwargs):
                    started = True
                    yield chunk
            except Exception as error:
                if started or not attempts.may_continue(lane, error):
                    raise
                continue
            pool.succeeded(lane)
            return
        raise attempts.give_up()
