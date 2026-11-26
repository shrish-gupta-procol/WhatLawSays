"""Groq key failover: a spent or refused key hands the same call to the next one."""

import asyncio

import groq
import httpx
import pytest
from pydantic import BaseModel

from src.config import settings
from src.core import groq_pool
from src.core.groq_pool import FailoverModel, Lane

KEYS = ["key-one", "key-two", "key-three"]


def _status_error(cls, status, retry_after=None):
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "https://api.groq.com"))
    return cls("refused", response=response, body=None)


@pytest.fixture(autouse=True)
def three_keys(monkeypatch):
    for i, name in enumerate(["GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3"]):
        monkeypatch.setattr(settings, name, KEYS[i])
    for n in range(4, 9):
        monkeypatch.setattr(settings, f"GROQ_API_KEY_{n}", "")
    monkeypatch.setattr(settings, "GROQ_MODEL", "main-model")
    monkeypatch.setattr(settings, "GROQ_FALLBACK_MODEL", "")
    monkeypatch.setattr(groq_pool, "pool", groq_pool.KeyPool())
    yield


class Model:
    """Stands in for ChatGroq on one key; `failures` maps a key, or a
    (key, model) pair, to what it raises."""

    def __init__(self, key, failures, calls, model="main-model"):
        self.key, self.failures, self.calls, self.model = key, failures, calls, model

    def _failure(self):
        return self.failures.get((self.key, self.model)) or self.failures.get(self.key)

    async def ainvoke(self, prompt):
        self.calls.append(self.key)
        if failure := self._failure():
            raise failure
        return f"answer from {self.key}"

    async def astream(self, prompt):
        self.calls.append(self.key)
        if failure := self._failure():
            raise failure
        for piece in ("one ", "two"):
            yield piece


def failover(failures):
    calls = []
    return FailoverModel(lambda lane: Model(lane.key, failures, calls, lane.model)), calls


def test_keys_come_from_all_eight_slots_without_blanks_or_repeats(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY_5", "key-one")
    monkeypatch.setattr(settings, "GROQ_API_KEY_8", " key-eight ")
    assert settings.groq_api_keys == ["key-one", "key-two", "key-three", "key-eight"]


def test_a_rate_limited_key_hands_the_call_to_the_next():
    model, calls = failover({"key-one": _status_error(groq.RateLimitError, 429, retry_after=3600)})
    assert asyncio.run(model.ainvoke("q")) == "answer from key-two"
    assert calls == ["key-one", "key-two"]


def test_a_benched_key_is_skipped_by_later_calls():
    model, calls = failover({"key-one": _status_error(groq.RateLimitError, 429, retry_after=3600)})
    for _ in range(4):
        asyncio.run(model.ainvoke("q"))
    assert calls.count("key-one") == 1


def test_calls_rotate_across_keys():
    model, calls = failover({})
    for _ in range(3):
        asyncio.run(model.ainvoke("q"))
    assert sorted(calls) == sorted(KEYS)


def test_a_bad_key_is_skipped():
    model, calls = failover({"key-one": _status_error(groq.AuthenticationError, 401)})
    assert asyncio.run(model.ainvoke("q")) == "answer from key-two"


def test_an_error_that_is_not_the_keys_fault_is_raised_at_once():
    model, calls = failover({"key-one": ValueError("malformed reply")})
    with pytest.raises(ValueError):
        asyncio.run(model.ainvoke("q"))
    assert calls == ["key-one"]


def test_when_every_key_is_spent_the_last_error_is_raised():
    spent = _status_error(groq.RateLimitError, 429, retry_after=3600)
    model, calls = failover({k: spent for k in KEYS})
    with pytest.raises(groq.RateLimitError):
        asyncio.run(model.ainvoke("q"))
    assert calls == KEYS


def test_a_limit_that_resets_in_seconds_is_waited_for(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY_2", "")
    monkeypatch.setattr(settings, "GROQ_API_KEY_3", "")
    failures = {"key-one": _status_error(groq.RateLimitError, 429, retry_after=1)}
    calls = []

    class OnceThenFine(Model):
        async def ainvoke(self, prompt):
            if len(calls) == 1:
                failures.clear()
            return await super().ainvoke(prompt)

    model = FailoverModel(lambda lane: OnceThenFine(lane.key, failures, calls))
    assert asyncio.run(model.ainvoke("q")) == "answer from key-one"
    assert calls == ["key-one", "key-one"]


def test_groq_being_down_does_not_try_every_key():
    down = groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))
    model, calls = failover({k: down for k in KEYS})
    with pytest.raises(groq.APIConnectionError):
        asyncio.run(model.ainvoke("q"))
    assert len(calls) == groq_pool.MAX_TRANSPORT_FAILURES


def test_a_stream_moves_on_before_its_first_piece():
    model, calls = failover({"key-one": _status_error(groq.RateLimitError, 429, retry_after=3600)})

    async def collect():
        return [piece async for piece in model.astream("q")]

    assert asyncio.run(collect()) == ["one ", "two"]
    assert calls == ["key-one", "key-two"]


def test_a_stream_that_fails_part_way_is_not_restarted_on_another_key():
    calls = []

    class Breaks(Model):
        async def astream(self, prompt):
            calls.append(self.key)
            yield "one "
            raise _status_error(groq.RateLimitError, 429)

    model = FailoverModel(lambda lane: Breaks(lane.key, {}, calls))

    async def collect():
        return [piece async for piece in model.astream("q")]

    with pytest.raises(groq.RateLimitError):
        asyncio.run(collect())
    assert len(calls) == 1


def test_models_fail_fast_so_the_pool_can_move_on():
    kwargs = groq_pool.groq_kwargs(Lane("k", "main-model"))
    assert kwargs["model"] == "main-model"
    assert kwargs["max_retries"] == 0
    assert kwargs["request_timeout"] == settings.GROQ_TIMEOUT_SECONDS


def test_a_single_key_is_retried_once_after_a_network_blip(monkeypatch):
    monkeypatch.setattr(groq_pool, "UNREACHABLE_PAUSE", 0.05)
    monkeypatch.setattr(settings, "GROQ_API_KEY_2", "")
    monkeypatch.setattr(settings, "GROQ_API_KEY_3", "")
    failures = {"key-one": groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))}
    calls = []

    class BlipOnce(Model):
        async def ainvoke(self, prompt):
            if len(calls) == 1:
                failures.clear()
            return await super().ainvoke(prompt)

    model = FailoverModel(lambda lane: BlipOnce(lane.key, failures, calls))
    assert asyncio.run(model.ainvoke("q")) == "answer from key-one"
    assert calls == ["key-one", "key-one"]


def test_an_interactive_call_does_not_wait_long_for_a_spent_key():
    spent = _status_error(groq.RateLimitError, 429, retry_after=90)
    calls = []
    model = FailoverModel(
        lambda lane: Model(lane.key, {k: spent for k in KEYS}, calls), max_wait=groq_pool.INTERACTIVE_WAIT
    )
    with pytest.raises(groq.RateLimitError):
        asyncio.run(model.ainvoke("q"))
    assert calls == KEYS


def _tool_use_failed():
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com"))
    body = {"error": {"code": "tool_use_failed", "message": "Failed to parse tool call arguments as JSON"}}
    return groq.BadRequestError("bad", response=response, body=body)


def with_fallback(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_FALLBACK_MODEL", "small-model")


def fallback_model(failures):
    calls = []
    model = FailoverModel(lambda lane: Model(lane.key, failures, calls, lane.model))
    return model, calls


def test_when_the_main_model_is_spent_on_every_key_the_fallback_answers(monkeypatch):
    with_fallback(monkeypatch)
    spent = _status_error(groq.RateLimitError, 429, retry_after=3600)
    model, calls = fallback_model({(k, "main-model"): spent for k in KEYS})
    assert asyncio.run(model.ainvoke("q")) == "answer from key-one"
    # Three main-model lanes refused, then the first fallback lane answered.
    assert calls == KEYS + ["key-one"]


def test_the_main_model_is_preferred_while_any_key_has_room(monkeypatch):
    with_fallback(monkeypatch)
    spent = _status_error(groq.RateLimitError, 429, retry_after=3600)
    lanes = []
    failures = {("key-one", "main-model"): spent}
    model = FailoverModel(lambda lane: lanes.append(lane) or Model(lane.key, failures, [], lane.model))
    asyncio.run(model.ainvoke("q"))
    assert [lane.model for lane in lanes] == ["main-model", "main-model"]


def test_a_spent_main_model_does_not_bench_the_keys_fallback_lane(monkeypatch):
    with_fallback(monkeypatch)
    monkeypatch.setattr(settings, "GROQ_API_KEY_2", "")
    monkeypatch.setattr(settings, "GROQ_API_KEY_3", "")
    spent = _status_error(groq.RateLimitError, 429, retry_after=3600)
    model, calls = fallback_model({("key-one", "main-model"): spent})
    for _ in range(3):
        assert asyncio.run(model.ainvoke("q")) == "answer from key-one"
    # The main lane was tried once and then left to rest; the fallback kept answering.
    assert calls == ["key-one"] * 4


def test_a_rejected_key_is_benched_on_every_model(monkeypatch):
    with_fallback(monkeypatch)
    model, calls = fallback_model({"key-one": _status_error(groq.AuthenticationError, 401)})
    asyncio.run(model.ainvoke("q"))
    for _ in range(4):
        asyncio.run(model.ainvoke("q"))
    assert calls.count("key-one") == 1


def test_an_unknown_fallback_model_is_skipped_on_every_key(monkeypatch):
    with_fallback(monkeypatch)
    spent = _status_error(groq.RateLimitError, 429, retry_after=3600)
    gone = _status_error(groq.NotFoundError, 404)
    failures = {(k, "main-model"): spent for k in KEYS} | {(k, "small-model"): gone for k in KEYS}
    model, calls = fallback_model(failures)
    with pytest.raises(groq.NotFoundError):
        asyncio.run(model.ainvoke("q"))
    assert calls == KEYS + ["key-one"]


def test_a_malformed_structured_reply_is_tried_once_more():
    calls = []
    failures = {"key-one": _tool_use_failed()}
    model = FailoverModel(lambda lane: Model(lane.key, failures, calls))
    assert asyncio.run(model.ainvoke("q")) == "answer from key-two"
    assert calls == ["key-one", "key-two"]


def test_a_reply_malformed_twice_is_raised_for_the_rules_to_take_over():
    calls = []
    failures = {k: _tool_use_failed() for k in KEYS}
    model = FailoverModel(lambda lane: Model(lane.key, failures, calls))
    with pytest.raises(groq.BadRequestError):
        asyncio.run(model.ainvoke("q"))
    assert len(calls) == groq_pool.MAX_GENERATION_FAILURES


def test_a_malformed_reply_does_not_bench_the_key():
    calls = []
    failures = {"key-one": _tool_use_failed()}
    model = FailoverModel(lambda lane: Model(lane.key, failures, calls))
    asyncio.run(model.ainvoke("q"))
    failures.clear()
    assert groq_pool.pool.wait_for_soonest(0) == 0.0


def test_every_lane_resting_long_gives_a_clear_error(monkeypatch):
    spent = _status_error(groq.RateLimitError, 429, retry_after=3600)
    model, calls = failover({k: spent for k in KEYS})
    with pytest.raises(groq.RateLimitError):
        asyncio.run(model.ainvoke("q"))
    # A later call finds nothing ready and does not knock on resting keys.
    with pytest.raises(groq_pool.NoLaneReady):
        asyncio.run(model.ainvoke("q"))
    assert calls == KEYS


def test_models_come_main_first_without_blank_or_repeat(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_FALLBACK_MODEL", "main-model")
    assert settings.groq_models == ["main-model"]
    monkeypatch.setattr(settings, "GROQ_FALLBACK_MODEL", " small-model ")
    assert settings.groq_models == ["main-model", "small-model"]


def test_quick_reasoning_only_for_models_that_take_it():
    assert groq_pool.groq_kwargs(Lane("k", "openai/gpt-oss-20b"), quick=True)["reasoning_effort"] == "low"
    assert "reasoning_effort" not in groq_pool.groq_kwargs(Lane("k", "llama-x"), quick=True)


class _Reply(BaseModel):
    verdict: str
    reasons: list[str] = []


class _JsonChat:
    """Stands in for a ChatGroq in JSON mode: returns whatever text it is given."""

    def __init__(self, replies, prompts):
        self.replies, self.prompts = replies, prompts

    def bind(self, **kwargs):
        assert kwargs == {"response_format": {"type": "json_object"}}
        return self

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)

        class Message:
            content = self.replies.pop(0)

        return Message()


def test_gpt_oss_models_answer_in_json_mode_with_the_schema_in_the_prompt(monkeypatch):
    prompts = []
    monkeypatch.setattr(groq_pool, "ChatGroq", lambda **kw: _JsonChat(['{"verdict": "PASS"}'], prompts))
    model = FailoverModel(lambda lane: groq_pool.structured(lane, _Reply))
    monkeypatch.setattr(settings, "GROQ_MODEL", "openai/gpt-oss-20b")
    result = asyncio.run(model.ainvoke("Audit this."))
    assert result == _Reply(verdict="PASS")
    assert prompts[0].startswith("Audit this.") and '"verdict"' in prompts[0]
    assert '"title"' not in prompts[0]


def test_a_json_reply_that_does_not_fit_the_schema_is_tried_again(monkeypatch):
    prompts = []
    replies = ['{"reasons": ["no verdict"]}', '{"verdict": "FAIL"}']
    monkeypatch.setattr(groq_pool, "ChatGroq", lambda **kw: _JsonChat(replies, prompts))
    monkeypatch.setattr(settings, "GROQ_MODEL", "openai/gpt-oss-120b")
    model = FailoverModel(lambda lane: groq_pool.structured(lane, _Reply))
    assert asyncio.run(model.ainvoke("Audit this.")).verdict == "FAIL"
    assert len(prompts) == 2


def test_other_models_use_tool_calls(monkeypatch):
    built = []

    class Chat:
        def __init__(self, **kw):
            built.append(kw)

        def with_structured_output(self, schema):
            return ("tool calls", schema)

    monkeypatch.setattr(groq_pool, "ChatGroq", Chat)
    assert groq_pool.structured(Lane("k", "llama-x"), _Reply) == ("tool calls", _Reply)
