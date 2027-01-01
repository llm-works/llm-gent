# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The default agent's own HTTP routes."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from appinfra import DotDict

from llm_gent.agents.default import Agent
from llm_gent.agents.default import http as default_http
from llm_gent.bus.protocol import HTTPRequest
from llm_gent.core.agent import ExecutionResult
from llm_gent.core.llm.caller import CallResult
from llm_gent.core.traits import HTTPTrait
from llm_gent.core.traits.builtin.directive import DirectiveTrait
from llm_gent.core.traits.builtin.memory import MemoryTrait
from tests.helpers import create_mock_trait, make_platform


pytestmark = pytest.mark.unit


@pytest.fixture
def caller():
    """What calls the agent's model, which replies "Hello!"."""
    reply = CallResult(
        content="Hello!",
        model="gpt-4",
        usage={"total_tokens": 25},
        tool_calls=None,
        adapter=None,
        dry_run=False,
        raw_response=None,
    )
    with patch("llm_gent.agents.default.agent.Caller") as made:
        made.return_value.chat.return_value = reply
        yield made.return_value


@pytest.fixture
def agent(caller) -> Agent:
    """An agent that answers over HTTP, without a memory or a directive."""
    lg = MagicMock()
    config = DotDict(identity={"name": "test"}, default_prompt="")
    agent = Agent(lg=lg, platform=make_platform(lg), config=config)
    agent.use(HTTPTrait)
    return agent


@pytest.fixture
def memory(agent):
    """The agent's memory, which finds one fact."""
    fact = MagicMock(id=42, content="User prefers Python", category="preferences")
    memory = create_mock_trait(
        MemoryTrait,
        remember={"return_value": 42},
        recall={"return_value": [MagicMock(entity=fact, score=0.85)]},
        forget=MagicMock(),
        record_feedback=MagicMock(),
        has_embedder=True,
    )
    agent._traits.register(memory)
    return memory


def _answer(agent: Agent, method: str, path: str, body: Any = None, **query: str) -> Any:
    """The body that a request gets, with status 200."""
    status, answer = _status(agent, method, path, body, **query)
    assert status == 200, answer
    return answer


def _status(agent: Agent, method: str, path: str, body: Any = None, **query: str) -> Any:
    """The status and the body that a request gets."""
    request = HTTPRequest(method=method, path=path, query=query, body=body)
    response = agent.require(HTTPTrait).answer(request)
    return response.status, response.body


class TestComplete:
    def test_the_models_reply_and_an_id_to_give_feedback_by(self, agent):
        first, second = (
            _answer(agent, "POST", "/v1/complete", {"query": "Hello"}) for _ in range(2)
        )

        assert first["response_id"] != second["response_id"]
        assert {k: v for k, v in first.items() if k != "response_id"} == {
            "content": "Hello!",
            "model": "gpt-4",
            "tokens_used": 25,
        }

    @pytest.mark.parametrize(
        ("directive", "prompt", "system"),
        [
            (None, None, []),
            (None, "Answer in French.", ["Answer in French."]),
            ("You are terse.", None, ["You are terse."]),
            ("You are terse.", "Answer in French.", ["You are terse.\n\nAnswer in French."]),
        ],
    )
    def test_the_directive_leads_the_system_message(self, agent, caller, directive, prompt, system):
        if directive is not None:
            agent.add_trait(DirectiveTrait(agent, directive))

        _answer(agent, "POST", "/v1/complete", {"query": "Hello", "system_prompt": prompt})

        assert caller.chat.call_args.kwargs["messages"] == [
            *({"role": "system", "content": text} for text in system),
            {"role": "user", "content": "Hello"},
        ]

    def test_a_failure_of_the_model_is_the_agents(self, agent, caller):
        caller.chat.side_effect = ValueError("LLM error")

        status, _ = _status(agent, "POST", "/v1/complete", {"query": "Hello"})

        assert status == 500
        assert agent.lg.warning.call_args.args == ("http route failed",)


class TestFeedback:
    def test_it_is_kept_in_memory(self, agent, memory):
        response_id = _answer(agent, "POST", "/v1/complete", {"query": "Hello"})["response_id"]
        given = {"response_id": response_id, "signal": "negative", "correction": "Bonjour!"}

        assert _answer(agent, "POST", "/v1/feedback", given) == {"success": True}

        memory.record_feedback.assert_called_once_with(
            content="Bonjour!",
            signal="negative",
            context={"response_id": response_id, "correction": "Bonjour!"},
        )

    def test_one_on_a_response_that_is_not_known_is_refused(self, agent, memory, monkeypatch):
        """As the oldest is forgotten."""
        monkeypatch.setattr(default_http, "_MAX_RESPONSES", 1)
        old, new = (
            _answer(agent, "POST", "/v1/complete", {"query": "Hello"})["response_id"]
            for _ in range(2)
        )

        answers = [
            _status(agent, "POST", "/v1/feedback", {"response_id": known, "signal": "positive"})
            for known in (old, new)
        ]

        assert answers == [
            (404, {"detail": f"Unknown response_id: {old}"}),
            (200, {"success": True}),
        ]


class TestMemory:
    def test_remember(self, agent, memory):
        given = {"fact": "User likes Python", "category": "preferences"}

        assert _answer(agent, "POST", "/v1/remember", given) == {"fact_id": 42}
        memory.remember.assert_called_once_with(**given)

    def test_forget(self, agent, memory):
        assert _answer(agent, "DELETE", "/v1/facts/42") == {"success": True}
        memory.forget.assert_called_once_with(fact_id=42)

    def test_recall(self, agent, memory):
        answer = _answer(agent, "POST", "/v1/recall", {"query": "languages", "top_k": 3})

        fact = {"fact_id": 42, "content": "User prefers Python", "category": "preferences"}
        assert answer == {"facts": [fact | {"similarity": 0.85}]}
        memory.recall.assert_called_once_with(
            query="languages", top_k=3, min_similarity=0.5, categories=None
        )

    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("POST", "/v1/remember", {"fact": "x"}),
            ("POST", "/v1/recall", {"query": "x"}),
            ("DELETE", "/v1/facts/1", None),
        ],
    )
    def test_an_agent_without_one_says_so(self, agent, method, path, body):
        detail = {"detail": "the agent has no memory"}
        assert _status(agent, method, path, body) == (400, detail)

    def test_one_without_an_embedder_cannot_be_searched(self, agent, memory):
        memory.has_embedder = False

        status, answer = _status(agent, "POST", "/v1/recall", {"query": "x"})

        assert status == 400
        assert "has no embedder" in answer["detail"]

    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("POST", "/v1/remember", {}),
            ("POST", "/v1/recall", {"query": "x", "top_k": 0}),
            ("DELETE", "/v1/facts/first", None),
        ],
    )
    def test_what_does_not_fit_is_refused(self, agent, memory, method, path, body):
        assert _status(agent, method, path, body)[0] == 422


class TestInsights:
    @pytest.fixture
    def results(self, agent):
        """What the agent's last twelve cycles and asks gave."""
        results = [ExecutionResult(True, f"result {n}", iterations=n) for n in range(12)]
        agent._recent_results.extend(results)

    def test_the_last_results_as_many_as_asked_for(self, agent, results):
        assert _answer(agent, "GET", "/insights", limit="2") == {
            "insights": [
                {"success": True, "content": f"result {n}", "iterations": n} for n in (10, 11)
            ]
        }
        assert len(_answer(agent, "GET", "/insights")["insights"]) == 10

    @pytest.mark.parametrize("limit", ["0", "-1", "all"])
    def test_a_limit_that_is_none_is_refused(self, agent, limit):
        assert _status(agent, "GET", "/insights", limit=limit)[0] == 422
