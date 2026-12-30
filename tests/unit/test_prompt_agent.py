# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A prompt agent's asks, through the real SAIA on llm-infer's scripted model."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from llm_infer.client import ChatRequest, ChatResponse
from llm_infer.client import Factory as LLMInferFactory
from llm_infer.schemas.openai import ChatCompletionUsage, FunctionCall, ToolCall

from llm_gent import FunctionTool, PlatformFactory, ToolsTrait
from llm_gent.agents.default import ChatAgent, Factory
from tests.helpers import make_test_logger


pytestmark = pytest.mark.unit


class _Model:
    """A scripted model: gives its replies in order, the last one for good, and keeps the requests."""

    def __init__(self, *replies: ChatResponse) -> None:
        self._replies = list(replies)
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        return self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]


def _says(text: str) -> ChatResponse:
    return ChatResponse(content=text)


def _calls(tool: str, **arguments: Any) -> ChatResponse:
    call = FunctionCall(name=tool, arguments=json.dumps(arguments))
    return ChatResponse(content="", tool_calls=[ToolCall(id=f"call-{tool}", function=call)])


async def look_up(question: str) -> str:
    """Look up the answer to a question."""
    return "42"


@contextmanager
def _agent(
    model: Callable[[ChatRequest], ChatResponse], *functions: Callable[..., Any], **config: Any
) -> Iterator[ChatAgent]:
    """A started chat agent on ``model``, with ``functions`` as its tools."""
    lg = make_test_logger()
    client = LLMInferFactory(lg).scripted(model)
    with PlatformFactory(lg).with_llm(client).from_config({}) as platform:
        agent = Factory(platform).from_config({"identity": {"name": "a"}, "chat": {}, **config})
        assert isinstance(agent, ChatAgent)
        if functions:
            tools = ToolsTrait(agent)
            for function in functions:
                tools.register(FunctionTool(function))
            agent.add_trait(tools)
        agent.start()
        try:
            yield agent
        finally:
            agent.stop()


class TestAnswers:
    """Without ``complete_task``, what the model says is the answer."""

    @pytest.fixture(autouse=True)
    def _no_worker_thread(self) -> Iterator[None]:
        """Tool calls run inline instead of on a worker thread."""

        async def inline(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
            return function(*args, **kwargs)

        with patch("asyncio.to_thread", inline):
            yield

    def test_an_agent_without_tools_answers_in_one_model_call(self) -> None:
        model = _Model(_says("Hello!"))

        with _agent(model, directive="Be brief.") as agent:
            answer = agent.ask("Say hello.")

        assert (answer.success, answer.content, answer.iterations) == (True, "Hello!", 1)
        assert len(model.requests) == 1

    def test_it_answers_once_its_tools_have_run(self) -> None:
        model = _Model(_calls("look_up", question="what?"), _says("It is 42."))

        with _agent(model, look_up) as agent:
            answer = agent.ask("What is it?")

        assert (answer.success, answer.content, answer.iterations) == (True, "It is 42.", 2)
        assert "42" in str(model.requests[-1].messages[-1])

    def test_one_that_never_stops_calling_tools_has_not_answered(self) -> None:
        model = _Model(_calls("look_up", question="what?"))

        with _agent(model, look_up, max_iterations=2) as agent:
            answer = agent.ask("What is it?")

        assert answer.success is False
        assert len(model.requests) == 2

    def test_without_tools_a_task_is_answered_like_a_question(self) -> None:
        with _agent(_Model(_says("Knock, knock.")), default_prompt="Tell a joke.") as agent:
            result = agent.run_once()

        assert (result.success, result.content) == (True, "Knock, knock.")

    def test_after_an_empty_reply_the_model_is_asked_again(self) -> None:
        model = _Model(_says(""), _says("It is 42."))

        with _agent(model) as agent:
            answer = agent.ask("What is it?")

        assert (answer.success, answer.content) == (True, "It is 42.")
        assert "empty" in str(model.requests[-1].messages[-1])

    def test_a_model_that_only_replies_with_nothing_has_not_answered(self) -> None:
        model = _Model(_says(" \n"))

        with _agent(model) as agent:
            answer = agent.ask("What is it?")

        assert (answer.success, len(model.requests)) == (False, 4)

    @pytest.mark.parametrize("reason", ["length", "max_tokens"])
    def test_an_answer_cut_off_at_the_models_output_limit_is_no_success(self, reason: str) -> None:
        """Its text is still returned."""
        model = _Model(ChatResponse(content="It is", finish_reason=reason))

        with _agent(model) as agent:
            answer = agent.ask("What is it?")

        assert (answer.success, answer.content, len(model.requests)) == (False, "It is", 1)

    def test_a_task_cut_off_at_the_models_output_limit_is_no_success(self) -> None:
        """Not even when SAIA's second model call takes the text for finished."""
        finished = {"category": "completed", "confidence": 1.0, "reason": "an answer"}
        cut_off = ChatResponse(content="It is", finish_reason="length")
        model = _Model(cut_off, _says(json.dumps(finished)))

        with _agent(model, look_up, default_prompt="What is it?") as agent:
            result = agent.run_once()

        assert (result.success, result.content, len(model.requests)) == (False, "It is", 2)

    def test_after_an_ask_without_an_answer_the_session_holds_the_question_alone(self) -> None:
        model = _Model(*[_says("")] * 4, _says("It is 42."))

        with _agent(model) as agent:
            agent.ask("What is it?").session.ask("Try again.")

        prompt = str(model.requests[-1].messages[-1])
        assert "User: What is it?" in prompt
        assert "Assistant:" not in prompt

    def test_an_answer_counts_its_tokens(self) -> None:
        usage = ChatCompletionUsage(prompt_tokens=3, completion_tokens=4, total_tokens=7)

        with _agent(_Model(ChatResponse(content="Hello!", usage=usage))) as agent:
            assert agent.ask("Say hello.").tokens_used == 7

    def test_with_complete_task_the_answer_is_what_it_reports(self) -> None:
        model = _Model(_calls("complete_task", status="done", conclusion="Hello!"))

        with _agent(model, tools={"complete_task": {}}) as agent:
            answer = agent.ask("Say hello.")

        assert (answer.success, answer.content) == (True, "Hello!")
