# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""AgentFactory(llm=...) and create(): a ready agent in one call, closed with its factory."""

import gc
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from appinfra import DotDict
from appinfra.log import LoggerFactory, create_lg
from llm_infer.client import ChatRequest, ChatResponse, LLMClient
from llm_infer.client import Factory as LLMInferFactory
from llm_infer.schemas.openai import FunctionCall, ToolCall

from llm_gent import AgentFactory, FileReadTool, MemoryTrait, PlatformFactory
from llm_gent.agents.default import Agent, ChatAgent
from llm_gent.agents.default import factory as default_factory
from llm_gent.core.errors import ConfigError
from llm_gent.core.platform import Platform
from llm_gent.core.traits.builtin.saia import SAIATrait
from llm_gent.core.traits.builtin.tools import ToolsTrait
from tests.helpers import make_platform, make_test_logger


pytestmark = pytest.mark.unit

_URL = "http://localhost:8000/v1"
_START = ChatAgent.start


@contextmanager
def _own_client() -> Iterator[MagicMock]:
    """llm-infer's ``from_config``, giving a stand-in client to a factory given no platform."""
    with patch.object(default_factory, "LLMClientFactory") as clients:
        made = clients.return_value.from_config
        made.return_value = MagicMock(spec=LLMClient)
        yield made


def list_files(folder: str) -> str:
    """List the files in a folder."""
    return "a.py"


@pytest.fixture
def requests() -> list[ChatRequest]:
    """What the model of ``platform`` was asked."""
    return []


@pytest.fixture
def platform(requests: list[ChatRequest]) -> Iterator[Platform]:
    """A platform on a scripted model that says hello."""
    with _platform(requests, calls=0) as platform:
        yield platform


@contextmanager
def _platform(requests: list[ChatRequest], *, calls: int) -> Iterator[Platform]:
    """A platform on a scripted model that calls ``try_again`` so many times, then says hello."""

    def reply(request: ChatRequest) -> ChatResponse:
        requests.append(request)
        if len(requests) > calls:
            return ChatResponse(content="Hello!")
        call = ToolCall(id="call", function=FunctionCall(name="try_again", arguments="{}"))
        return ChatResponse(content="", tool_calls=[call])

    lg = make_test_logger()
    client = LLMInferFactory(lg).scripted(reply)
    with PlatformFactory(lg).with_llm(client).from_config({}) as platform:
        yield platform


async def try_again() -> str:
    """Try again."""
    return "not yet"


async def _inline(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """``asyncio.to_thread`` without the thread."""
    return function(*args, **kwargs)


class TestCreate:
    def test_the_agent_answers_right_away(self, platform: Platform) -> None:
        with AgentFactory(platform) as factory:
            assert factory.create().ask("Say hello.").content == "Hello!"

    def test_its_prompt_is_the_system_prompt(
        self, platform: Platform, requests: list[ChatRequest]
    ) -> None:
        with AgentFactory(platform) as factory:
            factory.create("You explain this project.").ask("Say hello.")

        assert "You explain this project." in str(requests[0])

    def test_its_model_is_offered_functions_and_tools(
        self, platform: Platform, requests: list[ChatRequest]
    ) -> None:
        with AgentFactory(platform) as factory:
            factory.create(tools=[FileReadTool(), list_files]).ask("Say hello.")

        offered = {tool["function"]["name"] for tool in requests[0].tools or []}
        assert offered == {"read_file", "list_files"}

    def test_it_has_the_name_it_is_given(self, platform: Platform) -> None:
        with AgentFactory(platform) as factory:
            assert factory.create(name="guide").name == "guide"
            assert factory.create().name == "agent"

    def test_with_memory_it_needs_a_name(self) -> None:
        """Its facts and saved sessions are kept under it: unnamed agents would share them."""
        platform = make_platform(MagicMock(), memory=_memory())

        with AgentFactory(platform) as factory, pytest.raises(ConfigError, match="name"):
            factory.create()

    def test_a_factorys_own_agent_class_needs_chat(self, platform: Platform) -> None:
        class Plain(Agent):
            pass

        class PlainFactory(AgentFactory):
            agent_class = Plain

        with PlainFactory(platform) as factory, pytest.raises(ConfigError, match="a ChatAgent"):
            factory.create()

    def test_one_that_does_not_start_is_not_kept(self, platform: Platform) -> None:
        factory = AgentFactory(platform)

        with (
            patch.object(SAIATrait, "on_start", side_effect=RuntimeError("no model")),
            pytest.raises(RuntimeError, match="no model"),
        ):
            factory.create()

        assert not factory._agents

    @pytest.mark.parametrize(
        ("limit", "model_calls", "answered"),
        [({}, 50, False), ({"max_iterations": 3}, 3, False), ({"max_iterations": 0}, 61, True)],
        ids=["default", "given", "none"],
    )
    def test_an_ask_ends_at_its_limit_of_model_calls(
        self, requests: list[ChatRequest], limit: dict[str, int], model_calls: int, answered: bool
    ) -> None:
        with (
            patch("asyncio.to_thread", _inline),
            _platform(requests, calls=60) as platform,
            AgentFactory(platform) as factory,
        ):
            answer = factory.create(tools=[try_again], **limit).ask("Go.")

        assert (len(requests), answer.success) == (model_calls, answered)


class TestStop:
    """A stopped agent is let go of, so a program can make them as it needs them."""

    def test_the_factory_does_not_hold_it(self, platform: Platform) -> None:
        with AgentFactory(platform) as factory:
            agent = factory.create()
            agent.ask("Say hello.")
            held = weakref.ref(agent)

            agent.stop()
            del agent
            gc.collect()

            assert held() is None

    def test_the_others_run_on(self, platform: Platform) -> None:
        with AgentFactory(platform) as factory:
            first, second = factory.create(name="a"), factory.create(name="b")

            first.stop()

            assert second.ask("Say hello.").content == "Hello!"
            assert list(factory._agents) == [second]


class TestClose:
    def test_it_stops_the_agents_it_created_last_first(self, platform: Platform) -> None:
        stopped: list[str] = []
        with AgentFactory(platform) as factory:
            for name in ("a", "b"):
                agent = factory.create(name=name)
                agent.stop = MagicMock(side_effect=lambda name=name: stopped.append(name))

        assert stopped == ["b", "a"]

    def test_one_that_does_not_stop_keeps_none_running(self, platform: Platform) -> None:
        factory = AgentFactory(platform)
        first, second = factory.create(name="a"), factory.create(name="b")

        with patch.object(second, "stop", side_effect=RuntimeError("stuck")):
            factory.close()

        assert first._started is False

    def test_it_creates_none_afterwards(self, platform: Platform) -> None:
        factory = AgentFactory(platform)
        factory.close()

        with pytest.raises(RuntimeError, match="closed"):
            factory.create()

    def test_an_agent_asked_afterwards_says_why_it_does_not_answer(
        self, platform: Platform
    ) -> None:
        with AgentFactory(platform) as factory:
            agent = factory.create(name="guide")

        with pytest.raises(RuntimeError, match="'guide' is not running.* closing its factory"):
            agent.ask("Say hello.")

    def test_one_that_is_starting_meanwhile_is_stopped(self, platform: Platform) -> None:
        factory = AgentFactory(platform)
        started: list[ChatAgent] = []

        def start(agent: ChatAgent) -> None:
            _START(agent)
            started.append(agent)
            factory.close()

        with patch.object(ChatAgent, "start", start), pytest.raises(RuntimeError, match="closed"):
            factory.create()

        assert [agent._started for agent in started] == [False]

    def test_a_platform_it_was_given_stays_open(self, platform: Platform) -> None:
        with patch.object(platform, "close") as close, AgentFactory(platform):
            pass

        close.assert_not_called()

    def test_a_platform_it_opened_is_closed_after_its_agents_and_before_its_model(self) -> None:
        closed: list[tuple[str, bool]] = []
        with _own_client() as made, AgentFactory(llm=_URL) as factory:
            agent = factory.create()
            opened, client = factory._platform, made.return_value
            client.aclose.side_effect = lambda: closed.append(("model", agent._started))
            with patch.object(opened, "close") as close:
                close.side_effect = lambda: closed.append(("platform", agent._started))
                factory.close()

        assert closed == [("platform", False), ("model", False)]

    async def test_in_an_event_loop_its_model_is_closed_as_far_as_it_can_be(self) -> None:
        """Closing the client's async side takes a loop of its own, which a running one refuses."""
        with _own_client() as made, AgentFactory(llm=_URL):
            pass

        made.return_value.close.assert_called_once_with()
        made.return_value.aclose.assert_not_called()


class TestLogger:
    """A factory given no platform makes a logger; a process can make one of a name only once."""

    def test_the_first_factory_makes_it_with_the_others_held_off(self) -> None:
        held: list[bool] = []
        with patch.object(default_factory, "_create_own_lg") as create:
            create.side_effect = lambda: held.append(default_factory._OWN_LG_LOCK.locked())
            default_factory._own_lg()

        assert held == [True]

    def test_a_program_can_have_one_of_the_packages_name(self) -> None:
        create_lg("llm_gent", "warning")
        try:
            with _own_client(), AgentFactory(llm=_URL) as factory:
                assert factory._lg.name == "llm_gent.AgentFactory"
        finally:
            LoggerFactory.destroy("llm_gent")


class TestModel:
    """``llm``: where the model is, for a platform of the factory's own."""

    @staticmethod
    def _settings(llm: Any) -> dict[str, Any]:
        """What llm-infer makes the model's client of; the packaged backends are not in it."""
        with _own_client() as made, AgentFactory(llm=llm):
            return dict(made.call_args.args[0])

    def test_an_address_is_enough(self) -> None:
        assert self._settings(_URL) == {
            "type": "openai_compatible",
            "base_url": _URL,
            "model": "auto",
        }

    def test_settings_say_more(self) -> None:
        llm = {"base_url": "https://api.example.com/v1", "model": "big", "api_key": "k"}

        assert self._settings(llm) == {"type": "openai_compatible", **llm}

    def test_a_program_can_have_several_factories(self) -> None:
        with _own_client(), AgentFactory(llm=_URL) as one, AgentFactory(llm=_URL) as other:
            assert one._platform is not other._platform

    def test_a_platform_and_a_model_are_one_too_many(self, platform: Platform) -> None:
        with pytest.raises(TypeError, match="platform or llm"):
            AgentFactory(platform, llm=_URL)  # type: ignore[call-overload]

    def test_neither_is_one_too_few(self) -> None:
        with pytest.raises(TypeError, match="platform or llm"):
            AgentFactory()  # type: ignore[call-overload]


def _memory() -> MemoryTrait:
    """The platform's memory trait, on a patched kelt client."""
    with patch("llm_gent.core.traits.builtin.memory.KeltClient"):
        return MemoryTrait(
            MagicMock(), DotDict(), database=MagicMock(schema=None), chat_client=MagicMock()
        )


def test_tools_are_added_to_those_of_the_factory(platform: Platform) -> None:
    class Shells(AgentFactory):
        default_tools = {"shell": {}}

    with Shells(platform) as factory:
        agent = factory.create(tools=[list_files])

        assert set(agent.require(ToolsTrait).registry.list_names()) == {"shell", "list_files"}
