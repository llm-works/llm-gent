# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The bus trait: how an agent gets it, joins and leaves with it, and asks others through it."""

import math
from unittest.mock import MagicMock, patch

import pytest
from appinfra.runtime import Chan, StopSignal

from llm_gent.bus.client import Link
from llm_gent.bus.protocol import AskProgress, AskRequest, AskResponse, RegisterRequest, Response
from llm_gent.core.agent import Agent, AskStep
from llm_gent.core.errors import ConfigError
from llm_gent.core.platform import Factory as PlatformFactory
from llm_gent.core.traits import BusBinding, BusTrait
from llm_gent.core.traits import Registry as TraitRegistry
from llm_gent.runtime import Answer
from llm_gent.runtime.server.config import AgentServerConfig
from tests.helpers import make_platform, make_test_logger


pytestmark = pytest.mark.unit

LG = make_test_logger()


@pytest.fixture
def bus():
    """A client of the bus's Inbox; ``stream`` gives what the bus replies."""
    return MagicMock()


@pytest.fixture
def agent(bus):
    """An agent named "a" that uses the bus."""
    traits = TraitRegistry(LG)
    traits.register(BusTrait(Link(bus, Chan(None))))
    agent = Agent(LG, make_platform(LG, traits=traits), {"identity": {"name": "a"}})
    agent.use(BusTrait)
    return agent


@pytest.fixture
def binding(agent) -> BusBinding:
    return agent.require(BusTrait)


class TestAsking:
    def test_an_ask_goes_to_the_agent_named(self, bus, binding):
        bus.stream.return_value = iter([AskResponse(id="1", response="hello", session="s-2")])

        answer = binding.ask("b", "hi", "s-1", kwargs={"job": 1}, timeout=3.0)

        assert answer == Answer("hello", "s-2")
        [asked], timeout = bus.stream.call_args.args[:1], bus.stream.call_args.args[1]
        assert (asked.source, asked.to, timeout) == ("a", "b", 3.0)
        assert isinstance(asked.request, AskRequest)
        given = (asked.request.question, asked.request.session, asked.request.kwargs)
        assert given == ("hi", "s-1", {"job": 1})

    def test_a_streamed_ask_gives_the_steps_then_the_answer(self, bus, binding):
        step = AskProgress(id="1", name="thinking", data={"n": 1})
        bus.stream.return_value = iter([step, AskResponse(id="1", response="hello", session="s")])

        chunks = list(binding.ask_stream("b", "hi"))

        assert chunks == [AskStep("thinking", {"n": 1}), Answer("hello", "s")]

    def test_an_answer_is_waited_for_without_a_limit_unless_one_is_given(self, bus, binding):
        bus.stream.side_effect = lambda *_, **__: iter([AskResponse(id="1", response="hello")])

        binding.ask("b", "hi")
        list(binding.ask_stream("b", "hi"))

        assert [call.args[1] for call in bus.stream.call_args_list] == [math.inf, math.inf]

    def test_an_agent_that_is_not_on_the_bus_does_not_answer(self, bus, binding):
        error = "agent b is not on the bus"
        bus.stream.return_value = iter([Response(id="1", success=False, error=error)])

        with pytest.raises(RuntimeError, match=error):
            binding.ask("b", "hi")


class TestMembership:
    """An agent joins with the mailbox that is served for it, and leaves as it stops."""

    def test_it_joins_under_its_name_with_no_limit_but_the_stop(self, bus, binding):
        bus.stream.return_value = iter([Response(id="1")])
        mailbox, stop = MagicMock(), StopSignal()

        binding.join(mailbox, stop)

        join, timeout = bus.stream.call_args.args
        assert isinstance(join.request, RegisterRequest)
        assert (join.source, join.request.agent_id, join.mailbox) == ("a", "a", mailbox)
        assert timeout == math.inf
        assert bus.stream.call_args.kwargs == {"stop": stop}

    def test_it_leaves_as_it_stops(self, agent, binding):
        membership = MagicMock()
        agent.start()
        with patch.object(binding._client, "join", return_value=membership):
            binding.join(MagicMock(), StopSignal())
        membership.leave.assert_not_called()

        agent.stop()
        binding.on_stop()  # once more: it has left

        membership.leave.assert_called_once()

    def test_one_that_never_joined_has_nothing_to_leave(self, agent, bus):
        agent.start()

        agent.stop()

        bus.stream.assert_not_called()


class TestPlatform:
    """The platform has the trait once its factory is given the program's bus."""

    @pytest.fixture(autouse=True)
    def clients(self):
        with patch("llm_gent.core.platform.factory.LLMClientFactory"):
            yield

    def test_with_bus_gives_its_platforms_the_trait(self, bus):
        factory = PlatformFactory(LG)

        with_bus = factory.with_bus(Link(bus, Chan(None)))

        assert with_bus.from_config({}).traits.has(BusTrait)
        assert not factory.from_config({}).traits.has(BusTrait)


class TestConfig:
    """A prompt agent's ``bus`` section gives it the trait."""

    @staticmethod
    def _agent(platform, **sections):
        from llm_gent.agents.default import Factory

        return Factory(platform).from_config({"identity": {"name": "a"}, **sections})

    @pytest.mark.parametrize(
        ("sections", "used"),
        [({"bus": {}}, True), ({"bus": None}, False), ({}, False)],
        ids=["empty section", "null", "no section"],
    )
    def test_the_section_binds_it(self, agent, sections, used):
        assert self._agent(agent.platform, **sections).has(BusTrait) is used

    @pytest.mark.parametrize("kind", ["prompt", "programmatic"])
    def test_the_server_passes_the_section_on(self, kind):
        raw = {"type": kind, "task": {"description": "answer"}, "bus": {}}
        config = AgentServerConfig.from_dict({"agents": {"a": raw}}).agents["a"]

        assert config.factory_config("a")["bus"] == {}

    def test_a_platform_without_a_bus_refuses_the_section(self):
        with pytest.raises(ConfigError, match=r"'bus' is not on this platform.*with_bus\(\)"):
            self._agent(make_platform(LG), bus={})
