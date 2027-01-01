# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for the swarm hub coordinator."""

import math
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
from appinfra.runtime import Chan, FlatTimeout, Target
from appinfra.service import RestartPolicy

from llm_gent.bus.protocol import (
    AgentJoined,
    AgentLeft,
    AskProgress,
    AskRequest,
    AskResponse,
    ErrorReport,
    ErrorRequest,
    HeartbeatRequest,
    HeartbeatResponse,
    RegisterRequest,
    Response,
    ShutdownNotice,
    UnregisterRequest,
)
from llm_gent.bus.transport import MEMBERSHIP
from llm_gent.core.agent import AskStep, RunnableAgent
from llm_gent.core.platform import Config as PlatformConfig
from llm_gent.hub import Hub, HubConfig
from llm_gent.hub.heartbeat import HeartbeatService
from llm_gent.hub.registry import AgentHealth, AgentType
from llm_gent.hub.runs import RunSpawner
from llm_gent.runtime import Answer
from llm_gent.runtime.service import OwnPlatform


pytestmark = pytest.mark.unit


@pytest.fixture
def lg():
    return MagicMock()


def _hub(lg: MagicMock, config: HubConfig) -> Hub:
    """A hub as its run has begun, before setup(), with a mock of its bus and of its platform."""
    h = Hub(lg, config, MagicMock(), MagicMock(), PlatformConfig())
    h._retire = MagicMock()  # what retire() calls, set as the run begins
    return h


@pytest.fixture
def hub(lg):
    """Create a hub with mocked bus and services (zero grace for fast tests).

    setup() is not called: the services stand in for the ones it would start.
    """
    h = _hub(lg, HubConfig(max_restarts=3, shutdown_grace_secs=0.0, stop_timeout=7.0))
    h._services = MagicMock()
    return h


def _notices(hub: Hub) -> list[Any]:
    """What the hub has published on who joined and left."""
    calls = hub._bus.publish.call_args_list
    return [c.args[1] for c in calls if c.args[0] == MEMBERSHIP]


class TestHubRequestHandling:
    """Tests for hub bus message handling."""

    def test_register_request(self, hub):
        """Hub registers agent on register request."""
        req = RegisterRequest(
            agent_id="worker-1",
            capabilities=["fetch", "search"],
            metadata={"version": "1.0"},
        )
        resp = hub._handle_bus_request(req, "zmq-identity")

        assert resp.success is True
        assert resp.agent_id == "worker-1"

        entry = hub.registry.get("worker-1")
        assert entry is not None
        assert entry.agent_type == AgentType.EXTERNAL
        assert entry.capabilities == ["fetch", "search"]

        [notice] = _notices(hub)
        assert isinstance(notice, AgentJoined)
        assert notice.agent_id == "worker-1"
        assert notice.capabilities == ["fetch", "search"]

    def test_register_duplicate_updates(self, hub):
        """Re-registering updates the entry, and publishes no second AgentJoined."""
        req1 = RegisterRequest(agent_id="worker-1", capabilities=["v1"])
        hub._handle_bus_request(req1, "id1")

        req2 = RegisterRequest(agent_id="worker-1", capabilities=["v2"])
        hub._handle_bus_request(req2, "id1")

        entry = hub.registry.get("worker-1")
        assert entry is not None
        assert entry.capabilities == ["v2"]

        assert len(_notices(hub)) == 1

    def test_no_other_program_gets_an_injected_agents_name(self, hub):
        """Nor while its start or its stop is under way, and it has no entry."""
        hub._injected["agent-1"] = object()
        req = RegisterRequest(agent_id="agent-1", capabilities=["other"])

        resp = hub._handle_bus_request(req, b"id1")

        assert (resp.success, resp.error) == (False, "agent name agent-1 is taken")
        assert hub.registry.get("agent-1") is None
        assert _notices(hub) == []

    def test_unregister_request(self, hub):
        """Hub removes agent on unregister request."""
        hub.registry.register("worker-1")

        req = UnregisterRequest(agent_id="worker-1")
        resp = hub._handle_bus_request(req, "id1")

        assert resp.success is True
        assert hub.registry.get("worker-1") is None

        assert _notices(hub) == [AgentLeft(agent_id="worker-1", reason="voluntary")]

    def test_unregister_unknown_agent(self, hub):
        """Unregistering an unknown agent succeeds, and publishes no notice."""
        req = UnregisterRequest(agent_id="ghost")
        resp = hub._handle_bus_request(req, "id1")
        assert resp.success is True

        assert _notices(hub) == []

    def test_error_request(self, hub):
        """Hub acknowledges error escalation."""
        error = ErrorReport(severity="critical", source="llm", message="rate limited")
        req = ErrorRequest(agent_id="worker-1", error=error, escalation_reason="severity")
        resp = hub._handle_bus_request(req, "id1")

        assert resp.success is True
        assert resp.acknowledged is True

    def test_unknown_request_type(self, hub):
        """Hub returns error for unknown request types."""
        req = MagicMock(spec=["id"])
        req.id = "test-id"
        resp = hub._handle_bus_request(req, "id1")
        assert resp.success is False


class TestOwnAgentsOnTheBus:
    """An injected agent joins and leaves the bus from this program: it has no peer."""

    @pytest.fixture
    def joined(self, hub):
        """An injected agent that has joined."""
        hub.registry.register("a", AgentType.INJECTED)
        hub._injected["a"] = object()
        assert hub._handle_bus_request(RegisterRequest(agent_id="a"), None).success
        return hub

    def test_other_programs_are_told_once_it_joins(self, joined):
        assert _notices(joined) == [AgentJoined(agent_id="a", agent_type="injected")]

    def test_its_next_run_joining_before_the_last_has_left_is_no_news(self, joined):
        assert joined._handle_bus_request(RegisterRequest(agent_id="a"), None).success

        assert len(_notices(joined)) == 1

    def test_its_entry_stays_as_it_leaves(self, joined):
        """A restart may follow: the hub alone takes its agents off the registry."""
        joined._handle_bus_request(UnregisterRequest(agent_id="a"), None)

        assert joined.registry.get("a") is not None
        assert _notices(joined)[1:] == [AgentLeft(agent_id="a", reason="shutdown")]

    @pytest.mark.parametrize("known", [False, True], ids=["unknown", "another program's"])
    def test_an_agent_that_is_not_injected_is_refused(self, hub, known):
        if known:
            hub.registry.register("x", AgentType.EXTERNAL)

        response = hub._handle_bus_request(RegisterRequest(agent_id="x"), None)

        assert (response.success, response.error) == (False, "agent x is not one of the hub's")
        assert _notices(hub) == []

    def test_one_that_has_not_left_by_its_stop_is_taken_off(self, joined):
        """Its thread runs on past the limit: others would still ask it."""
        joined.stop_agent("a")

        joined._bus.forget.assert_called_once_with(joined._bus.holder.return_value)
        assert _notices(joined)[1:] == [AgentLeft(agent_id="a", reason="shutdown")]

    def test_one_that_has_left_is_not_told_of_twice(self, joined):
        joined._handle_bus_request(UnregisterRequest(agent_id="a"), None)

        joined.stop_agent("a")

        joined._bus.forget.assert_not_called()
        assert len(_notices(joined)) == 2


class TestHubHeartbeat:
    """Tests for heartbeat handling."""

    def test_heartbeat_response_updates_registry(self, hub):
        """Heartbeat response from broadcast updates registry stats."""
        from llm_gent.bus.protocol import AgentStats

        hub.registry.register("worker-1")
        resp = HeartbeatResponse(
            id="r1",
            agent_id="worker-1",
            round_id="abc123",
            stats=AgentStats(ticks=10, errors=1, llm_tokens_used=500),
        )
        hub._handle_heartbeat_response(resp)

        entry = hub.registry.get("worker-1")
        assert entry is not None
        assert entry.stats.ticks == 10

    def test_heartbeat_p2p_updates_registry(self, hub):
        """Agent-initiated p2p heartbeat updates registry and returns response."""
        from llm_gent.bus.protocol import AgentStats

        hub.registry.register("worker-1")
        req = HeartbeatRequest(
            agent_id="worker-1",
            stats=AgentStats(ticks=5, errors=0),
        )
        resp = hub._handle_heartbeat_p2p(req)

        assert isinstance(resp, HeartbeatResponse)
        assert resp.agent_id == "worker-1"
        entry = hub.registry.get("worker-1")
        assert entry is not None
        assert entry.stats.ticks == 5

    def test_heartbeat_unknown_agent_ignored(self, hub):
        """Heartbeat from unknown agent doesn't crash."""

        resp = HeartbeatResponse(id="r1", agent_id="ghost")
        hub._handle_heartbeat_response(resp)
        assert hub.registry.count == 0

    def test_non_heartbeat_message_ignored(self, hub):
        """Non-heartbeat messages on heartbeat handler are ignored."""
        hub._handle_heartbeat_response(RegisterRequest(agent_id="x"))

    def test_heartbeat_p2p_via_bus_request(self, hub):
        """HeartbeatRequest on DEALER is dispatched to p2p handler."""
        from llm_gent.bus.protocol import AgentStats

        hub.registry.register("worker-1")
        req = HeartbeatRequest(agent_id="worker-1", stats=AgentStats(ticks=7))
        resp = hub._handle_bus_request(req, "worker-1")

        assert isinstance(resp, HeartbeatResponse)
        assert resp.agent_id == "worker-1"


class TestHubMembership:
    """Tests for the notices on who joins and leaves."""

    def test_the_hubs_own_agents_are_not_published(self, hub):
        """They are not on the bus: a notice would name an agent that nobody can ask there."""
        from appinfra import DotDict

        with patch.object(hub, "_spawn_service"):
            hub.start_agent("a", DotDict({}))
        hub.stop_agent("a")

        assert _notices(hub) == []

    def test_an_agent_of_another_program_is_taken_off_the_bus_with_a_notice(self, hub):
        hub.registry.register("worker-1")

        hub.stop_agent("worker-1")

        hub._bus.forget.assert_called_once_with(hub._bus.holder.return_value)
        assert _notices(hub) == [AgentLeft(agent_id="worker-1", reason="shutdown")]

    def test_cleanup_dead_agents_publishes_a_notice(self, hub):
        """cleanup_dead_agents drops each dead agent from the bus and publishes AgentLeft."""
        from datetime import UTC, datetime, timedelta

        entry = hub.registry.register("dead-agent")
        # Make agent dead by backdating heartbeat
        entry.last_heartbeat = datetime.now(UTC) - timedelta(seconds=200)
        hub.registry.register("live-agent")
        # Its holder is looked up before the cleanup: after it, another may have the name
        hub._bus.holder.side_effect = lambda name: MagicMock(entry=hub.registry.get(name))

        removed = hub.cleanup_dead_agents()

        assert removed == ["dead-agent"]
        (forgotten,) = [c.args[0].entry for c in hub._bus.forget.call_args_list]
        assert forgotten is entry
        assert _notices(hub) == [AgentLeft(agent_id="dead-agent", reason="dead")]


class TestHubShutdown:
    """Tests for hub shutdown sequence."""

    def test_stop_broadcasts_shutdown_notice(self, hub):
        """Hub broadcasts ShutdownNotice before stopping."""
        from llm_gent.bus.protocol import ShutdownNotice

        hub.stop(reason="test shutdown")

        calls = hub._bus.broadcast.call_args_list
        assert len(calls) == 1
        notice = calls[0][0][0]
        assert isinstance(notice, ShutdownNotice)
        assert notice.reason == "test shutdown"
        assert notice.grace_period_secs == hub._config.shutdown_grace_secs

    def test_a_second_stop_does_nothing(self, hub, lg):
        """The bus has ended with the first: a notice on it would fail."""
        hub.stop()
        hub._bus.broadcast.side_effect = RuntimeError("bus has ended")
        lg.reset_mock()

        hub.stop()

        hub._bus.broadcast.assert_called_once()
        hub._retire.assert_called_once_with()
        assert lg.mock_calls == []

    def test_a_stop_that_was_interrupted_can_be_repeated(self, hub):
        services = hub._services
        with (
            patch.object(hub, "_await_agents_leaving", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            hub.stop()
        hub._retire.assert_not_called()

        hub.stop()

        services.cancel.assert_called_once_with(7.0)
        hub._retire.assert_called_once_with()

    def test_stop_ends_the_heartbeat_before_the_shutdown_notice(self, hub):
        """No heartbeat round goes out once agents have been told to shut down."""
        order = MagicMock()
        hub._bus, hub._services = order.bus, order.services

        hub.stop()

        calls = [c[0] for c in order.mock_calls]
        assert calls.index("services.remove") < calls.index("bus.broadcast")
        # No limit given: stop_timeout is the agents'
        order.services.remove.assert_called_once_with("hub-heartbeat")
        assert calls.index("services.remove().join") < calls.index("bus.broadcast")

    def test_stop_with_zero_grace_skips_wait(self, hub):
        """Hub with 0 grace period doesn't sleep."""
        hub._config.shutdown_grace_secs = 0.0
        with patch.object(hub.registry, "wait_empty") as wait:
            hub.stop()
        hub._bus.broadcast.assert_called_once()
        wait.assert_not_called()

    def test_stop_gives_every_agent_the_whole_stop_timeout_at_once(self, hub):
        """Every agent is told to stop before any is waited for, and the Services cancelled last."""
        order = MagicMock()
        hub._bus, hub._services = order.bus, order.services
        hub._injected.update({"agent-1": object(), "agent-2": object()})

        hub.stop()

        calls = [c[0] for c in order.mock_calls]
        flat = call.services.remove().cancel(FlatTimeout(7.0))  # the agent's work gets all, too
        told = [i for i, made in enumerate(order.mock_calls) if made == flat][:2]  # then cleanup
        joined = [
            i for i, name in enumerate(calls) if name == "services.remove().join" and i > min(told)
        ]
        assert max(told) < joined[0]
        assert joined[1] < calls.index("services.cancel")

    def test_stop_ends_the_agents_then_the_services_and_the_hubs_run_last(self, hub):
        """Its own agents first, then the others get their grace."""
        hub._config.shutdown_grace_secs = 5.0
        order = MagicMock()
        hub._bus, hub._services, hub._retire = order.bus, order.services, order.retire
        hub._injected["agent-1"] = object()
        hub.registry.register("agent-1", AgentType.INJECTED)

        with patch.object(hub.registry, "wait_empty", order.wait_empty):
            hub.stop()

        order.services.cancel.assert_called_once_with(7.0)
        own = order.mock_calls.index(call.services.remove("agent-1", timeout=math.inf))
        others = order.mock_calls.index(call.wait_empty(5.0))
        assert own < others < order.mock_calls.index(call.services.cancel(7.0))
        assert [c[0] for c in order.mock_calls[-2:]] == ["services.cancel().join", "retire"]
        assert hub._services is None
        assert hub.registry.get("agent-1") is None

    def test_stop_leaves_the_platform_it_was_given(self, hub):
        hub.stop()

        assert hub._platform.mock_calls == []

    def test_the_end_of_its_run_stops_the_hub(self, hub):
        services = hub._services

        hub.finalize()

        services.cancel.assert_called_once_with(7.0)

    def test_stop_ends_an_agent_still_starting_with_the_others(self, hub):
        """Its start was interrupted by a signal: stop() ends it as any agent, and cleans up."""
        from appinfra import DotDict

        services = hub._services
        with (
            patch.object(hub, "_spawn_service", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            hub.start_agent("agent-1", DotDict({}))

        hub.stop()

        removed = services.mock_calls.index(call.remove("agent-1", timeout=math.inf))
        assert removed < services.mock_calls.index(call.cancel(7.0))
        assert hub.registry.get("agent-1") is None


class TestHubAskOfItsOwnAgent:
    """An agent the hub has started is asked through its run, not over the bus."""

    @pytest.fixture
    def activity(self):
        """What the run of agent-1 has done; closed, it is over."""
        return Chan(None)

    @pytest.fixture
    def run(self, hub, activity):
        """The run of agent-1, as the hub asks it."""
        run = MagicMock()
        hub.registry.register("agent-1", AgentType.INJECTED)
        assert hub.registry.run_started("agent-1", run, activity)
        return run

    def test_ask_goes_to_its_run(self, hub, run):
        run.stream.return_value = iter([AskResponse(id="x", response="hello", session="s-1")])

        result = hub.ask("agent-1", "question", session="s-1", kwargs={"job": "j-1"}, timeout=5.0)

        assert result == Answer(response="hello", session="s-1")
        sent, timeout = run.stream.call_args.args
        assert (sent.question, sent.session, sent.kwargs) == ("question", "s-1", {"job": "j-1"})
        assert timeout == 5.0
        assert hub._client.mock_calls == []

    def test_between_two_runs_an_ask_and_a_feedback_fail_at_once(self, hub, run, activity):
        activity.close()

        with pytest.raises(RuntimeError, match="agent agent-1 is not running"):
            hub.ask("agent-1", "question")
        with pytest.raises(RuntimeError, match="agent agent-1 is not running"):
            hub.feedback("agent-1", "good job")


class TestHubAskFeedback:
    """Tests for ask/feedback of an agent of another program, over the bus."""

    @pytest.fixture
    def client(self, hub):
        """What the hub asks agent-1, which is registered, through."""
        hub.registry.register("agent-1")
        return hub._client

    def test_ask_goes_over_the_bus(self, hub, client):
        client.stream.return_value = iter([AskResponse(id="x", response="hello", session="s-1")])

        result = hub.ask("agent-1", "question", session="s-1", kwargs={"job": "j-1"}, timeout=5.0)

        assert result == Answer(response="hello", session="s-1")
        name, sent, timeout = client.stream.call_args.args
        assert (name, timeout) == ("agent-1", 5.0)
        assert (sent.session, sent.kwargs, sent.stream) == ("s-1", {"job": "j-1"}, False)

    def test_ask_stream_yields_the_steps_then_the_answer(self, hub, client):
        client.stream.return_value = iter(
            [
                AskProgress(id="x", name="model_call", data={"iteration": 1}),
                AskResponse(id="x", response="hello", session="s-1"),
            ]
        )

        items = list(hub.ask_stream("agent-1", "question", timeout=5.0))

        assert items == [AskStep("model_call", {"iteration": 1}), Answer("hello", "s-1")]
        name, sent, timeout = client.stream.call_args.args
        assert (name, sent.stream, timeout) == ("agent-1", True, 5.0)

    def test_ask_stream_failure_raises_after_the_steps(self, hub, client):
        client.stream.return_value = iter(
            [
                AskProgress(id="x", name="model_call"),
                AskResponse(id="x", success=False, error="oops"),
            ]
        )
        stream = hub.ask_stream("agent-1", "question")

        assert next(stream) == AskStep("model_call")
        with pytest.raises(RuntimeError, match="ask failed: oops"):
            next(stream)

    def test_an_unknown_agent_raises(self, hub):
        """At once: forward() does not wait for its first chunk to be taken."""
        for send in (
            lambda: hub.ask("ghost", "question"),
            lambda: hub.forward("ghost", AskRequest(question="question")),
            lambda: hub.feedback("ghost", "msg"),
        ):
            with pytest.raises(KeyError, match="Agent not found: ghost"):
                send()

    def test_feedback_goes_over_the_bus(self, hub, client):
        client.stream.return_value = iter([Response(id="x")])

        hub.feedback("agent-1", "good job")

        name, sent, _ = client.stream.call_args.args
        assert (name, sent.message) == ("agent-1", "good job")

    def test_ask_failure_raises_runtime_error(self, hub, client):
        """Ask raises RuntimeError when agent returns failure response."""
        client.stream.return_value = iter([AskResponse(id="x", success=False, error="oops")])

        with pytest.raises(RuntimeError, match="ask failed: oops"):
            hub.ask("agent-1", "question")

    def test_ask_answered_with_another_response_raises(self, hub, client):
        """A runner that does not know the ask answers with a plain Response: its error is raised."""
        unknown = Response(id="x", success=False, error="unknown request type")
        client.stream.return_value = iter([unknown])

        with pytest.raises(RuntimeError, match="unknown request type"):
            hub.ask("agent-1", "question")

    def test_feedback_failure_raises_runtime_error(self, hub, client):
        """Feedback raises RuntimeError when agent returns failure."""
        client.stream.return_value = iter([Response(id="x", success=False, error="bad feedback")])

        with pytest.raises(RuntimeError, match="feedback failed: bad feedback"):
            hub.feedback("agent-1", "msg")


class TestHubBroadcastPublish:
    """Tests for broadcast and publish passthrough."""

    def test_broadcast_delegates_to_bus(self, hub):
        """broadcast() passes message to bus.broadcast."""
        msg = ShutdownNotice(reason="test")
        hub.broadcast(msg)
        hub._bus.broadcast.assert_called_once_with(msg)

    def test_publish_delegates_to_bus(self, hub):
        """publish() passes topic and message to bus.publish."""
        msg = ShutdownNotice(reason="test")
        hub.publish("my-topic", msg)
        hub._bus.publish.assert_called_once_with("my-topic", msg)


class TestHubBusProperty:
    """Tests for Hub properties."""

    def test_bus_property_returns_bus(self, hub):
        """bus property returns the internal bus object."""
        assert hub.bus is hub._bus


class TestHubSetup:
    """Tests for Hub.setup()."""

    @pytest.fixture
    def scope_cls(self):
        """The Scope of what the hub runs, which needs a real task."""
        with patch("llm_gent.hub.hub.Scope") as scope_cls:
            yield scope_cls

    @pytest.fixture(autouse=True)
    def task(self):
        """The task that the hub's run is."""
        with patch("llm_gent.hub.hub.this_task") as this_task:
            yield this_task.return_value

    @pytest.fixture
    def services_cls(self, scope_cls):
        """What the hub starts its services with."""
        with patch("llm_gent.hub.hub.Services") as services_cls:
            yield services_cls

    def test_the_bus_has_the_hubs_handlers_before_the_setup(self, hub):
        """Without them it refuses the agents of other programs, and it runs by then."""
        hub._bus.on_request.assert_called_once_with(hub._handle_bus_request)
        hub._bus.subscribe.assert_called_once_with("heartbeat", hub._handle_heartbeat_response)

    def test_the_hubs_services_end_with_its_run(self, hub, services_cls, scope_cls, task):
        hub.setup()

        scope_cls.assert_called_once_with(task)
        (spawner,) = services_cls.start.call_args.args
        assert isinstance(spawner, RunSpawner)
        assert services_cls.start.call_args.kwargs == {"scope": scope_cls.return_value}
        services = services_cls.start.return_value
        assert hub._services is services
        assert services.spawn.call_args_list[0] == call(hub._runs)

    def test_heartbeat_is_a_service_on_the_bus_at_the_configured_interval(self, hub, services_cls):
        """The heartbeat runs as a HeartbeatService on the hub's Services."""
        hub._config.health_check_interval = 7.0

        hub.setup()

        (heartbeat,) = services_cls.start.return_value.spawn.call_args.args
        assert isinstance(heartbeat, HeartbeatService)
        assert heartbeat.interval == 7.0
        assert heartbeat._bus is hub._bus


class TestHubStopExtended:
    """Extended stop tests covering grace period and agent error handling."""

    def test_stop_waits_out_the_grace_only_while_agents_are_registered(self, hub):
        """The grace period ends early once every agent has unregistered."""
        hub._config.shutdown_grace_secs = 5.0
        order = MagicMock()
        hub._registry, hub._services = order.registry, order.services
        order.registry.list_agents.return_value = []

        hub.stop()

        calls = [c[0] for c in order.mock_calls]
        order.registry.wait_empty.assert_called_once_with(5.0)
        assert calls.index("registry.wait_empty") < calls.index("services.cancel")

    def test_stop_logs_the_agents_left_after_the_grace(self, hub, lg):
        hub._config.shutdown_grace_secs = 5.0
        hub.registry.register("slow")

        with patch.object(hub.registry, "wait_empty", return_value=False):
            hub.stop()

        lg.info.assert_any_call("agents still registered after grace", extra={"agents": ["slow"]})

    def test_stop_catches_agent_stop_errors(self, hub, lg):
        """stop() logs warning but continues when stop_agent raises."""

        def remove(name, *, timeout=None):
            if name == "bad-agent":
                raise RuntimeError("boom")

        hub._injected["bad-agent"] = object()
        hub._services.remove.side_effect = remove
        hub.registry.register("bad-agent")
        services = hub._services

        hub.stop()

        # The other services and the hub's run still end despite the error
        services.cancel.assert_called_once_with(7.0)
        hub._retire.assert_called_once_with()
        # Warning logged for the failing agent
        lg.warning.assert_called()

    def test_stop_logs_no_error_for_an_agent_that_has_gone_meanwhile(self, hub, lg):
        """Its start, ended by the stop, has given its name up on another thread."""
        hub._injected.update({"a": object(), "b": object()})

        def gone_as_a_is_cleaned_up(_name):
            hub._injected.pop("b", None)
            return False

        with patch.object(hub.registry, "unregister", side_effect=gone_as_a_is_cleaned_up):
            hub.stop()

        assert hub._injected == {}
        lg.warning.assert_not_called()


class TestBroadcastErrorPaths:
    """Tests for _broadcast_shutdown and _publish_membership error paths."""

    def test_broadcast_shutdown_catches_bus_error(self, hub, lg):
        """_broadcast_shutdown logs warning when bus.broadcast raises."""
        hub._bus.broadcast.side_effect = RuntimeError("bus down")
        hub._broadcast_shutdown("reason")

        lg.warning.assert_called()
        assert "failed to broadcast shutdown notice" in lg.warning.call_args[0][0]

    def test_publish_membership_catches_bus_error(self, hub, lg):
        """_publish_membership logs warning when bus.publish raises."""
        hub._bus.publish.side_effect = RuntimeError("bus down")
        notice = AgentJoined(agent_id="x", agent_type="external", capabilities=[])
        hub._publish_membership(notice)

        lg.warning.assert_called()
        assert "failed to publish membership notice" in lg.warning.call_args[0][0]


class TestHubStartAgent:
    """Tests for start_agent lifecycle."""

    def test_start_agent_registers_and_starts(self, hub):
        """start_agent registers agent, spawns its service."""
        from appinfra import DotDict

        with patch.object(hub, "_spawn_service") as mock_spawn:
            entry = hub.start_agent("test-agent", DotDict({}))

            assert entry is not None
            assert entry.agent_type == AgentType.INJECTED
            mock_spawn.assert_called_once()
            assert set(hub._injected) == {"test-agent"}

    def test_a_stopped_agent_is_no_longer_injected(self, hub):
        """The hub records injected agents by name; stop_agent takes the name out."""
        from appinfra import DotDict

        with patch.object(hub, "_spawn_service"):
            hub.start_agent("test-agent", DotDict({}))

        hub.stop_agent("test-agent")

        assert hub._injected == {}
        hub._services.remove.assert_called_once_with("test-agent", timeout=math.inf)

    def test_a_name_already_injected_is_refused_and_its_agent_kept(self, hub):
        """A second start must not overwrite or clean up the running agent's state."""
        from appinfra import DotDict

        with patch.object(hub, "_spawn_service"):
            entry = hub.start_agent("test-agent", DotDict({}))

        with (
            patch.object(hub, "_spawn_service") as spawn,
            pytest.raises(ValueError, match="test-agent is taken"),
        ):
            hub.start_agent("test-agent", DotDict({}))

        spawn.assert_not_called()
        assert hub.registry.get("test-agent") is entry
        assert set(hub._injected) == {"test-agent"}

    def test_a_name_another_program_takes_as_the_agent_starts_is_refused(self, hub):
        """Its agent registers after the hub has looked, before the start has the name."""
        from appinfra import DotDict

        look, claim = hub._require_free, hub.registry.claim

        def registers_after(name):
            look(name)
            claim(name, AgentType.EXTERNAL)

        with (
            patch.object(hub, "_require_free", side_effect=registers_after),
            patch.object(hub, "_spawn_service") as spawn,
            pytest.raises(ValueError, match="ext is taken"),
        ):
            hub.start_agent("ext", DotDict({}))

        spawn.assert_not_called()
        assert hub._injected == {}
        assert hub.registry.get("ext").agent_type == AgentType.EXTERNAL

    @pytest.mark.parametrize("name", ["hub", "hub-agents", "hub-heartbeat"])
    def test_the_hubs_own_names_are_refused_before_anything_is_made(self, hub, name):
        from appinfra import DotDict

        with (
            patch.object(hub, "_spawn_service") as spawn,
            pytest.raises(ValueError, match=f"{name} is taken"),
        ):
            hub.start_agent(name, DotDict({}))

        spawn.assert_not_called()
        assert hub.registry.get(name) is None

    def test_a_connected_external_agents_name_is_refused_and_its_entry_kept(self, hub):
        """The entry stays the external agent's: not overwritten, not unregistered."""
        from appinfra import DotDict

        hub.registry.register("ext", capabilities=["search"])

        with (
            patch.object(hub, "_spawn_service") as spawn,
            pytest.raises(ValueError, match="ext is taken"),
        ):
            hub.start_agent("ext", DotDict({}))

        spawn.assert_not_called()
        entry = hub.registry.get("ext")
        assert entry.agent_type == AgentType.EXTERNAL
        assert entry.capabilities == ["search"]

    def test_start_agent_cleanup_on_runner_failure(self, hub):
        """start_agent cleans up when its service does not start."""
        from appinfra import DotDict

        with (
            patch.object(hub, "_spawn_service", side_effect=RuntimeError("no runner")),
            pytest.raises(RuntimeError, match="no runner"),
        ):
            hub.start_agent("bad-agent", DotDict({}))

        # Agent should be unregistered after failure
        assert hub.registry.get("bad-agent") is None
        assert hub._injected == {}

    def test_another_program_is_refused_the_name_until_a_failed_start_is_cleaned_up(self, hub):
        """Registered before the cleanup, its agent would be unregistered by it."""
        from appinfra import DotDict

        refused, unregister = [], hub.registry.unregister

        def claimed_first(name):
            refused.append(hub._handle_bus_request(RegisterRequest(agent_id=name), b"id1"))
            return unregister(name)

        with (
            patch.object(hub, "_spawn_service", side_effect=RuntimeError("no runner")),
            patch.object(hub.registry, "unregister", side_effect=claimed_first),
            pytest.raises(RuntimeError, match="no runner"),
        ):
            hub.start_agent("a", DotDict({}))

        assert [r.error for r in refused] == ["agent name a is taken"]

    def test_a_failed_start_leaves_the_names_next_holder(self, hub):
        """A stop has given the name up meanwhile, and another program has taken it."""
        from appinfra import DotDict

        def stopped_meanwhile(*_):
            hub.stop_agent("a")
            assert hub._handle_bus_request(RegisterRequest(agent_id="a"), b"id1").success
            raise RuntimeError("it was stopped")

        with (
            patch.object(hub, "_spawn_service", side_effect=stopped_meanwhile),
            pytest.raises(RuntimeError, match="it was stopped"),
        ):
            hub.start_agent("a", DotDict({}))

        assert hub.registry.get("a") is not None


class TestHubSpawn:
    """Tests for Hub.spawn(), which is given an agent, or a function that builds one."""

    @pytest.fixture
    def agent(self, hub):
        """Agent "a", built on the hub's platform."""
        return self._built(hub)

    @staticmethod
    def _built(hub: Hub) -> MagicMock:
        from appinfra import DotDict

        agent = MagicMock(spec=RunnableAgent, platform=hub._platform)
        agent.name, agent.config = "a", DotDict({"execution": "process"})
        return agent

    @staticmethod
    def _builds(hub: Hub, runs: int) -> list[Any]:
        """The ``build`` that each of the first ``runs`` runs is given."""
        make = hub._services.spawn.call_args.args[0]
        with patch("llm_gent.hub.hub.BuiltAgentService") as service:
            for _ in range(runs):
                make()
        return [made.kwargs["build"] for made in service.call_args_list]

    def test_it_runs_in_this_process_whatever_its_execution(self, hub, agent):
        entry = hub.spawn(agent)

        assert hub.registry.get("a") is entry
        assert entry.agent_type == AgentType.INJECTED
        assert hub._services.spawn.call_args.kwargs["target"] is Target.LOCAL

    def test_an_agent_given_is_that_of_every_run(self, hub, agent):
        entry = hub.spawn(agent)

        assert [build() for build in self._builds(hub, 3)] == [agent] * 3
        assert entry.restart_count == 2

    def test_a_function_given_is_called_for_every_run(self, hub):
        """Once before the first: it has the name."""
        agents = [self._built(hub) for _ in range(3)]
        build = MagicMock(side_effect=agents)

        hub.spawn(build)

        build.assert_called_once_with()
        assert [build() for build in self._builds(hub, 3)] == agents

    @pytest.mark.parametrize("as_function", [False, True])
    def test_one_of_another_platform_is_refused(self, hub, agent, as_function):
        """It is stopped if the hub had it built: the caller does not have it."""
        agent.platform = MagicMock()

        with pytest.raises(ValueError, match="agent a was built on another platform"):
            hub.spawn((lambda: agent) if as_function else agent)

        hub._services.spawn.assert_not_called()
        assert hub.registry.get("a") is None
        assert agent.stop.call_count == as_function

    @pytest.mark.parametrize("as_function", [False, True])
    def test_a_name_in_use_is_refused_and_its_holder_kept(self, hub, agent, as_function):
        holder = hub.spawn(self._built(hub))
        hub._services.reset_mock()

        with pytest.raises(ValueError, match="agent name a is taken"):
            hub.spawn((lambda: agent) if as_function else agent)

        hub._services.spawn.assert_not_called()
        assert hub.registry.get("a") is holder
        assert agent.stop.call_count == as_function


class TestHubSpawnService:
    """Tests for _spawn_service execution modes."""

    @pytest.mark.parametrize(
        ("config", "target"),
        [
            ({"execution": "thread"}, Target.LOCAL),
            ({}, Target.ISOLATED),
            ({"execution": "process"}, Target.ISOLATED),
        ],
    )
    def test_execution_mode_picks_thread_or_own_process(self, hub, config, target):
        """``execution: thread`` spawns on a thread; the default and ``process`` isolate it."""
        from appinfra import DotDict

        task = hub._spawn_service("agent-1", DotDict(config))

        hub._services.spawn.assert_called_once()
        kwargs = hub._services.spawn.call_args.kwargs
        assert kwargs["target"] is target
        assert kwargs["restart"] == RestartPolicy(on="failure", max_restarts=3, window=300.0)
        task.wait_ready.assert_called_once()
        assert task is hub._services.spawn.return_value

    def test_configured_restart_settings_reach_the_policy(self, lg):
        """The hub's max_restarts and restart_window, as configured, make the RestartPolicy;
        appinfra counts the restarts."""
        from appinfra import DotDict

        hub = _hub(lg, HubConfig(max_restarts=2, restart_window=60.0))
        hub._services = MagicMock()

        hub._spawn_service("agent-1", DotDict({}))

        policy = hub._services.spawn.call_args.kwargs["restart"]
        assert policy == RestartPolicy(on="failure", max_restarts=2, window=60.0)

    def test_each_run_gets_a_service_of_its_own(self, hub):
        """The hub spawns a factory, so a restart runs a fresh AgentService."""
        from appinfra import DotDict

        hub._spawn_service("agent-1", DotDict({}))
        make = hub._services.spawn.call_args.args[0]

        with patch("llm_gent.hub.hub.AgentService") as mock_svc:
            mock_svc.side_effect = lambda **_kwargs: MagicMock()
            first, second = make(), make()

        assert first is not second
        given = mock_svc.call_args.kwargs
        assert given["agent_name"] == "agent-1"
        assert (given["runs"], given["mailbox_config"]) == (hub._runs.chan, hub._config.mailbox)

    @pytest.mark.parametrize("execution", ["thread", "process"])
    def test_an_agent_on_a_thread_is_built_on_the_hubs_platform(self, hub, execution):
        """One in a process of its own opens one there, on the hub's settings and its bus."""
        from appinfra import DotDict

        hub._spawn_service("agent-1", DotDict({"execution": execution}))
        make = hub._services.spawn.call_args.args[0]

        with patch("llm_gent.hub.hub.AgentService") as mock_svc:
            make()

        own = OwnPlatform(hub._platform_config, hub._bus.link.return_value)
        given = mock_svc.call_args.kwargs["platform"]
        assert given == (hub._platform if execution == "thread" else own)

    def test_an_agent_may_set_the_size_of_its_own_mailbox(self, hub):
        from appinfra import DotDict

        hub._spawn_service("agent-1", DotDict({"mailbox": {"capacity": 3}}))
        make = hub._services.spawn.call_args.args[0]

        with patch("llm_gent.hub.hub.AgentService") as mock_svc:
            make()

        assert mock_svc.call_args.kwargs["mailbox_config"].capacity == 3
        assert hub._config.mailbox.capacity == 100

    def test_each_run_after_the_first_counts_as_a_restart(self, hub):
        from appinfra import DotDict

        entry = hub.registry.register("agent-1", AgentType.INJECTED)
        hub._spawn_service("agent-1", DotDict({}))
        make = hub._services.spawn.call_args.args[0]

        counts = []
        for _ in range(3):
            make()
            counts.append(entry.restart_count)

        assert counts == [0, 1, 2]

    def test_a_service_that_does_not_start_leaves_the_services(self, hub):
        """A failed start removes the spawned service, then raises how it failed."""
        from appinfra import DotDict

        task = hub._services.spawn.return_value
        task.wait_ready.side_effect = RuntimeError("setup failed")
        with pytest.raises(RuntimeError, match="setup"):
            hub._spawn_service("agent-1", DotDict({}))

        hub._services.remove.assert_called_once_with(task.name, timeout=math.inf)

    def test_before_start_there_is_nothing_to_spawn_on(self, hub):
        from appinfra import DotDict

        hub._services = None
        with pytest.raises(RuntimeError, match="not running"):
            hub._spawn_service("agent-1", DotDict({}))


class TestHubStopAgent:
    """Tests for stop_agent."""

    def test_stop_agent_with_runner(self, hub):
        """stop_agent stops its service and unregisters it."""
        hub.registry.register("agent-1", AgentType.INJECTED)
        hub._injected["agent-1"] = object()

        hub.stop_agent("agent-1")

        hub._services.remove.assert_called_once_with("agent-1", timeout=math.inf)
        hub._services.remove.return_value.cancel.assert_called_once_with(FlatTimeout(7.0))
        hub._services.remove.return_value.join.assert_called_once()
        assert "agent-1" not in hub._injected
        assert hub.registry.get("agent-1") is None

    def test_the_entry_kept_from_its_start_says_it_is_down(self, hub):
        """Also if the hub has not seen its run end: a thread may run on past its stop."""
        entry, run = hub.registry.register("agent-1", AgentType.INJECTED), MagicMock()
        hub._injected["agent-1"] = object()
        assert hub.registry.run_started("agent-1", run, Chan(None))

        hub.stop_agent("agent-1")

        assert (entry.health, entry.is_alive()) == (AgentHealth.UNHEALTHY, False)

    def test_stop_agent_without_runner(self, hub):
        """stop_agent works even if no runner exists for the agent."""
        hub.registry.register("agent-1")

        hub.stop_agent("agent-1")

        assert hub.registry.get("agent-1") is None

    def test_a_stop_of_an_unknown_agent_raises_and_leaves_nothing_behind(self, hub):
        with pytest.raises(KeyError, match="Agent not found: ghost"):
            hub.stop_agent("ghost")

        assert hub._turns == {}

    def test_stop_agent_cleanup_on_runner_error(self, hub):
        """stop_agent cleans up even if stopping its service raises."""
        hub.registry.register("agent-1")
        hub._services.remove.side_effect = RuntimeError("stop failed")
        hub._injected["agent-1"] = object()

        with pytest.raises(RuntimeError, match="stop failed"):
            hub.stop_agent("agent-1")

        # Cleanup still happens despite error (finally block)
        assert "agent-1" not in hub._injected
        assert hub.registry.get("agent-1") is None

    def test_another_program_is_refused_the_name_until_the_stop_is_done(self, hub):
        """Registered before the cleanup, its agent would be unregistered by it."""
        hub.registry.register("a", AgentType.INJECTED)
        hub._injected["a"] = object()
        refused, unregister = [], hub.registry.unregister

        def claimed_after(name):
            unregister(name)
            refused.append(hub._handle_bus_request(RegisterRequest(agent_id=name), b"id1"))

        with patch.object(hub.registry, "unregister", side_effect=claimed_after):
            hub.stop_agent("a")

        assert [r.error for r in refused] == ["agent name a is taken"]
        assert hub._handle_bus_request(RegisterRequest(agent_id="a"), b"id1").success

    def test_a_second_stop_leaves_the_names_next_holder(self, hub):
        """Of two stops at once, one gives the name up; the other's cleanup comes after that."""
        hub.registry.register("a")
        hub._injected["a"] = object()
        ends = hub._services.remove.return_value.join

        def other_stop_is_done():
            ends.side_effect = None
            hub.stop_agent("a")
            assert hub._handle_bus_request(RegisterRequest(agent_id="a"), b"id1").success

        ends.side_effect = other_stop_is_done

        hub.stop_agent("a")

        assert hub.registry.get("a") is not None
        hub._bus.forget.assert_not_called()

    def test_a_stop_leaves_an_agent_started_after_it_was_called(self, hub):
        """Another stop and a restart get their turns before it."""
        from appinfra import DotDict

        turn = hub._turn

        def after_a_restart(name):
            hub._turn = turn
            hub.stop_agent("a")
            hub.start_agent("a", DotDict({}))
            return turn(name)

        with patch.object(hub, "_spawn_service"):
            hub.start_agent("a", DotDict({}))
            hub._turn = after_a_restart

            hub.stop_agent("a")

        assert hub.registry.get("a") is not None
        assert "a" in hub._injected
        hub._services.remove.assert_called_once()  # by the other stop

    def test_a_waiting_stop_leaves_an_agent_restarted_meanwhile(self, hub):
        """The name changes hands as the stop, not in its turn yet, asks the services for "a"."""
        restarted = MagicMock()
        hub._injected["a"] = object()
        hub._turns["a"] = MagicMock()
        hub._turns["a"].acquire.side_effect = [False, True]

        def restart_first(*_, **__):
            hub._injected["a"] = object()
            return restarted

        hub._services.remove.side_effect = lambda *_, **__: restart_first().cancel()
        hub._services.current.side_effect = restart_first

        hub.stop_agent("a")

        restarted.cancel.assert_not_called()


class TestHubGetInsights:
    """Tests for get_insights."""

    def test_get_insights_known_agent(self, hub):
        """get_insights returns stats for known agent."""
        hub.registry.register("agent-1")
        insights = hub.get_insights("agent-1")

        assert len(insights) == 1
        assert insights[0]["type"] == "stats"
        assert "ticks" in insights[0]
        assert "errors" in insights[0]
        assert "health" in insights[0]

    def test_only_an_external_agent_has_a_last_heartbeat(self, hub):
        """The hub's own agents send none."""
        hub.registry.register("own", AgentType.INJECTED)
        external = hub.registry.register("ext")

        own, ext = (hub.get_insights(name)[0]["last_heartbeat"] for name in ("own", "ext"))

        assert (own, ext) == (None, external.last_heartbeat.isoformat())

    def test_get_insights_unknown_agent(self, hub):
        """get_insights returns empty list for unknown agent."""
        insights = hub.get_insights("ghost")
        assert insights == []
