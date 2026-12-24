# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for the swarm hub coordinator."""

from unittest.mock import MagicMock, call, patch

import pytest
from appinfra.runtime import Runtime, Target
from appinfra.service import Config as ServicesConfig
from appinfra.service import RestartPolicy

from llm_gent.bus.protocol import (
    AgentJoined,
    AgentLeft,
    AskResponse,
    ErrorReport,
    ErrorRequest,
    HeartbeatRequest,
    HeartbeatResponse,
    RegisterRequest,
    RelayRequest,
    RelayResponse,
    Response,
    ShutdownNotice,
    UnregisterRequest,
)
from llm_gent.bus.transport import WorkerBusConfig
from llm_gent.core.agent import AskStep
from llm_gent.hub import Hub, HubConfig
from llm_gent.hub.heartbeat import HeartbeatService
from llm_gent.hub.registry import AgentType
from llm_gent.runtime.handler import Answer


pytestmark = pytest.mark.unit


@pytest.fixture
def lg():
    return MagicMock()


@pytest.fixture
def hub(lg):
    """Create a hub with mocked bus, runtime and services (zero grace for fast tests).

    start() is not called: the services stand in for the ones it would start.
    """
    config = HubConfig(max_restarts=3, shutdown_grace_secs=0.0, stop_timeout=7.0)
    h = Hub(lg, config, bus_config=WorkerBusConfig())
    h._bus = MagicMock()
    h._runtime = MagicMock(spec=Runtime)  # a call it no longer has fails here
    h._services = MagicMock()
    return h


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

        # Verify AgentJoined broadcast
        from llm_gent.bus.protocol import AgentJoined

        calls = hub._bus.broadcast.call_args_list
        assert len(calls) == 1
        notice = calls[0][0][0]
        assert isinstance(notice, AgentJoined)
        assert notice.agent_id == "worker-1"
        assert notice.capabilities == ["fetch", "search"]

    def test_register_duplicate_updates(self, hub):
        """Re-registering updates entry without extra AgentJoined broadcast."""
        from llm_gent.bus.protocol import AgentJoined

        req1 = RegisterRequest(agent_id="worker-1", capabilities=["v1"])
        hub._handle_bus_request(req1, "id1")

        req2 = RegisterRequest(agent_id="worker-1", capabilities=["v2"])
        hub._handle_bus_request(req2, "id1")

        entry = hub.registry.get("worker-1")
        assert entry is not None
        assert entry.capabilities == ["v2"]

        # Only one AgentJoined (from first registration, not re-register)
        joined_calls = [
            c for c in hub._bus.broadcast.call_args_list if isinstance(c[0][0], AgentJoined)
        ]
        assert len(joined_calls) == 1

    def test_unregister_request(self, hub):
        """Hub removes agent on unregister request."""
        hub.registry.register("worker-1")
        hub._bus.broadcast.reset_mock()

        req = UnregisterRequest(agent_id="worker-1")
        resp = hub._handle_bus_request(req, "id1")

        assert resp.success is True
        assert hub.registry.get("worker-1") is None

        # Verify AgentLeft broadcast
        from llm_gent.bus.protocol import AgentLeft

        calls = hub._bus.broadcast.call_args_list
        assert len(calls) == 1
        notice = calls[0][0][0]
        assert isinstance(notice, AgentLeft)
        assert notice.agent_id == "worker-1"
        assert notice.reason == "voluntary"

    def test_unregister_unknown_agent(self, hub):
        """Unregistering unknown agent succeeds without phantom broadcast."""
        from llm_gent.bus.protocol import AgentLeft

        hub._bus.broadcast.reset_mock()
        req = UnregisterRequest(agent_id="ghost")
        resp = hub._handle_bus_request(req, "id1")
        assert resp.success is True

        # No AgentLeft broadcast for unknown agent
        left_calls = [
            c for c in hub._bus.broadcast.call_args_list if isinstance(c[0][0], AgentLeft)
        ]
        assert len(left_calls) == 0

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
        from llm_gent.bus.protocol import AgentStats, HeartbeatRequest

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
        from llm_gent.bus.protocol import AgentStats, HeartbeatRequest

        hub.registry.register("worker-1")
        req = HeartbeatRequest(agent_id="worker-1", stats=AgentStats(ticks=7))
        resp = hub._handle_bus_request(req, "worker-1")

        assert isinstance(resp, HeartbeatResponse)
        assert resp.agent_id == "worker-1"


class TestHubMembership:
    """Tests for membership broadcast behavior."""

    def test_stop_agent_no_duplicate_broadcast(self, hub):
        """stop_agent only broadcasts AgentLeft if agent was still registered."""
        from llm_gent.bus.protocol import AgentLeft

        hub.registry.register("worker-1")
        hub._injected.add("worker-1")
        hub._bus.broadcast.reset_mock()

        # Simulate runner's UnregisterRequest already removed the agent
        hub.registry.unregister("worker-1")
        hub._bus.broadcast.reset_mock()

        hub.stop_agent("worker-1")

        # No AgentLeft broadcast since agent was already unregistered
        left_calls = [
            c for c in hub._bus.broadcast.call_args_list if isinstance(c[0][0], AgentLeft)
        ]
        assert len(left_calls) == 0

    def test_cleanup_dead_agents_broadcasts(self, hub):
        """cleanup_dead_agents broadcasts AgentLeft for each dead agent."""
        from datetime import UTC, datetime, timedelta

        from llm_gent.bus.protocol import AgentLeft

        entry = hub.registry.register("dead-agent")
        # Make agent dead by backdating heartbeat
        entry.last_heartbeat = datetime.now(UTC) - timedelta(seconds=200)
        hub._bus.broadcast.reset_mock()

        removed = hub.cleanup_dead_agents()

        assert removed == ["dead-agent"]
        calls = hub._bus.broadcast.call_args_list
        assert len(calls) == 1
        notice = calls[0][0][0]
        assert isinstance(notice, AgentLeft)
        assert notice.agent_id == "dead-agent"
        assert notice.reason == "dead"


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
        hub.stop()
        hub._bus.broadcast.assert_called_once()
        hub._bus.stop.assert_called_once()

    def test_stop_gives_every_agent_the_whole_stop_timeout_at_once(self, hub):
        """Every agent is told to stop before any is waited for, and the Services cancelled last."""
        order = MagicMock()
        hub._bus, hub._services = order.bus, order.services
        hub._injected.update({"agent-1", "agent-2"})

        hub.stop()

        calls = [c[0] for c in order.mock_calls]
        told = [
            order.mock_calls.index(call.services.remove(name, timeout=7.0))
            for name in ("agent-1", "agent-2")
        ]
        joined = [
            i for i, name in enumerate(calls) if name == "services.remove().join" and i > min(told)
        ]
        assert max(told) < joined[0]
        assert joined[1] < calls.index("services.cancel")

    def test_stop_ends_the_services_before_cleaning_up_each_agent(self, hub):
        """stop() ends every service, then cleans up per agent, the bus, and the runtime last."""
        order = MagicMock()
        hub._bus, hub._services, hub._runtime = order.bus, order.services, order.runtime
        hub._injected.add("agent-1")
        hub.registry.register("agent-1")

        hub.stop()

        calls = [c[0] for c in order.mock_calls]
        order.services.cancel.assert_called_once_with(7.0)
        cancelled = calls.index("services.cancel().join")
        assert cancelled < calls.index("bus.remove_agent_transport")
        assert cancelled < calls.index("bus.stop")
        assert calls[-1] == "runtime.cancel().join"
        assert hub._services is None
        assert hub.registry.get("agent-1") is None

    def test_stop_ends_an_agent_still_starting_with_the_others(self, hub):
        """Its start was interrupted by a signal: stop() ends it as any agent, and cleans up."""
        from appinfra import DotDict

        services = hub._services
        with (
            patch.object(hub, "_create_channel"),
            patch.object(hub, "_spawn_service", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            hub.start_agent("agent-1", DotDict({}))

        hub.stop()

        removed = services.mock_calls.index(call.remove("agent-1", timeout=7.0))
        assert removed < services.mock_calls.index(call.cancel(7.0))
        assert hub.registry.get("agent-1") is None


class TestHubAskFeedback:
    """Tests for ask/feedback via channels."""

    def test_ask_uses_channel(self, hub):
        """Ask submits request through channel."""
        from llm_gent.bus.protocol import AskResponse

        mock_channel = MagicMock()
        mock_channel.submit.return_value = AskResponse(id="x", response="hello", session="s-1")
        hub._channels["agent-1"] = mock_channel

        result = hub.ask("agent-1", "question", session="s-1", kwargs={"job": "j-1"})
        assert result == Answer(response="hello", session="s-1")
        sent = mock_channel.submit.call_args[0][0]
        assert (sent.session, sent.kwargs, sent.stream) == ("s-1", {"job": "j-1"}, False)

    def test_ask_stream_yields_the_steps_then_the_answer(self, hub):
        from llm_gent.bus.protocol import AskProgress, AskResponse

        mock_channel = MagicMock()
        mock_channel.stream.return_value = iter(
            [
                AskProgress(id="x", name="model_call", data={"iteration": 1}),
                AskResponse(id="x", response="hello", session="s-1"),
            ]
        )
        hub._channels["agent-1"] = mock_channel

        items = list(hub.ask_stream("agent-1", "question", timeout=5.0))

        assert items == [AskStep("model_call", {"iteration": 1}), Answer("hello", "s-1")]
        assert mock_channel.stream.call_args[0][0].stream is True
        assert mock_channel.stream.call_args[1] == {"timeout": 5.0}

    def test_ask_stream_failure_raises_after_the_steps(self, hub):
        from llm_gent.bus.protocol import AskProgress, AskResponse

        mock_channel = MagicMock()
        mock_channel.stream.return_value = iter(
            [
                AskProgress(id="x", name="model_call"),
                AskResponse(id="x", success=False, error="oops"),
            ]
        )
        hub._channels["agent-1"] = mock_channel
        stream = hub.ask_stream("agent-1", "question")

        assert next(stream) == AskStep("model_call")
        with pytest.raises(RuntimeError, match="ask failed: oops"):
            next(stream)

    def test_ask_unknown_agent_raises(self, hub):
        """Ask raises KeyError for unknown agent."""
        with pytest.raises(KeyError, match="No channel"):
            hub.ask("ghost", "question")

    def test_feedback_uses_channel(self, hub):
        """Feedback submits request through channel."""
        mock_channel = MagicMock()
        hub._channels["agent-1"] = mock_channel

        hub.feedback("agent-1", "good job")
        mock_channel.submit.assert_called_once()

    def test_ask_failure_raises_runtime_error(self, hub):
        """Ask raises RuntimeError when agent returns failure response."""
        mock_channel = MagicMock()
        mock_channel.submit.return_value = AskResponse(id="x", success=False, error="oops")
        hub._channels["agent-1"] = mock_channel

        with pytest.raises(RuntimeError, match="ask failed: oops"):
            hub.ask("agent-1", "question")

    def test_ask_answered_with_another_response_raises(self, hub):
        """A runner that does not know the ask answers with a plain Response: its error is raised."""
        mock_channel = MagicMock()
        mock_channel.submit.return_value = Response(
            id="x", success=False, error="unknown request type"
        )
        hub._channels["agent-1"] = mock_channel

        with pytest.raises(RuntimeError, match="unknown request type"):
            hub.ask("agent-1", "question")

    def test_feedback_failure_raises_runtime_error(self, hub):
        """Feedback raises RuntimeError when agent returns failure."""
        mock_channel = MagicMock()
        resp = MagicMock()
        resp.success = False
        resp.error = "bad feedback"
        mock_channel.submit.return_value = resp
        hub._channels["agent-1"] = mock_channel

        with pytest.raises(RuntimeError, match="feedback failed"):
            hub.feedback("agent-1", "msg")

    def test_feedback_unknown_agent_raises(self, hub):
        """Feedback raises KeyError for unknown agent."""
        with pytest.raises(KeyError, match="No channel"):
            hub.feedback("ghost", "msg")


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


class TestHubStart:
    """Tests for Hub.start()."""

    def test_start_configures_bus(self, hub):
        """start() starts the services and bus, wires up handlers, starts the heartbeats."""
        with patch("llm_gent.hub.hub.Services") as services_cls:
            hub.start()

        hub._runtime.start.assert_called_once_with()
        services_cls.start.assert_called_once_with(
            hub._runtime, ServicesConfig(target=Target.LOCAL)
        )
        services = services_cls.start.return_value
        assert hub._services is services
        hub._bus.start.assert_called_once()
        hub._bus.on_request.assert_called_once()
        hub._bus.set_route_validator.assert_called_once()
        hub._bus.register_async_request.assert_called_once_with("relay_request")
        hub._bus.subscribe.assert_called_once_with("heartbeat", hub._handle_heartbeat_response)
        services.spawn.assert_called_once()

    def test_heartbeat_is_a_service_on_the_bus_at_the_configured_interval(self, hub):
        """The heartbeat runs as a HeartbeatService on the hub's Services."""
        hub._config.health_check_interval = 7.0
        with patch("llm_gent.hub.hub.Services") as services_cls:
            hub.start()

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

        hub._injected.add("bad-agent")
        hub._services.remove.side_effect = remove
        hub.registry.register("bad-agent")

        hub.stop()

        # Should still have called bus.stop despite the error
        hub._bus.stop.assert_called_once()
        # Warning logged for the failing agent
        lg.warning.assert_called()


class TestBroadcastErrorPaths:
    """Tests for _broadcast_shutdown and _broadcast_membership error paths."""

    def test_broadcast_shutdown_catches_bus_error(self, hub, lg):
        """_broadcast_shutdown logs warning when bus.broadcast raises."""
        hub._bus.broadcast.side_effect = RuntimeError("bus down")
        hub._broadcast_shutdown("reason")

        lg.warning.assert_called()
        assert "failed to broadcast shutdown notice" in lg.warning.call_args[0][0]

    def test_broadcast_membership_catches_bus_error(self, hub, lg):
        """_broadcast_membership logs warning when bus.broadcast raises."""
        hub._bus.broadcast.side_effect = RuntimeError("bus down")
        notice = AgentJoined(agent_id="x", agent_type="external", capabilities=[])
        hub._broadcast_membership(notice)

        lg.warning.assert_called()
        assert "failed to broadcast membership notice" in lg.warning.call_args[0][0]


class TestHubRelay:
    """Tests for _handle_relay and _relay_error."""

    def test_relay_target_not_found(self, hub):
        """Relay returns error when target agent has no channel."""
        req = RelayRequest(
            from_agent="a", to_agent="missing", inner_type="ask_request", inner_payload={}
        )
        resp = hub._handle_relay(req)

        assert resp.success is False
        assert "not found" in resp.error

    def test_relay_unknown_inner_type(self, hub):
        """Relay returns error for unknown inner message type."""
        hub._channels["target"] = MagicMock()
        req = RelayRequest(
            from_agent="a", to_agent="target", inner_type="nonexistent_type", inner_payload={}
        )
        resp = hub._handle_relay(req)

        assert resp.success is False
        assert "Unknown inner message type" in resp.error

    def test_relay_success(self, hub):
        """Relay forwards inner message to target channel and returns response."""
        mock_channel = MagicMock()
        inner_resp = MagicMock()
        inner_resp.message_type = "ask_response"
        inner_resp.model_dump.return_value = {"response": "hi"}
        mock_channel.submit.return_value = inner_resp
        hub._channels["target"] = mock_channel

        req = RelayRequest(
            from_agent="sender",
            to_agent="target",
            inner_type="ask_request",
            inner_payload={"question": "hello"},
        )
        resp = hub._handle_relay(req)

        assert resp.success is True
        assert resp.from_agent == "target"
        assert resp.inner_type == "ask_response"
        assert resp.inner_payload == {"response": "hi"}

    def test_relay_submit_exception(self, hub):
        """Relay catches exception from channel.submit and returns error."""
        mock_channel = MagicMock()
        mock_channel.submit.side_effect = TimeoutError("timed out")
        hub._channels["target"] = mock_channel

        req = RelayRequest(
            from_agent="sender",
            to_agent="target",
            inner_type="ask_request",
            inner_payload={"question": "hello"},
        )
        resp = hub._handle_relay(req)

        assert resp.success is False
        assert "timed out" in resp.error

    def test_relay_dispatched_from_bus_request(self, hub):
        """RelayRequest is dispatched through _handle_bus_request."""
        hub._channels["target"] = MagicMock()
        hub._channels["target"].submit.return_value = MagicMock(
            message_type="ask_response",
            model_dump=MagicMock(return_value={}),
        )
        req = RelayRequest(
            from_agent="a", to_agent="target", inner_type="ask_request", inner_payload={}
        )
        resp = hub._handle_bus_request(req, "sender-id")
        assert isinstance(resp, RelayResponse)

    def test_relay_error_creates_error_response(self, hub):
        """_relay_error creates a RelayResponse with failure fields."""
        req = RelayRequest(from_agent="a", to_agent="b", inner_type="ask_request", inner_payload={})
        resp = hub._relay_error(req, "some error")

        assert resp.success is False
        assert resp.error == "some error"
        assert resp.from_agent == "b"
        assert resp.inner_type == "error"


class TestHeartbeatResponseOldProtocol:
    """Tests for heartbeat response handler edge cases."""

    def test_heartbeat_request_on_pubsub_logs_warning(self, hub, lg):
        """HeartbeatRequest on pub/sub logs old protocol warning."""
        req = HeartbeatRequest(agent_id="old-agent")
        hub._handle_heartbeat_response(req)

        lg.warning.assert_called()
        msg = lg.warning.call_args[0][0]
        assert "old protocol" in msg


class TestHubStartAgent:
    """Tests for start_agent lifecycle."""

    def test_start_agent_registers_and_starts(self, hub):
        """start_agent registers agent, creates channel, spawns its service."""
        from appinfra import DotDict

        with (
            patch.object(hub, "_create_channel") as mock_ch,
            patch.object(hub, "_spawn_service") as mock_spawn,
        ):
            entry = hub.start_agent("test-agent", DotDict({}))

            assert entry is not None
            assert entry.agent_type == AgentType.INJECTED
            mock_ch.assert_called_once_with("test-agent")
            mock_spawn.assert_called_once()
            assert hub._injected == {"test-agent"}

    def test_a_stopped_agent_is_no_longer_injected(self, hub):
        """The hub records injected agents by name; stop_agent takes the name out."""
        from appinfra import DotDict

        with patch.object(hub, "_create_channel"), patch.object(hub, "_spawn_service"):
            hub.start_agent("test-agent", DotDict({}))

        hub.stop_agent("test-agent")

        assert hub._injected == set()
        hub._services.remove.assert_called_once_with("test-agent", timeout=7.0)

    def test_a_name_already_injected_is_refused_and_its_agent_kept(self, hub):
        """A second start must not overwrite or clean up the running agent's state."""
        from appinfra import DotDict

        with patch.object(hub, "_create_channel"), patch.object(hub, "_spawn_service"):
            entry = hub.start_agent("test-agent", DotDict({}))
        channel = hub._channels["test-agent"] = MagicMock()

        with (
            patch.object(hub, "_create_channel") as create,
            patch.object(hub, "_spawn_service") as spawn,
            pytest.raises(ValueError, match="test-agent is taken"),
        ):
            hub.start_agent("test-agent", DotDict({}))

        create.assert_not_called()
        spawn.assert_not_called()
        assert hub.registry.get("test-agent") is entry
        assert hub._channels["test-agent"] is channel
        assert hub._injected == {"test-agent"}

    def test_the_heartbeats_name_is_refused_before_anything_is_made(self, hub):
        from appinfra import DotDict

        with (
            patch.object(hub, "_create_channel") as create,
            patch.object(hub, "_spawn_service") as spawn,
            pytest.raises(ValueError, match="hub-heartbeat is taken"),
        ):
            hub.start_agent(HeartbeatService.NAME, DotDict({}))

        create.assert_not_called()
        spawn.assert_not_called()
        assert hub.registry.get(HeartbeatService.NAME) is None

    def test_a_connected_external_agents_name_is_refused_and_its_entry_kept(self, hub):
        """The entry stays the external agent's: not overwritten, not unregistered."""
        from appinfra import DotDict

        hub.registry.register("ext", capabilities=["search"])

        with (
            patch.object(hub, "_create_channel") as create,
            patch.object(hub, "_spawn_service") as spawn,
            pytest.raises(ValueError, match="ext is taken"),
        ):
            hub.start_agent("ext", DotDict({}))

        create.assert_not_called()
        spawn.assert_not_called()
        entry = hub.registry.get("ext")
        assert entry.agent_type == AgentType.EXTERNAL
        assert entry.capabilities == ["search"]

    def test_start_agent_cleanup_on_runner_failure(self, hub):
        """start_agent cleans up when its service does not start."""
        from appinfra import DotDict

        with (
            patch.object(hub, "_create_channel"),
            patch.object(hub, "_spawn_service", side_effect=RuntimeError("no runner")),
            patch.object(hub, "_cleanup_agent_resources") as mock_cleanup,
        ):
            with pytest.raises(RuntimeError, match="no runner"):
                hub.start_agent("bad-agent", DotDict({}))

            mock_cleanup.assert_called_once_with("bad-agent")
            # Agent should be unregistered after failure
            assert hub.registry.get("bad-agent") is None
            assert hub._injected == set()

    def test_start_agent_cleanup_on_channel_failure(self, hub):
        """start_agent cleans up on channel creation failure."""
        from appinfra import DotDict

        with (
            patch.object(hub, "_create_channel", side_effect=RuntimeError("zmq fail")),
            patch.object(hub, "_cleanup_agent_resources") as mock_cleanup,
        ):
            with pytest.raises(RuntimeError, match="zmq fail"):
                hub.start_agent("bad-agent", DotDict({}))

            mock_cleanup.assert_called_once_with("bad-agent")
            assert hub.registry.get("bad-agent") is None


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

        task = hub._spawn_service("agent-1", DotDict(config), None, None)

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

        hub = Hub(lg, HubConfig(max_restarts=2, restart_window=60.0), bus_config=WorkerBusConfig())
        hub._services = MagicMock()

        hub._spawn_service("agent-1", DotDict({}), None, None)

        policy = hub._services.spawn.call_args.kwargs["restart"]
        assert policy == RestartPolicy(on="failure", max_restarts=2, window=60.0)

    def test_each_run_gets_a_service_of_its_own(self, hub):
        """The hub spawns a factory, so a restart runs a fresh AgentService."""
        from appinfra import DotDict

        hub._spawn_service("agent-1", DotDict({}), None, None)
        make = hub._services.spawn.call_args.args[0]

        with patch("llm_gent.hub.hub.AgentService") as mock_svc:
            mock_svc.side_effect = lambda **_kwargs: MagicMock()
            first, second = make(), make()

        assert first is not second
        assert mock_svc.call_args.kwargs["agent_name"] == "agent-1"

    def test_a_service_that_does_not_start_leaves_the_services(self, hub):
        """A failed start removes the spawned service, then raises how it failed."""
        from appinfra import DotDict

        task = hub._services.spawn.return_value
        task.wait_ready.side_effect = RuntimeError("setup failed")
        with pytest.raises(RuntimeError, match="setup"):
            hub._spawn_service("agent-1", DotDict({}), None, None)

        hub._services.remove.assert_called_once_with(task.name, timeout=7.0)

    def test_before_start_there_is_nothing_to_spawn_on(self, hub):
        from appinfra import DotDict

        hub._services = None
        with pytest.raises(RuntimeError, match="not started"):
            hub._spawn_service("agent-1", DotDict({}), None, None)


class TestHubCreateChannel:
    """Tests for _create_channel."""

    def test_create_channel_stores_channel(self, hub):
        """_create_channel creates the agent's transport and stores its correlator."""
        mock_transport = MagicMock()
        hub._bus.create_agent_transport.return_value = mock_transport

        hub._create_channel("agent-1")

        hub._bus.create_agent_transport.assert_called_once_with("agent-1")
        assert hub._channels["agent-1"] is mock_transport.correlator


class TestHubStopAgent:
    """Tests for stop_agent."""

    def test_stop_agent_with_runner(self, hub):
        """stop_agent stops its service, cleans up, unregisters, broadcasts."""
        hub.registry.register("agent-1")
        hub._injected.add("agent-1")
        hub._channels["agent-1"] = MagicMock()
        hub._bus.broadcast.reset_mock()

        hub.stop_agent("agent-1")

        hub._services.remove.assert_called_once_with("agent-1", timeout=7.0)
        hub._services.remove.return_value.join.assert_called_once()
        assert "agent-1" not in hub._injected
        assert "agent-1" not in hub._channels
        assert hub.registry.get("agent-1") is None
        # AgentLeft broadcast
        left_calls = [
            c for c in hub._bus.broadcast.call_args_list if isinstance(c[0][0], AgentLeft)
        ]
        assert len(left_calls) == 1
        assert left_calls[0][0][0].reason == "shutdown"

    def test_stop_agent_without_runner(self, hub):
        """stop_agent works even if no runner exists for the agent."""
        hub.registry.register("agent-1")
        hub._bus.broadcast.reset_mock()

        hub.stop_agent("agent-1")

        assert hub.registry.get("agent-1") is None

    def test_stop_agent_cleanup_on_runner_error(self, hub):
        """stop_agent cleans up even if stopping its service raises."""
        hub.registry.register("agent-1")
        hub._services.remove.side_effect = RuntimeError("stop failed")
        hub._injected.add("agent-1")
        hub._bus.broadcast.reset_mock()

        with pytest.raises(RuntimeError, match="stop failed"):
            hub.stop_agent("agent-1")

        # Cleanup still happens despite error (finally block)
        assert "agent-1" not in hub._injected
        assert hub.registry.get("agent-1") is None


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

    def test_get_insights_unknown_agent(self, hub):
        """get_insights returns empty list for unknown agent."""
        insights = hub.get_insights("ghost")
        assert insights == []


class TestRequireChannel:
    """Tests for _require_channel."""

    def test_require_channel_found(self, hub):
        """_require_channel returns channel when it exists."""
        mock_channel = MagicMock()
        hub._channels["agent-1"] = mock_channel
        assert hub._require_channel("agent-1") is mock_channel

    def test_require_channel_not_found(self, hub):
        """_require_channel raises KeyError when channel missing."""
        with pytest.raises(KeyError, match="No channel"):
            hub._require_channel("ghost")
