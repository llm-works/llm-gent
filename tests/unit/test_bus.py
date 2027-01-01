# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for the bus module: protocol, discovery and registry (unit tests only)."""

import asyncio
import math
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from appinfra.runtime import Chan, StopSignal
from fastapi import FastAPI

from llm_gent.bus.client import HUB, Client
from llm_gent.bus.protocol import (
    MESSAGE_REGISTRY,
    VERSION,
    AgentBusy,
    AgentStats,
    Envelope,
    ErrorReport,
    ErrorRequest,
    HeartbeatRequest,
    RegisterRequest,
    RegisterResponse,
    Response,
    UnregisterRequest,
)
from llm_gent.bus.registry import (
    AgentHealth,
    AgentInfo,
    AgentRegistry,
    AgentType,
)
from llm_gent.bus.transport import CoordinatorBusConfig, WorkerBusConfig, ZMQWorkerBus
from llm_gent.server.management import create_bus_routes


pytestmark = pytest.mark.unit


# =============================================================================
# Protocol tests
# =============================================================================


class TestEnvelope:
    """Tests for Envelope serialization and deserialization."""

    def test_roundtrip_bytes(self):
        """Envelope serializes to bytes and back."""
        env = Envelope(msg_type="test", payload={"key": "value"})
        data = env.to_bytes()
        restored = Envelope.from_bytes(data)

        assert restored.msg_type == "test"
        assert restored.payload == {"key": "value"}
        assert restored.version == VERSION

    def test_source_and_target(self):
        """Envelope preserves source and target fields."""
        env = Envelope(
            msg_type="test",
            source="agent-a",
            target="agent-b",
            payload={},
        )
        restored = Envelope.from_bytes(env.to_bytes())

        assert restored.source == "agent-a"
        assert restored.target == "agent-b"

    def test_a_limit_may_be_infinite(self):
        """A mailbox's config allows it, and the program that asks has to hear of it."""
        busy = AgentBusy(id="1", backoff_base=0.1, backoff_max=math.inf)

        restored = Envelope.from_bytes(busy.to_envelope().to_bytes())

        assert restored.unwrap(MESSAGE_REGISTRY) == busy

    def test_unwrap_known_type(self):
        """Unwrap deserializes payload into correct message class."""
        req = RegisterRequest(agent_id="test-agent", capabilities=["fetch"])
        env = req.to_envelope()
        msg = env.unwrap(MESSAGE_REGISTRY)

        assert isinstance(msg, RegisterRequest)
        assert msg.agent_id == "test-agent"
        assert msg.capabilities == ["fetch"]

    def test_unwrap_unknown_type_raises(self):
        """Unwrap raises ValueError for unknown message type."""
        env = Envelope(msg_type="nonexistent", payload={})

        with pytest.raises(ValueError, match="unknown message type"):
            env.unwrap(MESSAGE_REGISTRY)

    def test_unwrap_of_another_version_raises(self):
        """Also of a type that is known: it may mean something else there."""
        env = RegisterRequest(agent_id="a").to_envelope()
        env.version = VERSION + 1

        with pytest.raises(ValueError, match=f"version {VERSION + 1} .* not {VERSION}"):
            env.unwrap(MESSAGE_REGISTRY)


class TestMessages:
    """Tests for the protocol's messages."""

    def test_request_has_id(self):
        """Requests get auto-generated IDs."""
        req = RegisterRequest(agent_id="test")
        assert req.id
        assert len(req.id) == 12

    def test_request_ids_unique(self):
        """Each request gets a unique ID."""
        ids = {RegisterRequest(agent_id="test").id for _ in range(100)}
        assert len(ids) == 100

    def test_register_request_roundtrip(self):
        """RegisterRequest survives envelope roundtrip."""
        req = RegisterRequest(
            agent_id="worker-1",
            capabilities=["search", "fetch"],
            metadata={"version": "1.0"},
            health_url="http://localhost:8080/health",
        )
        env = req.to_envelope()
        restored = env.unwrap(MESSAGE_REGISTRY)

        assert isinstance(restored, RegisterRequest)
        assert restored.agent_id == "worker-1"
        assert restored.capabilities == ["search", "fetch"]
        assert restored.metadata == {"version": "1.0"}
        assert restored.health_url == "http://localhost:8080/health"
        assert restored.id == req.id

    def test_heartbeat_request_with_stats(self):
        """HeartbeatRequest carries agent statistics."""
        stats = AgentStats(ticks=42, errors=1, llm_tokens_used=1500)
        req = HeartbeatRequest(agent_id="worker-1", stats=stats)
        env = req.to_envelope()
        restored = env.unwrap(MESSAGE_REGISTRY)

        assert isinstance(restored, HeartbeatRequest)
        assert restored.stats.ticks == 42
        assert restored.stats.errors == 1
        assert restored.stats.llm_tokens_used == 1500

    def test_error_request_roundtrip(self):
        """ErrorRequest with ErrorReport survives roundtrip."""
        error = ErrorReport(
            severity="critical",
            source="llm_client",
            message="rate limited",
            details={"retry_after": 60},
        )
        req = ErrorRequest(
            agent_id="worker-1",
            error=error,
            escalation_reason="severity",
        )
        env = req.to_envelope()
        restored = env.unwrap(MESSAGE_REGISTRY)

        assert isinstance(restored, ErrorRequest)
        assert restored.error.severity == "critical"
        assert restored.error.details == {"retry_after": 60}

    def test_response_success(self):
        """Response defaults to success=True."""
        resp = RegisterResponse(id="abc", agent_id="worker-1")
        assert resp.success is True
        assert resp.error is None

    def test_response_error(self):
        """Response can carry error information."""
        resp = Response(id="abc", success=False, error="connection refused")
        assert resp.success is False
        assert resp.error == "connection refused"

    def test_message_type_preserved_in_envelope(self):
        """Each message class sets correct message_type in envelope."""
        cases = [
            (RegisterRequest(agent_id="x"), "register_request"),
            (HeartbeatRequest(agent_id="x"), "heartbeat_request"),
            (UnregisterRequest(agent_id="x"), "unregister_request"),
            (ErrorRequest(agent_id="x", error=ErrorReport()), "error_request"),
        ]
        for msg, expected_type in cases:
            env = msg.to_envelope()
            assert env.msg_type == expected_type

    def test_all_registry_types_listed(self):
        """All v1 message types are in the registry."""
        expected = {
            "register_request",
            "register_response",
            "heartbeat_request",
            "heartbeat_response",
            "unregister_request",
            "unregister_response",
            "error_request",
            "error_response",
            "ask_request",
            "ask_progress",
            "ask_response",
            "feedback_request",
            "feedback_response",
            "http_request",
            "http_response",
            "shutdown_request",
            "shutdown_response",
            "shutdown_notice",
            "agent_joined",
            "agent_left",
            "request_received",
            "agent_busy",
            "request_abandoned",
            "response",
        }
        assert set(MESSAGE_REGISTRY.keys()) == expected

    def test_message_tier_classification(self):
        """Message tiers are correctly assigned per FIX-style classification."""
        from llm_gent.bus.protocol import (
            AgentJoined,
            AgentLeft,
            AskRequest,
            FeedbackResponse,
            HeartbeatRequest,
            MessageTier,
            ShutdownNotice,
            ShutdownRequest,
        )

        # System tier: infrastructure messages
        assert HeartbeatRequest.tier == MessageTier.SYSTEM
        assert ShutdownNotice.tier == MessageTier.SYSTEM
        assert ShutdownRequest.tier == MessageTier.SYSTEM
        assert AgentJoined.tier == MessageTier.SYSTEM
        assert AgentLeft.tier == MessageTier.SYSTEM

        # Application tier: business messages
        assert AskRequest.tier == MessageTier.APPLICATION
        assert FeedbackResponse.tier == MessageTier.APPLICATION

    def test_envelope_carries_tier(self):
        """Envelope includes tier from the message class."""
        from llm_gent.bus.protocol import AskRequest, MessageTier

        class Vote(AskRequest):
            tier = MessageTier.CUSTOM

        # System tier (default from Message base)
        env = HeartbeatRequest(agent_id="x").to_envelope()
        assert env.tier == "system"

        # Application tier
        env = AskRequest(question="hi").to_envelope()
        assert env.tier == "application"

        # Custom tier
        env = Vote(question="yes?").to_envelope()
        assert env.tier == "custom"


# =============================================================================
# Client tests
# =============================================================================


class TestClientRegisters:
    """An agent registers with join(), under its client's name; nothing else is sent."""

    @pytest.mark.parametrize("request_type", [RegisterRequest, UnregisterRequest])
    def test_a_registration_that_is_no_join_is_refused(self, request_type):
        """The hub would take it, and the bus not know of it."""
        bus = MagicMock()

        with pytest.raises(ValueError, match=r"registers with join\(\)"):
            Client("a", bus, Chan(None)).submit(HUB, request_type(agent_id="a"), 0.01)

        assert bus.mock_calls == []

    def test_a_registration_under_another_name_is_refused(self):
        bus, request = MagicMock(), RegisterRequest(agent_id="y")

        with pytest.raises(ValueError, match="client of x cannot register y"):
            Client("x", bus, Chan(None)).join(request, MagicMock(), Chan(None), 0.01, StopSignal())

        assert bus.mock_calls == []


# =============================================================================
# Bus discovery tests
# =============================================================================


class TestDiscover:
    """ZMQWorkerBus.discover() asks the hub's HTTP API for the bus config."""

    @pytest.fixture
    def urlopen(self):
        """The HTTP request, patched; ``body`` is what the hub answers."""
        with patch("urllib.request.urlopen") as urlopen:
            urlopen.body = urlopen.return_value.__enter__.return_value.read
            yield urlopen

    @pytest.mark.parametrize("url", ["http://hub:8080", "http://hub:8080/"])
    def test_the_bus_gets_the_hubs_config(self, urlopen, url):
        """Fields it does not know are left out."""
        urlopen.body.return_value = (
            b'{"coordinator_host": "10.0.1.5", "router_port": 1, "lost_after": 2.0,'
            b' "unknown_field": "ignored"}'
        )

        bus = ZMQWorkerBus.discover(MagicMock(), url)

        urlopen.assert_called_once_with("http://hub:8080/bus/config", timeout=5)
        assert bus._config == WorkerBusConfig("10.0.1.5", 1, 2.0)

    def test_a_hub_that_names_no_host_is_the_one_asked(self, urlopen):
        urlopen.body.return_value = b'{"router_port": 1, "lost_after": 2.0}'

        bus = ZMQWorkerBus.discover(MagicMock(), "http://10.0.1.5:8080")

        assert bus._config == WorkerBusConfig("10.0.1.5", 1, 2.0)

    def test_an_unreachable_hub_is_a_connection_error(self, urlopen):
        urlopen.side_effect = OSError("refused")

        with pytest.raises(ConnectionError, match="failed to fetch bus config"):
            ZMQWorkerBus.discover(MagicMock(), "http://hub")

    def test_an_answer_that_is_no_object_is_a_connection_error(self, urlopen):
        urlopen.body.return_value = b'"just a string"'

        with pytest.raises(ConnectionError, match="expected object, got str"):
            ZMQWorkerBus.discover(MagicMock(), "http://hub")

    @staticmethod
    def _served(config: dict[str, Any]) -> bytes:
        """What the hub's HTTP API answers for ``config``."""
        app = FastAPI()
        app.include_router(create_bus_routes(config))

        async def get() -> bytes:
            transport = httpx.ASGITransport(app)
            async with httpx.AsyncClient(transport=transport, base_url="http://hub") as client:
                return (await client.get("/bus/config")).content

        return asyncio.run(get())

    def test_the_programs_of_a_hub_without_a_limit_have_none(self, urlopen):
        """It arrives as null: JSON has no infinity."""
        urlopen.body.return_value = self._served({"router_port": 1, "lost_after": math.inf})

        bus = ZMQWorkerBus.discover(MagicMock(), "http://hub")

        assert bus._config == WorkerBusConfig("hub", 1, math.inf)

    @pytest.mark.parametrize("lost_after", ["0", "-1", '"soon"'])
    def test_an_answer_with_no_valid_limit_is_a_connection_error(self, urlopen, lost_after):
        urlopen.body.return_value = f'{{"router_port": 1, "lost_after": {lost_after}}}'.encode()

        with pytest.raises(ConnectionError, match="lost_after must be over 0"):
            ZMQWorkerBus.discover(MagicMock(), "http://hub")


@pytest.mark.parametrize("config", [CoordinatorBusConfig, WorkerBusConfig])
@pytest.mark.parametrize("lost_after", [0, -1.0, math.nan, None])
def test_a_bus_config_takes_no_limit_that_is_not_over_0(config, lost_after):
    with pytest.raises(ValueError, match="lost_after must be over 0"):
        config(lost_after=lost_after)


# =============================================================================
# Registry tests
# =============================================================================


class TestAgentInfo:
    """Tests for AgentInfo health calculations."""

    def test_newly_created_is_alive(self):
        """Freshly created AgentInfo is alive."""
        info = AgentInfo(id="test", agent_type=AgentType.EXTERNAL)
        assert info.is_alive()
        assert info.health == AgentHealth.HEALTHY

    def test_stale_agent_is_unhealthy(self):
        """Agent with old heartbeat is unhealthy."""
        from datetime import UTC, datetime, timedelta

        info = AgentInfo(id="test", agent_type=AgentType.EXTERNAL)
        info.last_heartbeat = datetime.now(UTC) - timedelta(seconds=100)
        assert not info.is_alive()
        assert info.health == AgentHealth.UNHEALTHY

    def test_very_stale_agent_is_dead(self):
        """Agent with very old heartbeat is dead."""
        from datetime import UTC, datetime, timedelta

        info = AgentInfo(id="test", agent_type=AgentType.EXTERNAL)
        info.last_heartbeat = datetime.now(UTC) - timedelta(seconds=200)
        assert info.health == AgentHealth.DEAD


class TestAgentRegistry:
    """Tests for AgentRegistry operations."""

    @pytest.fixture
    def registry(self):
        """Create an empty registry."""
        return AgentRegistry(dead_timeout=90.0)

    def test_register_and_get(self, registry):
        """Register an agent and retrieve it."""
        info = registry.register("agent-1", AgentType.INJECTED, capabilities=["fetch"])

        assert info.id == "agent-1"
        assert info.agent_type == AgentType.INJECTED
        assert info.capabilities == ["fetch"]
        assert registry.count == 1

        retrieved = registry.get("agent-1")
        assert retrieved is not None
        assert retrieved.id == "agent-1"

    def test_register_preserves_restart_count(self, registry):
        """Re-registering preserves restart count from previous entry."""
        registry.register("agent-1")
        registry.increment_restart("agent-1")
        registry.increment_restart("agent-1")

        registry.register("agent-1")
        info = registry.get("agent-1")
        assert info is not None
        assert info.restart_count == 2

    def test_unregister(self, registry):
        """Unregister removes agent from registry."""
        registry.register("agent-1")
        assert registry.unregister("agent-1") is True
        assert registry.get("agent-1") is None
        assert registry.count == 0

    def test_unregister_nonexistent(self, registry):
        """Unregistering unknown agent returns False."""
        assert registry.unregister("ghost") is False

    def test_heartbeat_updates_timestamp(self, registry):
        """Heartbeat moves last_heartbeat to now."""
        from datetime import timedelta

        registry.register("agent-1")
        # Mutate internal state directly (get() returns a copy).
        stale = registry._agents["agent-1"].last_heartbeat - timedelta(seconds=60)
        registry._agents["agent-1"].last_heartbeat = stale

        registry.heartbeat("agent-1")

        info_after = registry.get("agent-1")
        assert info_after is not None
        assert info_after.last_heartbeat > stale

    def test_heartbeat_updates_stats(self, registry):
        """Heartbeat can update agent stats."""
        registry.register("agent-1")
        stats = AgentStats(ticks=10, errors=1)
        registry.heartbeat("agent-1", stats)

        info = registry.get("agent-1")
        assert info is not None
        assert info.stats.ticks == 10
        assert info.stats.errors == 1

    def test_heartbeat_unknown_agent(self, registry):
        """Heartbeat for unknown agent returns False."""
        assert registry.heartbeat("ghost") is False

    def test_list_agents(self, registry):
        """List returns all registered agents."""
        registry.register("a")
        registry.register("b")
        registry.register("c")

        agents = registry.list_agents()
        assert len(agents) == 3
        ids = {a.id for a in agents}
        assert ids == {"a", "b", "c"}

    def test_get_healthy_and_dead(self, registry):
        """Healthy/dead filtering works correctly."""
        from datetime import UTC, datetime, timedelta

        registry.register("alive")
        registry.register("dead")

        # Mutate internal state directly (get() returns a copy).
        registry._agents["dead"].last_heartbeat = datetime.now(UTC) - timedelta(seconds=200)

        healthy = registry.get_healthy()
        dead = registry.get_dead()
        assert len(healthy) == 1
        assert healthy[0].id == "alive"
        assert len(dead) == 1
        assert dead[0].id == "dead"

    def test_cleanup_dead(self, registry):
        """Cleanup removes dead agents and returns their IDs."""
        from datetime import UTC, datetime, timedelta

        registry.register("alive")
        registry.register("dead-1")
        registry.register("dead-2")

        # Mutate internal state directly (get() returns a copy).
        for agent_id in ("dead-1", "dead-2"):
            registry._agents[agent_id].last_heartbeat = datetime.now(UTC) - timedelta(seconds=200)

        removed = registry.cleanup_dead()
        assert set(removed) == {"dead-1", "dead-2"}
        assert registry.count == 1

    def test_increment_restart(self, registry):
        """Restart count increments correctly."""
        registry.register("agent-1")
        assert registry.increment_restart("agent-1") == 1
        assert registry.increment_restart("agent-1") == 2
        assert registry.increment_restart("agent-1") == 3

    def test_increment_restart_unknown(self, registry):
        """Restart increment for unknown agent returns 0."""
        assert registry.increment_restart("ghost") == 0

    def test_healthy_count(self, registry):
        """Healthy count reflects current state."""
        from datetime import UTC, datetime, timedelta

        registry.register("a")
        registry.register("b")
        registry.register("c")

        # Mutate internal state directly (get() returns a copy).
        registry._agents["c"].last_heartbeat = datetime.now(UTC) - timedelta(seconds=200)

        assert registry.healthy_count == 2

    @pytest.mark.integration
    def test_thread_safety(self, registry):
        """Concurrent operations don't corrupt state."""
        errors: list[Exception] = []

        def register_many(prefix: str, count: int) -> None:
            try:
                for i in range(count):
                    registry.register(f"{prefix}-{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=register_many, args=(f"t{t}", 50)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        assert registry.count == 200
