# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Swarm hub coordinator.

The Hub is the single coordinator for a swarm. It owns:
- ZMQ bus (coordinator sockets)
- Unified agent registry (membership, health, config, state)
- appinfra Services on a runtime of its own (injected agents as services, with restart policies)
- a ZMQ transport per agent, whose Correlator carries controller-to-agent request/reply

All agent operations go through the Hub: start, stop, ask, feedback.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from appinfra import DotDict
from appinfra.runtime import Correlator, Runtime, Target
from appinfra.service import Config as ServicesConfig
from appinfra.service import RestartPolicy, Services, ServiceTask

from ..bus.protocol import (
    AgentJoined,
    AgentLeft,
    AskProgress,
    AskRequest,
    ErrorRequest,
    ErrorResponse,
    FeedbackRequest,
    HeartbeatRequest,
    HeartbeatResponse,
    Message,
    RegisterRequest,
    RegisterResponse,
    RelayRequest,
    RelayResponse,
    Request,
    Response,
    ShutdownNotice,
    UnregisterRequest,
    UnregisterResponse,
)
from ..bus.transport import CoordinatorBusConfig, ZMQCoordinatorBus
from ..core.agent.chat import AskStep
from ..runtime.handler import Answer, answer
from ..runtime.service import AgentService, spawn_agent, stop_agent, target_of
from .heartbeat import HeartbeatService
from .registry import AgentEntry, AgentType, Registry


if TYPE_CHECKING:
    from appinfra.log import Logger

    from ..bus.transport import WorkerBusConfig


@dataclass
class HubConfig:
    """Configuration for the swarm hub."""

    bus: CoordinatorBusConfig = field(default_factory=CoordinatorBusConfig)
    dead_timeout: float = 90.0
    health_check_interval: float = 30.0
    max_restarts: int = 3
    restart_window: float = 300.0
    shutdown_grace_secs: float = 5.0
    # Seconds an agent has to end after its stop; then its process is killed, a thread left running
    stop_timeout: float = 30.0


class Hub:
    """Swarm hub coordinator.

    Single entry point for all agent operations: registration, lifecycle,
    communication, and monitoring.

    Usage::

        hub = Hub(lg, config, bus_config)
        hub.start()
        hub.start_agent("my-agent", agent_config, llm_config)
        answer = hub.ask("my-agent", "hello")
        hub.ask("my-agent", "and again", session=answer.session)
        hub.stop()
    """

    def __init__(
        self,
        lg: Logger,
        config: HubConfig,
        bus_config: WorkerBusConfig,
        llm_config: Any = None,
        learn_config: Any = None,
        variables: dict[str, str] | None = None,
        factory_module: str = "llm_gent.agents.default",
    ) -> None:
        self._lg = lg
        self._config = config
        self._bus_config = bus_config
        self._llm_config = llm_config
        self._learn_config = learn_config
        self._variables = variables or {}
        self._factory_module = factory_module

        self._bus = ZMQCoordinatorBus(lg, config.bus)
        self._registry = Registry(dead_timeout=config.dead_timeout)
        self._runtime = Runtime(lg)  # started by start()
        self._services: Services | None = None  # started by start()
        self._injected: set[str] = set()  # names of the agents spawned as services
        self._channels: dict[str, Correlator[Any]] = {}

    @property
    def registry(self) -> Registry:
        return self._registry

    @property
    def bus(self) -> ZMQCoordinatorBus:
        return self._bus

    # =========================================================================
    # Hub lifecycle
    # =========================================================================

    def start(self) -> None:
        """Start the hub: start its services, bind bus, begin accepting connections."""
        self._runtime.start()
        self._services = Services.start(self._runtime, ServicesConfig(target=Target.LOCAL))
        self._bus.start()
        self._bus.on_request(self._handle_bus_request)
        self._bus.set_route_validator(lambda agent_id: self._registry.get(agent_id) is not None)
        self._bus.register_async_request("relay_request")
        self._bus.subscribe("heartbeat", self._handle_heartbeat_response)
        heartbeat = HeartbeatService(self._lg, self._bus, self._config.health_check_interval)
        self._services.spawn(heartbeat)
        self._lg.info("hub started")

    def stop(self, reason: str = "") -> None:
        """Stop all agents and shut down the bus.

        Sequence:
        1. End the heartbeat service (no more challenges).
        2. Broadcast ShutdownNotice so agents can clean up.
        3. Wait the grace period, or until every agent has unregistered.
        4. Stop the injected agents, all at once, and clean up after each.
        5. Tear down bus, then the services' runtime.

        Takes at most the grace period, ``stop_timeout`` and a few seconds;
        up to ``stop_timeout`` more with an agent still starting.
        """
        self._end_heartbeat()
        self._broadcast_shutdown(reason)

        self._await_agents_leaving()

        self._stop_services()
        for name in list(self._injected):
            try:
                self.stop_agent(name)  # its service has ended: cleanup only
            except Exception as e:
                self._lg.warning("error stopping agent", extra={"agent": name, "exception": e})

        self._bus.stop()
        self._services = None
        self._runtime.cancel().join()
        self._lg.info("hub stopped")

    def _stop_services(self) -> None:
        """End the injected agents' services, all at once, then the Services with what is left."""
        if self._services is None:
            return
        timeout = self._config.stop_timeout
        runs = []
        # One by one: a cancel of the Services gives each service only a share of its timeout
        for name in list(self._injected):
            try:
                runs.append(self._services.remove(name, timeout=timeout))
            except Exception as e:
                self._lg.warning("error stopping agent", extra={"agent": name, "exception": e})
        for run in runs:
            if run is not None:
                run.join()
        self._services.cancel(timeout).join()  # an agent still starting, too

    def _await_agents_leaving(self) -> None:
        """Wait out the grace period, or until every agent has unregistered."""
        grace = self._config.shutdown_grace_secs
        if grace <= 0:
            return
        self._lg.info("waiting for agents to shut down", extra={"grace_secs": grace})
        if not self._registry.wait_empty(grace):
            agents = [a.id for a in self._registry.list_agents()]
            self._lg.info("agents still registered after grace", extra={"agents": agents})

    def _end_heartbeat(self) -> None:
        """Remove the heartbeat service and wait until its last round is out."""
        if self._services is None:
            return
        task = self._services.remove(HeartbeatService.NAME)
        if task is not None:
            task.join()

    def _broadcast_shutdown(self, reason: str) -> None:
        """Broadcast shutdown notice to all agents."""
        notice = ShutdownNotice(
            reason=reason,
            grace_period_secs=self._config.shutdown_grace_secs,
        )
        try:
            self._bus.broadcast(notice)
            self._lg.info(
                "shutdown notice broadcast",
                extra={"grace_secs": self._config.shutdown_grace_secs},
            )
        except Exception as e:
            self._lg.warning("failed to broadcast shutdown notice", extra={"exception": e})

    def _broadcast_membership(self, notice: AgentJoined | AgentLeft) -> None:
        """Broadcast agent join/leave notice to all agents."""
        try:
            self._bus.broadcast(notice)
        except Exception as e:
            self._lg.warning(
                "failed to broadcast membership notice",
                extra={"agent_id": notice.agent_id, "exception": e},
            )

    # =========================================================================
    # Agent lifecycle (injected agents)
    # =========================================================================

    def start_agent(
        self,
        name: str,
        config: DotDict,
        llm_config: Any | None = None,
        learn_config: Any | None = None,
    ) -> AgentEntry:
        """Start an injected agent as a service on the hub's runtime.

        Registers the agent, creates its ZMQ transport (whose correlator is
        the agent's channel), and spawns an AgentService with restart policy, returning once it runs.

        Raises:
            ValueError: The name is taken: by a running agent or by the hub.
        """
        if self._name_taken(name):
            raise ValueError(f"agent name {name} is taken")
        config["name"] = name
        entry = self._registry.register(agent_id=name, agent_type=AgentType.INJECTED, config=config)

        self._lg.info("starting agent...", extra={"agent": name})  # names one whose start hangs
        try:
            self._create_channel(name)
            self._spawn_service(name, config, llm_config, learn_config)
        except Exception:
            self._cleanup_agent_resources(name)
            self._registry.unregister(name)
            raise
        self._injected.add(name)

        self._lg.info("agent started", extra={"agent": name})
        return entry

    def _name_taken(self, name: str) -> bool:
        """True if an injected or registered agent, or the hub's heartbeat, holds *name*."""
        return (
            name in self._injected
            or self._registry.get(name) is not None
            or name == HeartbeatService.NAME
        )

    def _create_channel(self, name: str) -> None:
        """Create an agent's ZMQ transport; its correlator is the agent's channel."""
        self._channels[name] = self._bus.create_agent_transport(name).correlator

    def _spawn_service(
        self, name: str, config: DotDict, llm_config: Any | None, learn_config: Any | None
    ) -> ServiceTask:
        """Spawn the agent's AgentService with restart policy; return once it runs.

        Respects the ``execution`` config field: ``"thread"`` runs it on a thread,
        ``"process"`` (default) in a process of its own. Each run, restarts
        included, gets an AgentService of its own.
        """

        def make() -> AgentService:
            return AgentService(
                lg=self._lg,
                agent_name=name,
                config=config,
                llm_config=llm_config or self._llm_config,
                bus_config=self._bus_config,
                learn_config=learn_config or self._learn_config,
                variables=self._variables,
                factory_module=config.get("module", self._factory_module),
            )

        policy = RestartPolicy(
            on="failure",
            max_restarts=self._config.max_restarts,
            window=self._config.restart_window,
        )
        return spawn_agent(
            self._started_services(),
            make,
            target=target_of(config),
            restart=policy,
            stop_timeout=self._config.stop_timeout,
        )

    def _started_services(self) -> Services:
        """The hub's services; RuntimeError before start() or after stop()."""
        if self._services is None:
            raise RuntimeError("hub is not started")
        return self._services

    def stop_agent(self, name: str) -> None:
        """Stop an injected agent.

        Args:
            name: Agent name.
        """
        injected = name in self._injected
        self._injected.discard(name)
        try:
            if injected:
                stop_agent(self._started_services(), name, self._config.stop_timeout)
        finally:
            self._cleanup_agent_resources(name)
            was_registered = self._registry.unregister(name)
            if was_registered:
                self._broadcast_membership(AgentLeft(agent_id=name, reason="shutdown"))
            self._lg.info("agent stopped", extra={"agent": name})

    def cleanup_dead_agents(self) -> list[str]:
        """Remove dead agents from registry, free resources, and broadcast departures."""
        dead = self._registry.cleanup_dead()
        for agent_id in dead:
            self._cleanup_agent_resources(agent_id)
            self._broadcast_membership(AgentLeft(agent_id=agent_id, reason="dead"))
        return dead

    def _cleanup_agent_resources(self, name: str) -> None:
        """Clean up channel and transport for an agent."""
        channel = self._channels.pop(name, None)
        if channel is not None:
            channel.close()
        self._bus.remove_agent_transport(name)

    # =========================================================================
    # Agent communication
    # =========================================================================

    def ask(
        self,
        name: str,
        question: str,
        session: str | None = None,
        *,
        kwargs: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> Answer:
        """Ask an agent a question, in a session.

        Args:
            name: Agent name.
            question: Question text.
            session: The session to continue, as an earlier answer returned
                it; ``None`` opens a new one.
            kwargs: Keyword arguments of the agent's own ``ask``, passed through unread.
            timeout: Response timeout.

        Returns:
            The agent's answer and the session it ran in.

        Raises:
            RuntimeError: If the agent returned a failure response (an
                unknown session, or an agent without chat, among them), or a
                reply that is no answer to an ask.
        """
        req = AskRequest(question=question, session=session, kwargs=kwargs or {})
        return answer(name, self._require_channel(name).submit(req, timeout=timeout))

    def ask_stream(
        self,
        name: str,
        question: str,
        session: str | None = None,
        *,
        kwargs: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> Iterator[AskStep | Answer]:
        """Ask as :meth:`ask` does, yielding the agent's steps as it reports them, then the answer.

        ``timeout`` bounds the wait for each step, not the whole ask.
        """
        req = AskRequest(question=question, session=session, kwargs=kwargs or {}, stream=True)
        for chunk in self.forward(name, req, timeout):
            if isinstance(chunk, AskProgress):
                yield AskStep(chunk.name, chunk.data)
            else:
                yield answer(name, chunk)

    def forward(self, name: str, request: Request, timeout: float = 60.0) -> Iterator[Response]:
        """Send ``request`` to agent ``name``; its reply chunk by chunk, as the bus delivers it.

        A streamed ask's reply is its :class:`AskProgress` chunks, then the
        response; any other reply is the response alone.
        """
        return self._require_channel(name).stream(request, timeout=timeout)

    def feedback(self, name: str, message: str, timeout: float = 30.0) -> None:
        """Send feedback to an agent.

        Args:
            name: Agent name.
            message: Feedback text.
            timeout: Response timeout.

        Raises:
            RuntimeError: If the agent returned a failure response.
        """
        channel = self._require_channel(name)
        resp = channel.submit(FeedbackRequest(message=message), timeout=timeout)
        if hasattr(resp, "success") and not resp.success:
            raise RuntimeError(f"Agent {name} feedback failed: {getattr(resp, 'error', 'unknown')}")

    def broadcast(self, message: Message) -> None:
        """Broadcast a message to all agents."""
        self._bus.broadcast(message)

    def publish(self, topic: str, message: Message) -> None:
        """Publish a message to a topic."""
        self._bus.publish(topic, message)

    # =========================================================================
    # Bus request handling (agent → hub)
    # =========================================================================

    def _handle_bus_request(self, request: Request, sender_id: str | None) -> Response:
        """Dispatch incoming bus requests from agents."""
        if isinstance(request, RegisterRequest):
            return self._handle_register(request, sender_id)
        if isinstance(request, UnregisterRequest):
            return self._handle_unregister(request)
        if isinstance(request, HeartbeatRequest):
            return self._handle_heartbeat_p2p(request)
        if isinstance(request, ErrorRequest):
            return self._handle_error(request)
        if isinstance(request, RelayRequest):
            return self._handle_relay(request)
        return Response(id=request.id, success=False, error="unknown request type")

    def _handle_register(self, req: RegisterRequest, sender_id: str | None) -> RegisterResponse:
        """Handle agent registration.

        Uses the registry's atomic register_or_merge to avoid TOCTOU races.
        Injected agents get capabilities/metadata merged; external agents
        are registered normally.
        """
        is_new = self._registry.get(req.agent_id) is None
        entry = self._registry.register_or_merge(
            agent_id=req.agent_id,
            agent_type=AgentType.EXTERNAL,
            capabilities=req.capabilities,
            metadata=req.metadata,
        )
        self._lg.info(
            "agent registered",
            extra={"agent_id": req.agent_id, "capabilities": req.capabilities},
        )
        if is_new:
            self._broadcast_membership(
                AgentJoined(
                    agent_id=req.agent_id,
                    agent_type=entry.agent_type.value,
                    capabilities=req.capabilities,
                )
            )
        return RegisterResponse(id=req.id, agent_id=req.agent_id, registered_at=entry.registered_at)

    def _handle_unregister(self, req: UnregisterRequest) -> UnregisterResponse:
        """Handle agent unregistration."""
        was_registered = self._registry.unregister(req.agent_id)
        self._lg.info("agent unregistered", extra={"agent_id": req.agent_id})
        if was_registered:
            self._broadcast_membership(AgentLeft(agent_id=req.agent_id, reason="voluntary"))
        return UnregisterResponse(id=req.id, agent_id=req.agent_id)

    def _handle_error(self, req: ErrorRequest) -> ErrorResponse:
        """Handle error escalation from agent."""
        self._lg.warning(
            "agent error",
            extra={
                "agent_id": req.agent_id,
                "severity": req.error.severity,
                "message": req.error.message,
            },
        )
        return ErrorResponse(id=req.id, acknowledged=True)

    def _handle_relay(self, req: RelayRequest) -> RelayResponse:
        """Relay a request from one agent to another.

        Deserializes the inner request, forwards it to the target agent
        via the target's channel, and wraps the response back.
        """
        from ..bus.protocol import MESSAGE_REGISTRY

        target_channel = self._channels.get(req.to_agent)
        if target_channel is None:
            return self._relay_error(req, f"Target agent not found: {req.to_agent}")

        inner_class = MESSAGE_REGISTRY.get(req.inner_type)
        if inner_class is None:
            return self._relay_error(req, f"Unknown inner message type: {req.inner_type}")

        try:
            inner_msg = inner_class.model_validate(req.inner_payload)
            inner_resp = target_channel.submit(inner_msg, timeout=30.0)
            return RelayResponse(
                id=req.id,
                from_agent=req.to_agent,
                inner_type=getattr(inner_resp, "message_type", "response"),
                inner_payload=inner_resp.model_dump(mode="json")
                if hasattr(inner_resp, "model_dump")
                else {},
            )
        except Exception as e:
            return self._relay_error(req, str(e))

    def _relay_error(self, req: RelayRequest, error: str) -> RelayResponse:
        """Create an error RelayResponse."""
        return RelayResponse(
            id=req.id, success=False, error=error, from_agent=req.to_agent, inner_type="error"
        )

    def _handle_heartbeat_response(self, message: Message) -> None:
        """Handle heartbeat response on pub/sub topic (agent responding to broadcast)."""
        if isinstance(message, HeartbeatRequest):
            self._lg.warning(
                "received HeartbeatRequest on pub/sub (old protocol); "
                "agent should send HeartbeatResponse instead",
                extra={"agent_id": message.agent_id},
            )
            return
        if not isinstance(message, HeartbeatResponse):
            return
        self._registry.heartbeat(message.agent_id, message.stats)

    def _handle_heartbeat_p2p(self, request: HeartbeatRequest) -> HeartbeatResponse:
        """Handle agent-initiated heartbeat via DEALER (p2p)."""
        self._registry.heartbeat(request.agent_id, request.stats)
        return HeartbeatResponse(id=request.id, agent_id=request.agent_id)

    # =========================================================================
    # Internal
    # =========================================================================

    def get_insights(self, name: str, limit: int = 10) -> list[dict[str, Any]]:
        """Get available insights for an agent from registry data.

        Returns stats and health information since full agent-side
        insights (recent results) are not yet available via the bus.
        """
        entry = self._registry.get(name)
        if entry is None:
            return []
        return [
            {
                "type": "stats",
                "ticks": entry.stats.ticks,
                "errors": entry.stats.errors,
                "health": entry.health.value,
                "last_heartbeat": entry.last_heartbeat.isoformat(),
                "last_run": entry.last_run.isoformat() if entry.last_run else None,
                "restart_count": entry.restart_count,
            }
        ]

    def _require_channel(self, name: str) -> Correlator[Any]:
        """Get channel for an agent, raising if not found."""
        channel = self._channels.get(name)
        if channel is None:
            raise KeyError(f"No channel for agent: {name}")
        return channel
