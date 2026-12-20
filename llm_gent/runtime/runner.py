# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Agent runners for swarm participation.

Three classes:
    BaseAgentRunner (ABC): Shared bus plumbing — connect, register, heartbeat,
        broadcast handling, serving requests from its channel, relay. Not exported.
    ManagedAgentRunner: Internal runner for hub-managed agents. Wraps an Agent
        instance, adds scheduling (Ticker) and agent.run() delegation.
    AgentRunner: External runner for standalone agents joining the swarm, as
        an appinfra Service. Takes a Handler. Use connect() classmethod to
        discover bus config from the hub's HTTP API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from appinfra.runtime import Correlator, StoppedError, StopSignal, Target, this_task
from appinfra.service import Service
from appinfra.time import Ticker, TickerMode

from ..bus.protocol import (
    AgentJoined,
    AgentLeft,
    AskProgress,
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    HeartbeatRequest,
    Message,
    RegisterRequest,
    RelayRequest,
    RelayResponse,
    Request,
    Response,
    ShutdownNotice,
    ShutdownRequest,
    ShutdownResponse,
    UnregisterRequest,
)
from ..core.agent.chat import AskStep, Chat, OnAskStep
from .handler import Answer, Handler


if TYPE_CHECKING:
    from appinfra.log import Logger

    from ..bus.transport import WorkerBusConfig, ZMQWorkerBus
    from ..core.agent import RunnableAgent


# =============================================================================
# Base (ABC, not exported)
# =============================================================================


class BaseAgentRunner(ABC):
    """ABC for swarm participants.

    Handles all bus plumbing: ZMQ connect/disconnect, registration,
    heartbeat responses, broadcast handling, and serving requests from its
    channel. Subclasses run it until ``_stop``, the service's ``stopping``, is set.
    """

    def __init__(
        self,
        lg: Logger,
        agent_id: str,
        handler: Handler,
        bus_config: WorkerBusConfig,
        capabilities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._lg = lg
        self._agent_id = agent_id
        self._handler = handler
        self._bus_config = bus_config
        self._capabilities = capabilities or []
        self._metadata = metadata or {}
        self._bus: ZMQWorkerBus | None = None
        self._channel: Correlator[Any] | None = None

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    @abstractmethod
    def _stop(self) -> StopSignal:
        """The signal that ends the run: the service's ``stopping``."""

    @property
    def _running(self) -> bool:
        """False once ``_stop`` is set; a subclass may end its run on more than that."""
        return not self._stop.is_set()

    def request_shutdown(self) -> None:
        """End the current run (thread-safe); its service is not restarted.

        To stop a service that is not running, pending restarts included, remove
        it from its Services.
        """
        self._stop.set()

    def _on_stopped(self) -> None:
        """Hook called after the runner stops. Override for cleanup."""
        self._lg.info("runner stopped", extra={"agent": self._agent_id})

    # -------------------------------------------------------------------------
    # Bus lifecycle
    # -------------------------------------------------------------------------

    def _connect_bus(self) -> None:
        """Connect bus, create channel from DEALER transport, register with hub."""
        from ..bus.transport import ZMQWorkerBus

        self._bus = ZMQWorkerBus(self._lg, self._agent_id, self._bus_config)
        self._bus.start()

        # Request and reply go through the DEALER transport's correlator; the
        # DEALER queues the registration until its connection is up
        if self._bus.transport is None:
            raise RuntimeError("bus transport not available after start")
        self._channel = self._bus.transport.correlator

        # Subscribe to broadcast topic for hub-initiated heartbeats
        self._bus.subscribe("broadcast", self._handle_broadcast)
        self._register_with_hub()

    def _register_with_hub(self) -> None:
        """Send registration request to the hub."""
        if self._channel is None:
            return
        req = RegisterRequest(
            agent_id=self._agent_id,
            capabilities=self._capabilities,
            metadata=self._metadata,
        )
        try:
            self._channel.submit(req, timeout=5.0)
            self._lg.info("registered on bus", extra={"agent": self._agent_id})
        except Exception as e:
            self._lg.warning(
                "bus registration failed",
                extra={"agent": self._agent_id, "exception": e},
            )
            raise

    def _disconnect_bus(self) -> None:
        """Unregister and disconnect."""
        import contextlib

        if self._channel is not None:
            with contextlib.suppress(Exception):
                self._channel.submit(UnregisterRequest(agent_id=self._agent_id), timeout=2.0)
            self._channel.close()
            self._channel = None

        if self._bus is not None:
            self._bus.stop()
            self._bus = None

    # -------------------------------------------------------------------------
    # Broadcast handling
    # -------------------------------------------------------------------------

    def _handle_broadcast(self, message: Message) -> None:
        """Handle broadcast messages from hub (system-tier).

        Responds to:
        - HeartbeatRequest: reply with stats on heartbeat topic.
        - ShutdownNotice: initiate graceful shutdown.
        - AgentJoined/AgentLeft: log membership changes.
        """
        if isinstance(message, HeartbeatRequest):
            self._respond_heartbeat(message)
        elif isinstance(message, ShutdownNotice):
            self._handle_shutdown_notice(message)
        elif isinstance(message, AgentJoined):
            self._lg.info("agent joined swarm", extra={"agent_id": message.agent_id})
        elif isinstance(message, AgentLeft):
            self._lg.info("agent left swarm", extra={"agent_id": message.agent_id})

    def _respond_heartbeat(self, request: HeartbeatRequest) -> None:
        """Respond to hub heartbeat broadcast with agent stats."""
        if self._bus is None:
            return
        try:
            self._bus.publish_heartbeat(
                stats=self._get_stats(),
                round_id=request.round_id,
                request_id=request.id,
            )
        except Exception as e:
            self._lg.debug(
                "heartbeat response failed",
                extra={"agent": self._agent_id, "exception": e},
            )

    def _get_stats(self) -> dict[str, Any]:
        """Get current agent stats for heartbeat. Override to customize."""
        return {"ticks": 0, "errors": 0}

    def _handle_shutdown_notice(self, notice: ShutdownNotice) -> None:
        """Handle hub shutdown broadcast — begin graceful shutdown."""
        self._lg.info(
            "hub shutdown notice received",
            extra={
                "agent": self._agent_id,
                "reason": notice.reason,
                "grace_secs": notice.grace_period_secs,
            },
        )
        self._stop.set()

    # -------------------------------------------------------------------------
    # Request serving and dispatch
    # -------------------------------------------------------------------------

    def _serve_next(self, timeout: float | None, stop: StopSignal) -> None:
        """Handle the next request, waiting up to *timeout* seconds (None: no
        bound) or until *stop* is set.

        Raises:
            ChanClosedError: The channel is closed: the bus is gone.
        """
        if self._channel is None:
            raise RuntimeError("not connected to bus")
        try:
            msg = self._channel.recv(timeout, stop=stop)
        except (TimeoutError, StoppedError):
            return
        if not isinstance(msg, Request):
            return
        try:
            self._channel.send(self._handle_request(msg))
        except Exception as e:
            self._lg.debug("reply failed", extra={"exception": e})

    def _handle_request(self, request: Request) -> Response:
        """Dispatch incoming request to handler."""
        if isinstance(request, AskRequest):
            return self._handle_ask(request)
        if isinstance(request, FeedbackRequest):
            return self._handle_feedback(request)
        if isinstance(request, ShutdownRequest):
            return self._handle_shutdown(request)
        return Response(id=request.id, success=False, error="unknown request type")

    def _handle_ask(self, request: AskRequest) -> AskResponse:
        """Handle ask request via handler; a streamed ask sends its steps before the response."""
        on_step = self._progress(request.id) if request.stream else None
        try:
            answer = self._handler.on_ask(
                request.question, request.session, request.kwargs, on_step
            )
            return AskResponse(id=request.id, response=answer.response, session=answer.session)
        except Exception as e:
            return AskResponse(id=request.id, success=False, error=str(e))

    def _progress(self, request_id: str) -> OnAskStep:
        """Sends each step of the ask ``request_id`` as a chunk of its reply."""
        channel = self._channel
        if channel is None:
            raise RuntimeError("not connected to bus")

        def on_step(step: AskStep) -> None:
            channel.send(AskProgress(id=request_id, name=step.name, data=step.data))

        return on_step

    def _handle_feedback(self, request: FeedbackRequest) -> FeedbackResponse:
        """Handle feedback request via handler."""
        try:
            self._handler.on_feedback(request.message)
            return FeedbackResponse(id=request.id)
        except Exception as e:
            return FeedbackResponse(id=request.id, success=False, error=str(e))

    def _handle_shutdown(self, request: ShutdownRequest) -> ShutdownResponse:
        """Handle shutdown request."""
        self._lg.info("shutdown requested", extra={"agent": self._agent_id})
        try:
            self._handler.on_shutdown()
        except Exception as e:
            self._lg.warning("handler on_shutdown failed", extra={"exception": e})
        self._stop.set()
        return ShutdownResponse(id=request.id)

    # -------------------------------------------------------------------------
    # Agent-to-agent relay
    # -------------------------------------------------------------------------

    def relay(self, to_agent: str, message: Message, timeout: float = 30.0) -> RelayResponse:
        """Send a request to another agent via the hub relay.

        Args:
            to_agent: Target agent name.
            message: Request to relay.
            timeout: Seconds to wait for response.

        Returns:
            RelayResponse containing the target agent's response.

        Raises:
            RuntimeError: If not connected to bus.
        """
        if self._channel is None:
            raise RuntimeError("not connected to bus")

        relay_req = RelayRequest(
            from_agent=self._agent_id,
            to_agent=to_agent,
            inner_type=message.message_type,
            inner_payload=message.model_dump(mode="json"),
        )
        resp = self._channel.submit(relay_req, timeout=timeout)
        if isinstance(resp, RelayResponse):
            return resp
        # Shouldn't happen -- hub always returns RelayResponse
        return RelayResponse(
            id=relay_req.id,
            from_agent=to_agent,
            inner_type="response",
        )


# =============================================================================
# ManagedAgentRunner (internal, hub-managed agents)
# =============================================================================


class _AgentHandler:
    """Adapts a RunnableAgent instance to the Handler protocol."""

    def __init__(self, agent: RunnableAgent) -> None:
        self._agent = agent

    def on_ask(
        self,
        question: str,
        session: str | None,
        kwargs: dict[str, Any],
        on_step: OnAskStep | None,
    ) -> Answer:
        if not isinstance(self._agent, Chat):
            raise TypeError(f"agent {self._agent.name} has no chat")
        result = self._agent.ask(question, session, on_step=on_step, **kwargs)
        return Answer(response=result.content, session=result.session)

    def on_feedback(self, message: str) -> None:
        self._agent.record_feedback(message)

    def on_shutdown(self) -> None:
        pass  # shutdown is handled by the runner's stop event


class ManagedAgentRunner(BaseAgentRunner):
    """Runner for hub-managed (injected) agents.

    Wraps an Agent instance, adapting it to the Handler protocol.
    Adds scheduled execution via appinfra's Ticker and supports
    agent-controlled loops via agent.run(). ``stopping`` is the signal of the
    service the runner runs in: its loops end once it is set, and a shutdown
    notice, a shutdown request or :meth:`request_shutdown` sets it, which
    ends the service without a restart.
    """

    def __init__(
        self,
        lg: Logger,
        agent: RunnableAgent,
        bus_config: WorkerBusConfig,
        stopping: StopSignal,
        schedule_interval: float | None = None,
    ) -> None:
        super().__init__(
            lg=lg,
            agent_id=agent.name,
            handler=_AgentHandler(agent),
            bus_config=bus_config,
        )
        self._agent = agent
        self._stopping = stopping
        self._serve_error: Exception | None = None  # why serving ended, beside agent.run()
        self._schedule_interval = schedule_interval

        if schedule_interval is not None and schedule_interval > 0:
            self._ticker: Ticker | None = Ticker(
                lg,
                secs=schedule_interval,
                mode=TickerMode.FLEX,
                initial=True,
            )
        else:
            self._ticker = None

    @property
    def _stop(self) -> StopSignal:
        """The service's ``stopping``, given at construction."""
        return self._stopping

    def connect(self) -> None:
        """Join the bus and register with the hub: the service's setup."""
        self._lg.debug("connecting runner...", extra={"agent": self._agent_id})
        self._connect_bus()

    def serve(self) -> None:
        """Serve and run the agent until stopped: the service's run.

        Exceptions propagate to the caller so restart policies can trigger.
        """
        self._run_loop()

    def disconnect(self) -> None:
        """Unregister, leave the bus and stop the agent: the service's finalize."""
        self._disconnect_bus()
        self._on_stopped()

    def _get_stats(self) -> dict[str, Any]:
        """Report agent's cycle count in heartbeat stats."""
        return {"ticks": self._agent.cycle_count, "errors": 0}

    def _on_stopped(self) -> None:
        """Stop the agent on runner shutdown."""
        try:
            self._agent.stop()
        except Exception as e:
            self._lg.warning("error stopping agent", extra={"exception": e})
        self._lg.info("runner stopped", extra={"agent": self._agent_id})

    # -------------------------------------------------------------------------
    # Run loop
    # -------------------------------------------------------------------------

    def _run_loop(self) -> None:
        """Main execution loop: handle incoming requests + scheduled cycles."""
        if hasattr(self._agent, "run") and callable(self._agent.run):
            self._lg.debug("delegating to agent.run()", extra={"agent": self._agent_id})
            self._run_agent_loop()
            return

        self._run_framework_loop()

    def _run_framework_loop(self) -> None:
        """Framework-controlled loop: serve requests while waiting for the next cycle."""
        self._lg.trace(
            "entering framework run loop",
            extra={"agent": self._agent_id, "mode": self._get_execution_mode()},
        )
        while self._running:
            self._serve_next(self._next_cycle_in(), self._stop)
            if self._running and self._should_run_cycle():
                self._run_cycle()

    def _run_agent_loop(self) -> None:
        """Run the agent's own run(), serving requests in a task of its own meanwhile.

        Nothing hands agent.run() the runner or interrupts it: the run ends when
        it returns, and fails then if serving requests failed meanwhile.
        """
        poller = this_task().spawn(
            self._serve_requests, name=f"req-{self._agent_id}", target=Target.LOCAL
        )
        try:
            self._agent.run()  # type: ignore[attr-defined]
        finally:
            poller.cancel().join()
        if self._serve_error is not None:
            raise self._serve_error

    def _serve_requests(self) -> None:
        """Handle requests until this task is cancelled or the runner is to stop; a failure
        is kept for the run."""
        stop = this_task().stop
        try:
            # The wait ends on this task's stop only: a request already awaited when the
            # service's stopping is set is still handled, none after it
            while not stop.is_set() and self._running:
                self._serve_next(None, stop)
        except Exception as e:
            # Not the service's stopping: a stopped run is never restarted
            self._serve_error = e
            self._lg.warning(
                "request serving ended", extra={"agent": self._agent_id, "exception": e}
            )

    @property
    def _running(self) -> bool:
        """False once the runner is to stop, or once serving requests has failed."""
        return self._serve_error is None and super()._running

    # -------------------------------------------------------------------------
    # Scheduling
    # -------------------------------------------------------------------------

    def _get_execution_mode(self) -> str:
        if self._schedule_interval == 0:
            return "continuous"
        if self._ticker:
            return "scheduled"
        return "message-only"

    def _next_cycle_in(self) -> float | None:
        """Seconds until the next cycle is due: 0 when continuous, None with no schedule."""
        if self._ticker is not None:
            return max(0.0, self._ticker.time_until_next_tick())
        if self._schedule_interval == 0:
            return 0.0
        return None

    def _should_run_cycle(self) -> bool:
        if self._ticker is not None:
            return self._ticker.try_tick()
        return self._schedule_interval == 0

    def _run_cycle(self) -> None:
        """Run one scheduled execution cycle."""
        self._lg.debug("running scheduled cycle", extra={"agent": self._agent_id})
        try:
            self._agent.run_once()
        except Exception as e:
            self._lg.warning("cycle failed", extra={"agent": self._agent_id, "exception": e})


# =============================================================================
# AgentRunner (external, standalone agents)
# =============================================================================


class AgentRunner(BaseAgentRunner, Service):
    """An external agent's gateway to the swarm, as an appinfra Service.

    Takes a Handler and keeps the agent on the bus: ready once registered
    with the hub, it serves requests until stopped, then unregisters. The
    agent spawns it on its own Services, and stops it with ``remove()``.
    ``connect()`` discovers the bus config from the hub's HTTP API::

        runner = AgentRunner.connect(lg, MyHandler(), "my-agent", "http://hub:8080")
        services.spawn(runner).wait_ready()
    """

    default_target = Target.LOCAL  # the handler lives in this process

    def __init__(
        self,
        lg: Logger,
        handler: Handler,
        agent_id: str,
        bus_config: WorkerBusConfig,
        capabilities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            lg=lg,
            agent_id=agent_id,
            handler=handler,
            bus_config=bus_config,
            capabilities=capabilities,
            metadata=metadata,
        )

    @property
    def name(self) -> str:
        """The service's name: the agent's id."""
        return self._agent_id

    @property
    def _stop(self) -> StopSignal:
        """The service's ``stopping``, set by appinfra as a run begins.

        Raises:
            RuntimeError: Before its first run.
        """
        stopping: StopSignal | None = getattr(self, "stopping", None)
        if stopping is None:
            raise RuntimeError(f"runner {self._agent_id} is not running: spawn it on a Services")
        return stopping

    @classmethod
    def connect(
        cls,
        lg: Logger,
        handler: Handler,
        agent_id: str,
        hub_url: str,
        capabilities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentRunner:
        """Create a runner by discovering bus config from the hub's HTTP API.

        Args:
            lg: Logger instance.
            handler: Handler implementation for request dispatch.
            agent_id: Unique agent identifier.
            hub_url: Hub's HTTP base URL (e.g., "http://localhost:8080").
            capabilities: Agent capabilities to advertise.
            metadata: Additional metadata for registration.

        Returns:
            An AgentRunner to spawn on a Services: ``services.spawn(runner).wait_ready()``.

        Raises:
            ConnectionError: If the hub is unreachable or returns an error.
        """
        url = f"{hub_url.rstrip('/')}/bus/config"
        bus_config = cls._fetch_bus_config(url)
        return cls(
            lg=lg,
            handler=handler,
            agent_id=agent_id,
            bus_config=bus_config,
            capabilities=capabilities,
            metadata=metadata,
        )

    @staticmethod
    def _fetch_bus_config(url: str) -> WorkerBusConfig:
        """Fetch and parse bus config from hub HTTP endpoint.

        Raises:
            ConnectionError: On network errors or malformed responses.
        """
        import urllib.request

        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                import json

                data = json.loads(resp.read())
        except Exception as e:
            raise ConnectionError(f"failed to fetch bus config from {url}: {e}") from e

        if not isinstance(data, dict):
            raise ConnectionError(
                f"invalid bus config from {url}: expected object, got {type(data).__name__}"
            )

        import dataclasses

        from ..bus.transport import WorkerBusConfig as _WBC

        fields = {f.name for f in dataclasses.fields(_WBC)}
        try:
            return _WBC(**{k: v for k, v in data.items() if k in fields})
        except (TypeError, ValueError) as e:
            raise ConnectionError(f"invalid bus config from {url}: {e}") from e

    # -------------------------------------------------------------------------
    # Service
    # -------------------------------------------------------------------------

    def setup(self) -> None:
        """Connect to the bus and register with the hub."""
        try:
            self._connect_bus()
        except Exception:
            self._disconnect_bus()  # no finalize() follows a failed setup()
            raise

    def run(self) -> None:
        """Serve requests until ``stopping`` is set."""
        self._lg.trace("entering external agent run loop", extra={"agent": self._agent_id})
        while self._running:
            self._serve_next(None, self._stop)

    def finalize(self) -> None:
        """Unregister and disconnect."""
        self._disconnect_bus()
        self._on_stopped()
