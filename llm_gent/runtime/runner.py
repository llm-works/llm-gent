# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Agent runners for swarm participation.

Three classes:
    BaseAgentRunner (ABC): Answers requests with a Handler. Not exported.
    ManagedAgentRunner: Internal runner for hub-managed agents. Wraps an Agent
        instance the hub asks over its Inbox, adds scheduling (Ticker) and
        agent.run() delegation.
    AgentRunner: External runner for standalone agents joining the swarm, as
        an appinfra Service. Takes a Handler and its program's bus.
"""

from __future__ import annotations

import contextlib
from abc import ABC
from collections.abc import Callable, Iterator
from functools import partial
from operator import ne
from typing import TYPE_CHECKING, Any

from appinfra.runtime import (
    Chan,
    ChanReply,
    Inbox,
    InboxConfig,
    Scope,
    StoppedError,
    StopSignal,
    Target,
    this_task,
)
from appinfra.service import Service
from appinfra.time import Ticker, TickerMode

from ..bus.client import HUB, Call, Mailbox
from ..bus.protocol import (
    AgentStats,
    AskProgress,
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    HeartbeatRequest,
    HeartbeatResponse,
    Message,
    RegisterRequest,
    Request,
    Response,
    ShutdownNotice,
    ShutdownRequest,
    ShutdownResponse,
    UnregisterRequest,
)
from ..bus.transport import HEARTBEAT, ZMQWorkerBus
from ..core.agent.chat import AskStep, Chat, OnAskStep
from .handler import Answer, Handler
from .link import RunStarted


if TYPE_CHECKING:
    from appinfra.log import Logger

    from ..core.agent import RunnableAgent


# Sends a chunk of the reply to a request
_Send = Callable[[Response], object]


# =============================================================================
# Base (ABC, not exported)
# =============================================================================


class BaseAgentRunner(ABC):
    """ABC for swarm participants: answers an agent's requests with its Handler.

    Subclasses take the requests from where they come, until ``_stop``, the
    service's ``stopping``, is set.
    """

    _service: Service  # whose run this is; set by the subclass

    def __init__(self, lg: Logger, agent_id: str, handler: Handler) -> None:
        self._lg = lg
        self._agent_id = agent_id
        self._handler = handler

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def _stop(self) -> StopSignal:
        """The signal that ends the run: the service's ``stopping``."""
        return self._service.stopping

    @property
    def _running(self) -> bool:
        """False once ``_stop`` is set."""
        return not self._stop.is_set()

    def request_shutdown(self) -> None:
        """End the service for good (thread-safe): not restarted, however its run ends.

        Raises:
            RuntimeError: Before its first run.
        """
        self._service.retire()

    def _on_stopped(self) -> None:
        """Hook called after the runner stops. Override for cleanup."""
        self._lg.info("runner stopped", extra={"agent": self._agent_id})

    # -------------------------------------------------------------------------
    # Request dispatch
    # -------------------------------------------------------------------------

    def _handle_request(self, request: Request, send: _Send) -> Response:
        """Dispatch incoming request to handler; ``send`` takes what precedes the response."""
        if isinstance(request, AskRequest):
            return self._handle_ask(request, self._progress(request, send))
        if isinstance(request, FeedbackRequest):
            return self._handle_feedback(request)
        if isinstance(request, ShutdownRequest):
            return self._handle_shutdown(request)
        return Response(id=request.id, success=False, error="unknown request type")

    def _handle_ask(self, request: AskRequest, on_step: OnAskStep | None) -> AskResponse:
        """Handle ask request via handler; ``on_step`` takes the steps of a streamed one."""
        try:
            answer = self._handler.on_ask(
                request.question, request.session, request.kwargs, on_step
            )
            return AskResponse(id=request.id, response=answer.response, session=answer.session)
        except Exception as e:
            return AskResponse(id=request.id, success=False, error=str(e))

    def _progress(self, request: AskRequest, send: _Send) -> OnAskStep | None:
        """Sends each step of a streamed ask as a chunk of its reply; None for another ask."""
        if not request.stream:
            return None

        def on_step(step: AskStep) -> None:
            send(AskProgress(id=request.id, name=step.name, data=step.data))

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
        self.request_shutdown()
        return ShutdownResponse(id=request.id)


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

    Wraps an Agent instance, adapting it to the Handler protocol, and serves
    what the hub asks it over an Inbox of its own, which it gives the hub on
    ``runs``. Adds scheduled execution via appinfra's Ticker and supports
    agent-controlled loops via agent.run(). ``service`` is the one the runner
    runs in: its loops end once the service's ``stopping`` is set.
    """

    def __init__(
        self,
        lg: Logger,
        agent: RunnableAgent,
        runs: Chan[RunStarted],
        inbox_config: InboxConfig,
        service: Service,
        schedule_interval: float | None = None,
    ) -> None:
        super().__init__(lg=lg, agent_id=agent.name, handler=_AgentHandler(agent))
        self._agent = agent
        self._runs = runs
        self._inbox = Inbox(inbox_config)
        self._stats: Chan[AgentStats] = Chan(None)  # the hub takes its close for the run's end
        self._service = service
        self._serve_error: Exception | None = None  # why request serving failed, for the run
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

    def connect(self) -> None:
        """Have the hub know that the agent can be asked: the service's setup.

        Raises:
            StoppedError: The service was stopped meanwhile.
        """
        if not self._running:  # given up on, perhaps: the name may be another start's by now
            raise StoppedError(f"agent {self._agent_id} was stopped as it started")

        def started(accepted: ChanReply[None]) -> RunStarted:
            return RunStarted(self._agent_id, self._inbox.client(), self._stats, accepted)

        self._runs.call(started, stop=self._stop)

    def serve(self) -> None:
        """Serve and run the agent until stopped: the service's run.

        Exceptions propagate to the caller so restart policies can trigger.
        """
        with Scope(this_task()) as scope:
            scope.spawn(self._report, name=f"report-{self._agent_id}", target=Target.LOCAL)
            self._run_loop()

    def disconnect(self) -> None:
        """Fail the requests that came too late, and stop the agent: the service's finalize."""
        self._inbox.close()
        for key, request in self._inbox:
            error = f"agent {self._agent_id} has stopped"
            self._inbox.reply(key, Response(id=request.id, success=False, error=error))
        self._send_stats()
        self._stats.close()
        self._on_stopped()

    async def _report(self) -> None:
        """Send the hub the agent's stats each time it has completed a cycle."""
        cycles = 0
        while True:
            cycles = await self._agent.cycles.awaited(partial(ne, cycles))
            self._send_stats()

    def _send_stats(self) -> None:
        """Send the hub the agent's stats."""
        self._stats.post(AgentStats(ticks=self._agent.cycle_count))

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

    def _serve_next(self, timeout: float | None, stop: StopSignal) -> None:
        """Handle the next request, waiting up to *timeout* seconds (None: no
        bound) or until *stop* is set."""
        try:
            key, request = self._inbox.recv(timeout, stop=stop)
        except (TimeoutError, StoppedError):
            return
        response = self._handle_request(request, partial(self._inbox.reply, key, final=False))
        self._inbox.reply(key, response)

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

        agent.run() runs on the service's task: it must return once
        ``this_task().stop``, the service's ``stopping``, is set, and pass that
        stop to its blocking waits. The stop also ends request serving: the wait
        for the next request at once, a request being handled once it is done.
        The run ends when agent.run() returns, and fails then if serving
        requests failed meanwhile.
        """
        # The scope cancels the request task on this task's stop, and as run() ends
        with Scope(this_task()) as scope:
            scope.spawn(self._serve_requests, name=f"req-{self._agent_id}", target=Target.LOCAL)
            self._agent.run()  # type: ignore[attr-defined]
        if self._serve_error is not None:
            raise self._serve_error

    def _serve_requests(self) -> None:
        """Handle requests until this task is cancelled; a failure is kept for the run."""
        stop = this_task().stop
        try:
            while not stop.is_set():
                self._serve_next(None, stop)
        except Exception as e:
            # The run raises it once agent.run() returns, for the restart policy to act on
            self._serve_error = e
            self._lg.warning(
                "request serving ended", extra={"agent": self._agent_id, "exception": e}
            )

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
    with the hub, it serves requests until stopped, then unregisters. A
    program has one bus for all its agents, on the same Services; a runner
    starts once the bus is ready and stops before it::

        services.spawn(bus := ZMQWorkerBus.discover(lg, "http://hub:8080"))
        services.spawn(AgentRunner(lg, MyHandler(), "my-agent", bus)).wait_ready()

    Broadcasts are handled on the runtime's event loop, also while the agent is busy.
    """

    default_target = Target.LOCAL  # the handler lives in this process

    def __init__(
        self,
        lg: Logger,
        handler: Handler,
        agent_id: str,
        bus: ZMQWorkerBus,
        capabilities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(lg=lg, agent_id=agent_id, handler=handler)
        self._bus = bus.client(agent_id)
        self._capabilities = capabilities or []
        self._metadata = metadata or {}
        self._mailbox: Mailbox | None = None  # what the bus has for the agent, once registered
        self.depends_on = (bus.name,)
        self._service = self

    @property
    def name(self) -> str:
        """The service's name: the agent's id."""
        return self._agent_id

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
        with self._heeding_broadcasts():
            while self._running:
                self._serve_next(None, self._stop)

    def finalize(self) -> None:
        """Unregister and disconnect."""
        self._disconnect_bus()
        self._on_stopped()

    # -------------------------------------------------------------------------
    # Bus lifecycle
    # -------------------------------------------------------------------------

    def _connect_bus(self) -> None:
        """Register with the hub, giving the bus the agent's Chans."""
        self._mailbox = Mailbox(requests=Chan(None), broadcasts=Chan(None))
        req = RegisterRequest(
            agent_id=self._agent_id,
            capabilities=self._capabilities,
            metadata=self._metadata,
        )
        try:
            resp = self._bus.register(req, self._mailbox, timeout=5.0)
            if not resp.success:
                raise RuntimeError(f"registration refused: {resp.error}")
            self._lg.info("registered on bus", extra={"agent": self._agent_id})
        except Exception as e:
            self._lg.warning(
                "bus registration failed",
                extra={"agent": self._agent_id, "exception": e},
            )
            raise

    def _disconnect_bus(self) -> None:
        """Unregister, then fail the requests that came too late to be served."""
        if self._mailbox is None:
            return
        with contextlib.suppress(Exception):
            self._bus.submit(HUB, UnregisterRequest(agent_id=self._agent_id), timeout=2.0)
        mailbox, self._mailbox = self._mailbox, None
        mailbox.broadcasts.close()
        mailbox.requests.close()
        for call in mailbox.requests:
            call.answer(call.failure(f"agent {self._agent_id} has stopped"))

    def _serve_next(self, timeout: float | None, stop: StopSignal) -> None:
        """Handle the next request, waiting up to *timeout* seconds (None: no
        bound) or until *stop* is set."""
        if self._mailbox is None:
            raise RuntimeError("not connected to bus")
        try:
            call: Call = self._mailbox.requests.recv(timeout, stop=stop)
        except (TimeoutError, StoppedError):
            return
        try:
            call.answer(self._handle_request(call.request, call.answer))
        except Exception as e:
            self._lg.debug("reply failed", extra={"exception": e})

    def relay(self, to_agent: str, message: Request, timeout: float = 30.0) -> Response:
        """Send a request to agent ``to_agent``; its response, also a failed one.

        Raises:
            TimeoutError: No response came within ``timeout`` seconds.
            ChanClosedError: The bus has stopped.
        """
        return self._bus.submit(to_agent, message, timeout)

    # -------------------------------------------------------------------------
    # Broadcast handling
    # -------------------------------------------------------------------------

    @contextlib.contextmanager
    def _heeding_broadcasts(self) -> Iterator[None]:
        """Handle the hub's broadcasts meanwhile, however long a request takes."""
        if self._mailbox is None:
            raise RuntimeError("not connected to bus")
        with Scope(this_task()) as scope:
            name = f"heed-{self._agent_id}"
            scope.spawn(self._heed, self._mailbox.broadcasts, name=name, target=Target.LOCAL)
            yield

    async def _heed(self, broadcasts: Chan[Any]) -> None:
        """Handle each broadcast as it comes; one that fails is logged."""
        async for message in broadcasts:
            try:
                self._handle_broadcast(message)
            except Exception as e:
                self._lg.warning(
                    "broadcast not handled", extra={"agent": self._agent_id, "exception": e}
                )

    def _handle_broadcast(self, message: Message) -> None:
        """Handle broadcast messages from hub (system-tier).

        Responds to:
        - HeartbeatRequest: reply with stats on heartbeat topic.
        - ShutdownNotice: initiate graceful shutdown.
        """
        if isinstance(message, HeartbeatRequest):
            self._respond_heartbeat(message)
        elif isinstance(message, ShutdownNotice):
            self._handle_shutdown_notice(message)

    def _respond_heartbeat(self, request: HeartbeatRequest) -> None:
        """Respond to hub heartbeat broadcast with agent stats."""
        try:
            response = HeartbeatResponse(
                id=request.id,
                agent_id=self._agent_id,
                round_id=request.round_id,
                stats=AgentStats(**self._get_stats()),
            )
            self._bus.publish(HEARTBEAT, response)
        except Exception as e:
            self._lg.debug(
                "heartbeat response failed",
                extra={"agent": self._agent_id, "exception": e},
            )

    def _get_stats(self) -> dict[str, Any]:
        """Get current agent stats for heartbeat, without blocking. Override to customize."""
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
        self.request_shutdown()
