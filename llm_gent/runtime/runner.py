# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Agent runners for swarm participation.

Four classes:
    BaseAgentRunner (ABC): Answers requests with a Handler. Not exported.
    AgentHandler: An Agent as the Handler of its runner, of either kind.
    ManagedAgentRunner: Internal runner for hub-managed agents. Wraps an Agent
        instance the hub asks through its mailbox, adds scheduling (Ticker) and
        agent.run() delegation.
    AgentRunner: External runner for standalone agents joining the swarm, as
        an appinfra AsyncService. Takes a Handler and its program's bus.

An agent that is idle needs no thread: a request gets one while it is worked on.
"""

from __future__ import annotations

import asyncio
import contextlib
from abc import ABC
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any

from appinfra.runtime import (
    Chan,
    ChanClosedError,
    ChanReply,
    Scope,
    StoppedError,
    StopSignal,
    Target,
    this_task,
)
from appinfra.service import AsyncService, Service
from appinfra.time import Ticker, TickerMode

from ..bus.delivery import Delivery
from ..bus.protocol import (
    AgentStats,
    AskProgress,
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    HeartbeatRequest,
    HeartbeatResponse,
    HTTPRequest,
    Message,
    RegisterRequest,
    Request,
    Response,
    ShutdownNotice,
    ShutdownRequest,
    ShutdownResponse,
)
from ..bus.transport import HEARTBEAT, ZMQWorkerBus
from ..core.agent.answer import Answer
from ..core.agent.chat import AskStep, Chat, OnAskStep
from ..core.traits.builtin.http import HTTPBinding, HTTPTrait
from ..mailbox import Announcement, Mailbox
from ..mailbox import Client as MailboxClient
from ..mailbox import Config as MailboxConfig
from ..mailbox import Request as MailboxRequest
from .handler import Handler
from .link import Activity, RunStarted


if TYPE_CHECKING:
    from appinfra.log import Logger

    from ..core.agent import RunnableAgent


# Sends a chunk of the reply to a request
_Send = Callable[[Response], object]


# =============================================================================
# Base (ABC, not exported)
# =============================================================================


class BaseAgentRunner(ABC):
    """ABC for swarm participants: answers what comes to an agent's mailbox with its Handler.

    Subclasses serve it until their service is cancelled or retired.
    """

    _service: Service  # whose run this is; set by the subclass

    def __init__(
        self,
        lg: Logger,
        agent_id: str,
        handler: Handler,
        mailbox_config: MailboxConfig,
        http: HTTPBinding | None,
    ) -> None:
        self._lg = lg
        self._agent_id = agent_id
        self._handler = handler
        self._http = http
        self._mailbox_config = mailbox_config
        self._mailbox = Mailbox(lg, mailbox_config)

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def _stop(self) -> StopSignal:
        """The service's ``stopping``: set once the run is to end, which it does not end by itself."""
        return self._service.stopping

    @property
    def _running(self) -> bool:
        """False once ``_stop`` is set."""
        return not self._stop.is_set()

    def request_shutdown(self) -> None:
        """End the service for good (thread-safe): not restarted, however its run ends.

        The request under way is answered first; those that wait fail.

        Raises:
            RuntimeError: Before its first run.
        """
        self._service.retire()

    def _on_stopped(self) -> None:
        """Hook called after the runner stops. Override for cleanup."""
        self._lg.info("runner stopped", extra={"agent": self._agent_id})

    # -------------------------------------------------------------------------
    # Requests
    # -------------------------------------------------------------------------

    def _work_on(self, letter: MailboxRequest | Announcement) -> Response:
        """The mailbox's handler: answer the request in a letter, on a thread of its own."""
        delivery = letter.content
        if not isinstance(delivery, Delivery):
            raise TypeError(f"an agent answers requests, not a {type(delivery).__name__}")
        # A step waits for its caller to read, or leave, once too much is unread
        send = partial(delivery.reply.send, timeout=None, stop=this_task().stop)
        return self._handle_request(delivery.request, send)

    def _handle_request(self, request: Request, send: _Send) -> Response:
        """Dispatch incoming request to handler; ``send`` takes what precedes the response."""
        if isinstance(request, AskRequest):
            return self._handle_ask(request, self._progress(request, send))
        if isinstance(request, FeedbackRequest):
            return self._handle_feedback(request)
        if isinstance(request, HTTPRequest) and self._http is not None:
            return self._http.answer(request)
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
# AgentHandler (an agent as a Handler)
# =============================================================================


class AgentHandler:
    """An agent as the Handler of its runner; whoever makes it starts and stops the agent."""

    def __init__(self, agent: RunnableAgent) -> None:
        """The handler that has ``agent`` answer."""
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
        # The id is what travels; the session of an agent that keeps none has no id
        return Answer(response=result.content, session=result.session.id or "")

    def on_feedback(self, message: str) -> None:
        self._agent.record_feedback(message)

    def on_shutdown(self) -> None:
        pass  # shutdown is handled by the runner's stop event


# =============================================================================
# ManagedAgentRunner (internal, hub-managed agents)
# =============================================================================


class ManagedAgentRunner(BaseAgentRunner):
    """Runner for hub-managed (injected) agents.

    Wraps an Agent instance, adapting it to the Handler protocol, and serves
    the mailbox it is asked through, which it gives the hub on ``runs``. Adds
    scheduled execution via appinfra's Ticker and supports agent-controlled
    loops via agent.run(). ``service`` is the one the runner runs in: its
    ``retire()`` must call :meth:`finish`, which is what ends a run that is not
    cancelled.
    """

    _loop: asyncio.AbstractEventLoop  # the one that serve() runs on

    def __init__(
        self,
        lg: Logger,
        agent: RunnableAgent,
        runs: Chan[RunStarted],
        mailbox_config: MailboxConfig,
        service: Service,
        schedule_interval: float | None = None,
    ) -> None:
        http = agent.get(HTTPTrait)
        super().__init__(lg, agent.name, AgentHandler(agent), mailbox_config, http)
        self._agent = agent
        self._runs = runs
        self._activity: Chan[Activity] = Chan(None)  # the hub takes its close for the run's end
        self._newest: Activity | None = None
        self._due = True  # _tell() is to be called: first by serve(), which has the event loop
        self._cycles_before = agent.cycle_count  # of its earlier runs
        self._end_reports = agent.on_cycle(self._report)
        self._service = service
        self._turn = agent.turn  # a request and a scheduled cycle take turns
        self._schedule_interval = schedule_interval
        self._cycles_failed = False

        if schedule_interval is not None and schedule_interval > 0:
            self._ticker: Ticker | None = Ticker(
                lg, secs=schedule_interval, mode=TickerMode.FLEX, initial=True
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
            http = self._http is not None
            return RunStarted(self._agent_id, self.client(), self._activity, http, accepted)

        self._runs.call(started, stop=self._stop)

    def client(self) -> MailboxClient:
        """A client of the agent's mailbox, to ask it through."""
        return self._mailbox.client()

    async def serve(self) -> None:
        """Serve and run the agent until stopped: the service's run.

        Exceptions propagate to the caller so restart policies can trigger.
        """
        self._loop = asyncio.get_running_loop()
        self._tell()
        async with Scope(this_task()) as scope:
            await self._run_loop(scope)

    def finish(self) -> None:
        """Take no more requests, and have serving end once the one under way is answered."""
        self._mailbox.finish()

    def disconnect(self) -> None:
        """Fail the requests that came too late, and stop the agent: the service's finalize."""
        self._end_reports()
        self._mailbox.close()
        self._activity.close()
        self._on_stopped()

    def _report(self, cycles: int) -> None:
        """Tell the hub that the agent has completed a cycle, its ``cycles``-th; waits for nothing.

        Of the cycles completed before the event loop's next turn, it hears of the last only. It is
        told how many this run has completed.
        """
        stats = AgentStats(ticks=cycles - self._cycles_before)
        self._newest = Activity(stats, last_run=datetime.now(UTC))
        if not self._due:  # looked at after the above, and _tell() clears it before it reads that
            self._due = True
            with contextlib.suppress(RuntimeError):  # a thread left running outlives the loop
                self._loop.call_soon_threadsafe(self._tell)

    def _tell(self) -> None:
        """Send the hub the newest activity, if there is any yet; on the event loop."""
        self._due = False
        if self._newest is not None:
            with contextlib.suppress(ChanClosedError):  # the run has ended
                self._activity.post(self._newest)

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

    async def _run_loop(self, scope: Scope) -> None:
        """Main execution loop: handle incoming requests + scheduled cycles."""
        run = getattr(self._agent, "run", None)
        if callable(run):
            self._lg.debug("delegating to agent.run()", extra={"agent": self._agent_id})
            await self._run_agent_loop(scope, run)
        else:
            await self._run_framework_loop(scope)

    async def _run_framework_loop(self, scope: Scope) -> None:
        """Framework-controlled loop: serve requests, a cycle taking its turn when one is due."""
        mode = self._get_execution_mode()
        self._lg.trace("entering framework run loop", extra={"agent": self._agent_id, "mode": mode})
        if mode == "message-only":
            await self._mailbox.serve(self._work_on)
            return
        name = f"cycles-{self._agent_id}"
        cycles = scope.spawn(self._run_cycles, name=name, target=Target.LOCAL)
        await self._mailbox.serve(self._work_on)
        if self._cycles_failed:
            await cycles  # raises what they failed with

    async def _run_agent_loop(self, scope: Scope, run: Callable[[], Any]) -> None:
        """Run the agent's own ``run``, serving requests in a task of ``scope`` meanwhile.

        agent.run() gets a thread for as long as it runs. It must return once
        ``this_task().stop``, the service's ``stopping``, is set, and pass that
        stop to its blocking waits. The run ends when agent.run() returns, or raises
        on its stop, and the request under way is answered; it fails if serving failed.
        """
        name = f"req-{self._agent_id}"
        serving = scope.spawn(self._serve_requests, name=name, target=Target.LOCAL)
        try:
            await this_task().call(run)
        except Exception:
            # The stop it failed on, if one came, would replace the failure as the scope is left
            with contextlib.suppress(asyncio.CancelledError):
                async with scope:
                    if not self._running:  # its way to end on its stop: as if it had returned
                        self._mailbox.finish()
                        await serving.ajoin()
            raise
        self._mailbox.finish()
        await serving

    async def _serve_requests(self) -> None:
        """Serve the mailbox; a failure is logged now, as agent.run() may go on for long."""
        try:
            await self._mailbox.serve(self._work_on)
        except StoppedError:
            raise  # the service is being stopped
        except Exception as e:
            extra = {"agent": self._agent_id, "exception": e}
            self._lg.warning("request serving ended", extra=extra)
            raise

    def _work_on(self, letter: MailboxRequest | Announcement) -> Response:
        """As the base's, in turn with the cycles; StoppedError if nobody waits by then."""
        with self._turn:
            if this_task().stop.is_set():
                raise StoppedError("the request was given up on")
            return super()._work_on(letter)

    # -------------------------------------------------------------------------
    # Scheduling
    # -------------------------------------------------------------------------

    def _get_execution_mode(self) -> str:
        if self._schedule_interval == 0:
            return "continuous"
        if self._ticker:
            return "scheduled"
        return "message-only"

    async def _run_cycles(self) -> None:
        """Run each cycle once it is due, on a thread; what ends this ends serving, too."""
        try:
            while True:
                await asyncio.sleep(self._next_cycle_in())
                if self._should_run_cycle():
                    await this_task().call(self._run_cycle)
        except BaseException:  # a SystemExit of the agent's, say, or no thread is to be had
            self._cycles_failed = True
            self._mailbox.finish()
            raise

    def _next_cycle_in(self) -> float:
        """Seconds until the next cycle of a schedule is due: 0 when continuous."""
        return 0.0 if self._ticker is None else max(0.0, self._ticker.time_until_next_tick())

    def _should_run_cycle(self) -> bool:
        if self._ticker is not None:
            return self._ticker.try_tick()
        return self._schedule_interval == 0

    def _run_cycle(self) -> None:
        """Run one scheduled execution cycle, once no request is worked on."""
        with self._turn:
            if not self._running:
                return
            self._lg.debug("running scheduled cycle", extra={"agent": self._agent_id})
            try:
                self._agent.run_once()
            except Exception as e:
                self._lg.warning("cycle failed", extra={"agent": self._agent_id, "exception": e})


# =============================================================================
# AgentRunner (external, standalone agents)
# =============================================================================


class AgentRunner(BaseAgentRunner, AsyncService):
    """An external agent's gateway to the swarm, as an appinfra AsyncService.

    Takes a Handler and keeps the agent on the bus: ready once registered
    with the hub, it serves requests until stopped, then unregisters. A
    program has one bus for all its agents, on the same Services; a runner
    starts once the bus is ready and stops before it::

        services.spawn(bus := ZMQWorkerBus.discover(lg, "http://hub:8080"))
        services.spawn(AgentRunner(lg, MyHandler(), "my-agent", bus)).wait_ready()

    ``mailbox_config`` limits what the agent takes on: with ``capacity`` requests waiting it is
    busy, and who asks tries again later. The handler works on one request at a time, each on a
    thread of its own. Broadcasts are handled on the runtime's event loop, also while it works.

    With ``http``, the agent's own routes, if any, it can be asked over HTTP too, at the address
    of the hub's platform: ``agent.get(HTTPTrait)``, or an ``HTTPBinding(lg)`` for a Handler that is
    no agent.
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
        mailbox_config: MailboxConfig = MailboxConfig(),
        http: HTTPBinding | None = None,
    ) -> None:
        super().__init__(lg, agent_id, handler, mailbox_config, http)
        self._bus = bus.client(agent_id)
        self._capabilities = capabilities or []
        self._metadata = metadata or {}
        self.depends_on = (bus.name,)
        self._service = self

    @property
    def name(self) -> str:
        """The service's name: the agent's id."""
        return self._agent_id

    # -------------------------------------------------------------------------
    # Service
    # -------------------------------------------------------------------------

    async def setup(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Join the bus, which registers the agent with the hub."""
        self._mailbox = Mailbox(self._lg, self._mailbox_config)  # each run's own
        self._notices: Chan[Message] = Chan(None)
        await this_task().call(self._join)

    async def run(self) -> None:
        """Serve requests until cancelled or retired, heeding the hub's broadcasts meanwhile."""
        self._lg.trace("entering external agent run loop", extra={"agent": self._agent_id})
        async with Scope(this_task()) as scope:
            scope.spawn(self._heed, name=f"heed-{self._agent_id}", target=Target.LOCAL)
            await self._mailbox.serve(self._work_on)
        if self._running:
            raise RuntimeError(f"agent {self._agent_id} is not on the bus any more")

    async def finalize(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Fail the requests that came too late, and leave the bus."""
        self._mailbox.close()
        await this_task().call(self._membership.leave, 2.0)
        self._on_stopped()

    def retire(self) -> None:
        """As Service.retire(); the request under way is answered first."""
        super().retire()
        self._mailbox.finish()

    def _join(self) -> None:
        """Register with the hub, for the bus to put requests in the mailbox."""
        request = RegisterRequest(
            agent_id=self._agent_id,
            capabilities=self._capabilities,
            metadata=self._metadata,
            http=self._http is not None,
        )
        try:
            self._membership = self._bus.join(
                request, self._mailbox.client(), self._notices, timeout=5.0, stop=self._stop
            )
        except Exception as e:
            self._lg.warning(
                "bus registration failed",
                extra={"agent": self._agent_id, "exception": e},
            )
            raise
        self._lg.info("registered on bus", extra={"agent": self._agent_id})

    def relay(self, to_agent: str, message: Request, timeout: float | None = None) -> Response:
        """Send a request to agent ``to_agent``; its response, also a failed one.

        Raises:
            TimeoutError: No response came within ``timeout`` seconds; without one, there is no limit.
            StoppedError: The caller's task was stopped meanwhile; in a handler, also as the one
                who asked has left.
            ChanClosedError: The bus has stopped.
        """
        return self._bus.submit(to_agent, message, timeout)

    # -------------------------------------------------------------------------
    # Broadcast handling
    # -------------------------------------------------------------------------

    async def _heed(self) -> None:
        """Handle each broadcast as it comes; one that fails is logged."""
        async for message in self._notices:
            try:
                self._handle_broadcast(message)
            except Exception as e:
                self._lg.warning(
                    "broadcast not handled", extra={"agent": self._agent_id, "exception": e}
                )
        # The bus has stopped, or the agent's next run has its place: the run fails, as nobody can
        # ask it
        self._mailbox.close()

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
        """Begin graceful shutdown: the hub is stopping, or has taken this agent off the bus."""
        self._lg.info(
            "shutdown notice received",
            extra={
                "agent": self._agent_id,
                "reason": notice.reason,
                "grace_secs": notice.grace_period_secs,
            },
        )
        self.request_shutdown()
