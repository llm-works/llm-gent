# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Swarm hub coordinator.

The Hub is the single coordinator for a swarm. It owns:
- Unified agent registry (membership, health, config, state)
- appinfra Services (injected agents as services, with restart policies)

It is a service itself, on the runtime of its program. It is given what it shares with the rest of
that, and ends none of it:
- the platform that its agents in this process are built on
- the program's bus: the hub asks agents of other programs over it, its own (injected) ones through
  a mailbox each. One of those with a BusTrait is on the bus too, to ask other agents and be asked
  by them

All agent operations go through the Hub: start, stop, ask, feedback.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from appinfra import DotDict
from appinfra.runtime import FlatTimeout, Scope, StoppedError, Target, this_task
from appinfra.service import RestartPolicy, Service, Services, ServiceTask

from ..bus.client import HUB
from ..bus.protocol import (
    AgentJoined,
    AgentLeft,
    ErrorRequest,
    ErrorResponse,
    FeedbackRequest,
    HeartbeatRequest,
    HeartbeatResponse,
    Message,
    RegisterRequest,
    RegisterResponse,
    Request,
    Response,
    ShutdownNotice,
    UnregisterRequest,
    UnregisterResponse,
)
from ..bus.transport import HEARTBEAT, MEMBERSHIP, ZMQCoordinatorBus
from ..core._platform import Platform
from ..core.agent import Asker, RunnableAgent
from ..runtime.service import (
    AgentService,
    BaseAgentService,
    BuiltAgentService,
    OwnPlatform,
    end_agent,
    mailbox_config_of,
    require_platform,
    spawn_agent,
    stop_agent,
    target_of,
)
from .config import Config
from .heartbeat import HeartbeatService
from .registry import AgentEntry, AgentType, Registry
from .runs import RunSpawner, RunsService


if TYPE_CHECKING:
    from appinfra.log import Logger


#: Seconds a stop waits for its turn before it ends, again if need be, the start that has it; and
#: a restart for the agent's work under way, before it looks whether it is stopped.
_TURN_SECS = 0.1

#: What the agents of other programs are told once the hub's stop has begun.
_STOPPING = "the hub is stopping"


class Hub(Asker, Service):
    """Swarm hub coordinator, an appinfra Service: spawn it once, on the Services its bus is on.

    Single entry point for all agent operations: registration, lifecycle,
    communication, and monitoring. ``bus`` and ``platform`` are the program's, which makes them as
    below and ends them after the hub. The hub does not read the bus's settings in ``config``, such
    as the port. An agent in a process of its own opens a platform there, from the config of
    ``platform``.

    Usage::

        bus = ZMQCoordinatorBus(lg, config.bus_config())
        platform = PlatformFactory(lg).with_bus(bus.link()).from_config({"llm": llm_config})
        hub = Hub(lg, config, bus, platform)  # before the bus runs
        bus.bind()
        services.spawn(bus)
        task = services.spawn(hub)
        task.wait_ready()
        hub.start_agent("my-agent", agent_config)
        answer = hub.ask("my-agent", "hello")
        hub.ask("my-agent", "and again", session=answer.session)
        hub.retire()  # stops the agents, then the hub
        task.join()
    """

    name = "hub"
    default_target = Target.LOCAL  # where who asks it is
    depends_on = (ZMQCoordinatorBus.name,)

    def __init__(
        self,
        lg: Logger,
        config: Config,
        bus: ZMQCoordinatorBus,
        platform: Platform,
        variables: dict[str, str] | None = None,
        factory_module: str = "llm_gent.agents.default",
    ) -> None:
        self._lg = lg
        self._config = config
        self._platform = platform
        self._variables = variables or {}
        self._factory_module = factory_module
        self._bus = bus
        self._client = bus.client(HUB)
        self._registry = Registry(dead_timeout=config.dead_timeout)
        self._runs = RunsService(self._registry)
        self._services: Services | None = None  # started by setup()
        # The injected agents by name, starting ones too: a token of the start each came from
        self._injected: dict[str, object] = {}
        self._on_bus: set[str] = set()  # those of them that other programs know to be on the bus
        self._turns: dict[str, threading.Lock] = {}  # by agent name
        self._ending = False  # True once the hub's stop has begun
        self._listen_on_bus()

    def _listen_on_bus(self) -> None:
        """Handle what comes for the hub; a bus that runs before refuses other programs' agents."""
        self._bus.on_request(self._handle_bus_request)
        self._bus.subscribe(HEARTBEAT, self._handle_heartbeat_response)

    @property
    def registry(self) -> Registry:
        return self._registry

    @property
    def bus(self) -> ZMQCoordinatorBus:
        return self._bus

    # =========================================================================
    # Hub lifecycle
    # =========================================================================

    def setup(self) -> None:
        """Start the hub's own services; from then on it starts agents."""
        me = this_task()
        services = Services.start(RunSpawner(me, self._registry), scope=Scope(me))
        services.spawn(self._runs)
        services.spawn(HeartbeatService(self._lg, self._bus, self._config.health_check_interval))
        self._services = services
        self._lg.info("hub started")

    def run(self) -> None:
        """Wait for the stop: the hub works on the threads of who calls it, and in its services."""
        self.stopping.wait()

    def finalize(self) -> None:
        """Stop all agents, then the hub's services; its bus and platform run on.

        Sequence:
        1. End the heartbeat service (no more challenges).
        2. Broadcast ShutdownNotice so the agents of other programs can clean up; no more join.
        3. Stop the injected agents, all at once, and clean up after each.
        4. Wait the grace period, or until every other agent has unregistered.
        5. Stop the hub's other services, and what is left of the asks.

        Takes at most ``stop_timeout``, the grace period and a few seconds.
        """
        self._end_heartbeat()
        self._ending = True  # before the notice: who joins after it would not get one
        self._broadcast_shutdown()

        self._stop_injected()
        self._await_agents_leaving()

        self._started_services().cancel(self._config.stop_timeout).join()
        self._services = None
        self._lg.info("hub stopped")

    def _stop_injected(self) -> None:
        """Stop the injected agents, all at once, and clean up after each."""
        self._stop_agent_services()
        for name in list(self._injected):
            try:
                self.stop_agent(name)  # its service has ended: cleanup only
            except KeyError:
                pass  # gone since: its start failed, or another stop has ended it
            except Exception as e:
                self._lg.warning("error stopping agent", extra={"agent": name, "exception": e})

    def _stop_agent_services(self) -> None:
        """End the injected agents' services, all at once."""
        services, timeout = self._started_services(), self._config.stop_timeout
        runs = []
        # One by one: a cancel of the Services gives each service only a share of its timeout
        for name in list(self._injected):
            try:
                runs.append(end_agent(services, name, timeout))
            except Exception as e:
                self._lg.warning("error stopping agent", extra={"agent": name, "exception": e})
        for run in runs:
            if run is not None:
                run.join()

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
        task = self._started_services().remove(HeartbeatService.NAME)
        if task is not None:
            task.join()

    def _broadcast_shutdown(self) -> None:
        """Broadcast shutdown notice to the agents of other programs."""
        notice = ShutdownNotice(
            reason=_STOPPING,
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

    def _publish_membership(self, notice: AgentJoined | AgentLeft) -> None:
        """Tell the other programs that an agent has joined the bus or left it."""
        try:
            self._bus.publish(MEMBERSHIP, notice)
        except Exception as e:
            self._lg.warning(
                "failed to publish membership notice",
                extra={"agent_id": notice.agent_id, "exception": e},
            )

    # =========================================================================
    # Agent lifecycle (injected agents)
    # =========================================================================

    def start_agent(self, name: str, config: DotDict) -> AgentEntry:
        """Start an injected agent, built from its config where its ``execution`` has it run.

        Registers the agent and spawns an AgentService with restart policy, returning once it
        can be asked: by the hub alone, unless it has a ``BusTrait``.

        Raises:
            ValueError: The name is taken: by a running agent or by the hub.
            RuntimeError: The hub is not running, or is stopping.
        """
        return self._start(name, config, lambda: self._spawn_service(name, config))

    def spawn(self, agent: RunnableAgent | Callable[[], RunnableAgent]) -> AgentEntry:
        """Start an injected agent that was built on the hub's platform, in this process.

        As :meth:`start_agent`, whatever ``execution`` its config has. The hub starts and stops it
        from here on. After a failure the same agent runs again; if ``agent`` is a function, it is
        called for each run and builds a new one.

        Raises:
            ValueError: The name is taken, or the agent was built on another platform.
            NotReadyError: The agent did not start, or has a run that outlives its stop.
        """
        if isinstance(agent, RunnableAgent):
            built = agent
            return self._start_built(built, lambda: self._once_idle(built))
        first = agent()
        try:
            return self._start_built(first, agent)
        except BaseException:
            self._discard(first)
            raise

    def _once_idle(self, agent: RunnableAgent) -> RunnableAgent:
        """*agent* for its next run, once an ask or cycle that outlives its last one has ended."""
        if agent.turn.locked():
            self._lg.warning(
                "agent still at work, restarted after that", extra={"agent": agent.name}
            )
        while not agent.turn.acquire(timeout=_TURN_SECS):
            if this_task().stop.is_set():  # else the agent would be started once the stop is over
                raise StoppedError(f"agent {agent.name} was stopped as it waited to restart")
        agent.turn.release()
        return agent

    @staticmethod
    def _discard(agent: RunnableAgent) -> None:
        """Stop an agent that nobody else has; one that is in a run is that run's to stop."""
        try:
            agent.begin_run()
        except RuntimeError:
            return
        try:
            agent.stop()
        finally:
            agent.end_run()

    def _start_built(self, first: RunnableAgent, build: Callable[[], RunnableAgent]) -> AgentEntry:
        """Start agent *first*; *build* gives the one for each later run."""
        require_platform(first, self._platform)
        name, config = first.name, first.config
        return self._start(name, config, lambda: self._spawn_built(first, build))

    def _start(self, name: str, config: DotDict, spawn: Callable[[], ServiceTask]) -> AgentEntry:
        """Start agent *name*, whose service *spawn* spawns, once its name is free and its turn."""
        self._require_free(name)  # at once: a start or stop of it under way may take long
        with self._turn(name):
            self._require_free(name)
            entry = self._start_injected(name, config, spawn)
        self._lg.info("agent started", extra={"agent": name})
        return entry

    def _start_injected(
        self, name: str, config: DotDict, spawn: Callable[[], ServiceTask]
    ) -> AgentEntry:
        """Take the name and start the agent's service; if that fails, give the name up."""
        self._injected[name] = object()  # first, so a stop of the hub ends it with the others
        if self._ending:  # and may have done so with those it knew
            del self._injected[name]
            raise RuntimeError(_STOPPING)
        entry = self._registry.claim(name, AgentType.INJECTED, config=config)
        if entry is None:  # an agent of another program has registered since
            del self._injected[name]
            raise ValueError(f"agent name {name} is taken")

        self._lg.info("starting agent...", extra={"agent": name})  # names one whose start hangs
        try:
            spawn()
        except Exception:
            self._registry.unregister(name)
            del self._injected[name]  # last: the name is another program's to take from here
            raise
        return entry

    def _turn(self, name: str) -> threading.Lock:
        """What a start or stop of agent *name* holds: they take turns."""
        return self._turns.setdefault(name, threading.Lock())

    def _require_free(self, name: str) -> None:
        """ValueError if an agent, the hub or a service of its own holds *name*."""
        if (
            name in self._injected
            or self._registry.get(name) is not None
            or name in (HUB, RunsService.name, HeartbeatService.NAME)
        ):
            raise ValueError(f"agent name {name} is taken")

    def _platform_for(self, target: Target) -> Platform | OwnPlatform:
        """What an agent is built on: the hub's platform, or one of its own in its own process."""
        if target is Target.ISOLATED:
            return OwnPlatform(self._platform.config, self._bus.link())
        return self._platform

    def _spawn_service(self, name: str, config: DotDict) -> ServiceTask:
        """Spawn the agent's AgentService with restart policy; return once it runs.

        Respects the ``execution`` config field: ``"thread"`` runs it on a thread, on the platform
        it shares with the others there, ``"process"`` (default) in a process of its own, on one of
        its own. Each run, restarts included, gets an AgentService of its own.
        """
        config["name"] = name
        target = target_of(config)

        def make(run: int) -> AgentService:
            return AgentService(
                lg=self._lg,
                agent_name=name,
                config=config,
                platform=self._platform_for(target),
                runs=self._runs.chan,
                mailbox_config=mailbox_config_of(config, self._config.mailbox),
                variables=self._variables,
                factory_module=config.get("module", self._factory_module),
            )

        return self._spawn_runs(name, make, target)

    def _spawn_built(self, first: RunnableAgent, build: Callable[[], RunnableAgent]) -> ServiceTask:
        """Spawn the service of an agent built already, as :meth:`_spawn_service` does."""

        def make(run: int) -> BuiltAgentService:
            return BuiltAgentService(
                lg=self._lg,
                agent_name=first.name,
                config=first.config,
                platform=self._platform,
                build=build if run > 0 else lambda: first,
                runs=self._runs.chan,
                mailbox_config=mailbox_config_of(first.config, self._config.mailbox),
            )

        return self._spawn_runs(first.name, make, Target.LOCAL)

    def _spawn_runs(
        self, name: str, make: Callable[[int], BaseAgentService], target: Target
    ) -> ServiceTask:
        """Spawn agent *name* with restart policy; *make* gives a run its service, from run 0 on."""
        runs = itertools.count()

        def make_next() -> BaseAgentService:
            run = next(runs)
            if run > 0:
                self._registry.increment_restart(name)
            return make(run)

        policy = RestartPolicy(
            on="failure",
            max_restarts=self._config.max_restarts,
            window=self._config.restart_window,
        )
        return spawn_agent(
            self._started_services(),
            make_next,
            target=target,
            restart=policy,
            stop_timeout=self._config.stop_timeout,
        )

    def _started_services(self) -> Services:
        """The hub's services; RuntimeError unless it runs."""
        if self._services is None:
            raise RuntimeError("the hub is not running")
        return self._services

    def stop_agent(self, name: str) -> None:
        """Stop an injected agent; a start of it that still waits fails.

        An agent started under the name after the call is left alone. Not for a signal handler, which
        calls :meth:`retire` to stop the hub: a start or stop of the agent that it has interrupted
        would never end, nor would this.

        Raises:
            KeyError: There is no agent of that name.
        """
        start = self._injected.get(name)
        if start is None:
            self._require_agent(name)  # before it gets a turn, which is kept
        turn = self._turn(name)
        while not turn.acquire(timeout=_TURN_SECS):  # a start has it until its agent runs: end that
            run = None if self._services is None else self._services.current(name)
            if self._injected.get(name) is not start:
                return  # the agent is gone (stopped, or its start failed), or was started since
            if run is not None:  # looked up before the check: no later start's
                run.cancel(FlatTimeout(self._config.stop_timeout))  # as end_agent() does
        try:
            if self._injected.get(name) is start:
                self._stop_in_turn(name, start)
        finally:
            turn.release()

    def _stop_in_turn(self, name: str, start: object | None) -> None:
        """End the service of the agent from *start* and give its name up, also if that fails.

        With no *start*, the agent is another program's: it is taken off registry and bus.
        """
        if start is None:
            self._bus.forget(self._bus.holder(name))
            if self._registry.unregister(name):
                self._publish_membership(AgentLeft(agent_id=name, reason="shutdown"))
            return
        try:
            stop_agent(self._started_services(), name, self._config.stop_timeout)
        finally:
            self._give_up_name(name)

    def _give_up_name(self, name: str) -> None:
        """Take a stopped agent off the registry."""
        entry = self._registry.get(name)
        self._registry.unregister(name)
        if entry is not None:  # not before: a restart's run could still come
            entry.activity.close()  # here, as a thread left running does not close it
        holder = self._bus.holder(name)
        if self._tell_left(name):  # it has not left by itself: killed, or a thread left running
            self._bus.forget(holder)
        self._injected.pop(name, None)  # last: the name is another program's to take from here
        self._lg.info("agent stopped", extra={"agent": name})

    def cleanup_dead_agents(self) -> list[str]:
        """Remove other programs' dead agents from registry and bus, and publish their leaving.

        The runner of one that is alive after all ends, and is not restarted.
        If its program is not connected, it runs on.
        """
        # Before the cleanup: a name it frees may be another program's at once
        holders = {a.id: self._bus.holder(a.id) for a in self._registry.list_agents()}
        dead = self._registry.cleanup_dead()
        for agent_id in dead:
            self._bus.forget(holders[agent_id])
            self._publish_membership(AgentLeft(agent_id=agent_id, reason="dead"))
        return dead

    # =========================================================================
    # Agent communication
    # =========================================================================

    def forward(
        self, name: str, request: Request, timeout: float | None = None
    ) -> Iterator[Response]:
        """As :meth:`Asker.forward`: through the agent's mailbox if it is the hub's own, else the bus.

        Raises:
            KeyError: No agent of that name is registered.
            StoppedError: The caller's task was stopped meanwhile.
        """
        entry = self._require_agent(name)
        if entry.agent_type is not AgentType.INJECTED:
            return self._client.stream(name, request, timeout)
        if (run := entry.run) is None:
            error = f"agent {name} is not running"
            return iter([Response(id=request.id, success=False, error=error, not_asked=True)])
        return run.stream(request, timeout)

    def feedback(self, name: str, message: str, timeout: float | None = None) -> None:
        """Send feedback to an agent, which takes it in turn with its other requests.

        Raises:
            KeyError: No agent of that name is registered.
            RuntimeError: As :meth:`ask` raises it.
            TimeoutError: As :meth:`ask` raises it.
            StoppedError: As :meth:`forward` raises it.
            ChanClosedError: The bus an external agent is on has stopped.
        """
        *_, resp = self.forward(name, FeedbackRequest(message=message), timeout)
        if not resp.success:
            raise RuntimeError(f"Agent {name} feedback failed: {resp.error}")

    def broadcast(self, message: Message) -> None:
        """Broadcast a message to all agents of other programs."""
        self._bus.broadcast(message)

    def publish(self, topic: str, message: Message) -> None:
        """Publish a message to a topic."""
        self._bus.publish(topic, message)

    # =========================================================================
    # Bus request handling (agent → hub)
    # =========================================================================

    def _handle_bus_request(self, request: Request, peer: bytes | None) -> Response:
        """Dispatch incoming bus requests from agents, ``peer`` being their program if not this."""
        own = peer is None
        if isinstance(request, RegisterRequest):
            return self._handle_own_join(request) if own else self._handle_register(request)
        if isinstance(request, UnregisterRequest):
            return self._handle_own_leave(request) if own else self._handle_unregister(request)
        if isinstance(request, HeartbeatRequest):
            return self._handle_heartbeat_p2p(request)
        if isinstance(request, ErrorRequest):
            return self._handle_error(request)
        return Response(id=request.id, success=False, error="unknown request type")

    def _handle_register(self, req: RegisterRequest) -> Response:
        """Handle agent registration, refused under the name of an injected agent."""
        if self._ending:
            return Response(id=req.id, success=False, error=_STOPPING)
        is_new = self._registry.get(req.agent_id) is None
        entry = None
        if req.agent_id not in self._injected:  # which holds it until its stop is done
            entry = self._registry.claim(
                req.agent_id,
                AgentType.EXTERNAL,
                capabilities=req.capabilities,
                metadata=req.metadata,
                http=req.http,
            )
        if entry is None:
            error = f"agent name {req.agent_id} is taken"
            return Response(id=req.id, success=False, error=error)
        self._lg.info(
            "agent registered",
            extra={"agent_id": req.agent_id, "capabilities": req.capabilities},
        )
        if is_new:
            self._publish_membership(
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
            self._publish_membership(AgentLeft(agent_id=req.agent_id, reason="voluntary"))
        return UnregisterResponse(id=req.id, agent_id=req.agent_id)

    def _handle_own_join(self, req: RegisterRequest) -> Response:
        """An agent of this program joins the bus: only an injected one may."""
        name = req.agent_id
        entry = self._registry.get(name)
        if entry is None or entry.agent_type is not AgentType.INJECTED:
            error = f"agent {name} is not one of the hub's"
            return Response(id=req.id, success=False, error=error)
        if name not in self._on_bus:  # else its next run joins before its last one has left
            self._on_bus.add(name)
            joined = AgentJoined(agent_id=name, agent_type=entry.agent_type.value)
            self._publish_membership(joined)
        return RegisterResponse(id=req.id, agent_id=name, registered_at=entry.registered_at)

    def _handle_own_leave(self, req: UnregisterRequest) -> UnregisterResponse:
        """An injected agent has left the bus, as a run of it ended; its entry stays."""
        self._tell_left(req.agent_id)
        return UnregisterResponse(id=req.id, agent_id=req.agent_id)

    def _tell_left(self, name: str) -> bool:
        """Tell other programs that injected agent *name* is off the bus; False if they know."""
        try:
            self._on_bus.remove(name)  # atomic: the bus and a stop of the agent may both come here
        except KeyError:
            return False
        self._publish_membership(AgentLeft(agent_id=name, reason="shutdown"))
        return True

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

    def _handle_heartbeat_response(self, message: Message) -> None:
        """Handle a heartbeat response on the heartbeat topic (agent responding to broadcast)."""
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
        insights (recent results) are not yet available. An injected agent
        sends no heartbeats: its ``last_heartbeat`` is None.
        """
        entry = self._registry.get(name)
        if entry is None:
            return []
        sends_heartbeats = entry.agent_type is AgentType.EXTERNAL
        return [
            {
                "type": "stats",
                "ticks": entry.stats.ticks,
                "errors": entry.stats.errors,
                "health": entry.health.value,
                "last_heartbeat": entry.last_heartbeat.isoformat() if sends_heartbeats else None,
                "last_run": entry.last_run.isoformat() if entry.last_run else None,
                "restart_count": entry.restart_count,
            }
        ]

    def _require_agent(self, name: str) -> AgentEntry:
        """The entry of agent *name*; KeyError unless it is registered."""
        entry = self._registry.get(name)
        if entry is None:
            raise KeyError(f"Agent not found: {name}")
        return entry
