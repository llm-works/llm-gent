# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Runtime core - orchestrates agent lifecycle via appinfra.service.

Core runs agents as services of an appinfra ``Services``.
Controller-to-agent request and reply go through each agent's ZMQ
transport and its appinfra Correlator. Pub/sub (heartbeats, broadcasts)
goes through the bus.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from appinfra.runtime import Correlator
from appinfra.service import Services

from .handle import AgentHandle, AgentInfo, State
from .handler import Answer, answer
from .service import AgentService, spawn_agent, stop_agent, target_of


if TYPE_CHECKING:
    from appinfra.log import Logger

    from ..bus.transport import WorkerBusConfig, ZMQCoordinatorBus
    from .registry import AgentRegistry


class Core:
    """Runtime core - orchestrates agent lifecycle.

    Spawns each agent as a service of ``services``, an appinfra ``Services``
    the caller owns and stops, and sends each agent requests through the
    correlator of the agent's ZMQ transport. An agent has ``stop_timeout``
    seconds to end after its stop; past them its process is killed, a thread
    left running.
    """

    def __init__(
        self,
        lg: Logger,
        services: Services,
        registry: AgentRegistry,
        llm_config: Any,
        bus: ZMQCoordinatorBus,
        bus_config: WorkerBusConfig,
        stop_timeout: float,
        learn_config: Any | None = None,
        variables: dict[str, str] | None = None,
        factory_module: str = "llm_gent.agents.default",
    ) -> None:
        self._lg = lg
        self._services = services
        self._registry = registry
        self._llm_config = llm_config
        self._bus = bus
        self._bus_config = bus_config
        self._stop_timeout = stop_timeout
        self._learn_config = learn_config
        self._variables = variables or {}
        self._factory_module = factory_module
        self._channels: dict[str, Correlator[Any]] = {}

    @property
    def registry(self) -> AgentRegistry:
        """Access the agent registry."""
        return self._registry

    def start(self, name: str) -> AgentInfo:
        """Start an agent as a service with a channel for communication.

        Args:
            name: Agent name.

        Returns:
            Updated AgentInfo.

        Raises:
            KeyError: If agent not found.
            RuntimeError: If agent already active.
        """
        handle = self._registry.get(name)
        if handle is None:
            raise KeyError(f"Agent not found: {name}")

        if handle.state in {State.STARTING, State.RUNNING, State.STOPPING}:
            raise RuntimeError(f"Agent already active: {name} (state={handle.state.value})")

        handle.state = State.STARTING
        handle.error = None

        try:
            self._start_service(handle)
            handle.state = State.RUNNING
            self._lg.debug("agent started", extra={"agent": name})
        except Exception as e:
            handle.state = State.FAILED
            handle.error = str(e)
            self._lg.error("failed to start agent", extra={"agent": name, "exception": e})

        return AgentInfo.from_handle(handle)

    def stop(self, name: str) -> AgentInfo:
        """Stop an agent service.

        Args:
            name: Agent name.

        Returns:
            Updated AgentInfo.

        Raises:
            KeyError: If agent not found.
        """
        handle = self._registry.get(name)
        if handle is None:
            raise KeyError(f"Agent not found: {name}")

        if handle.state != State.RUNNING:
            return AgentInfo.from_handle(handle)

        handle.state = State.STOPPING

        try:
            self._stop_service(name)
            handle.state = State.STOPPED
            self._lg.info("agent stopped", extra={"agent": name})
        except Exception as e:
            handle.state = State.FAILED
            handle.error = str(e)
            self._lg.warning("error stopping agent", extra={"agent": name, "exception": e})

        return AgentInfo.from_handle(handle)

    def ask(
        self,
        name: str,
        question: str,
        session: str | None = None,
        *,
        kwargs: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> Answer:
        """Ask an agent a question via the channel, in ``session`` (``None``: a new one).

        ``kwargs`` are keyword arguments of the agent's own ``ask``, passed through unread.
        """
        self._require_running(name)

        from ..bus.protocol import AskRequest

        channel = self._channels.get(name)
        if channel is None:
            raise RuntimeError(f"No channel for agent: {name}")

        req = AskRequest(question=question, session=session, kwargs=kwargs or {})
        return answer(name, channel.submit(req, timeout=timeout))

    def feedback(self, name: str, message: str, timeout: float = 30.0) -> None:
        """Send feedback to an agent via the channel."""
        self._require_running(name)

        from ..bus.protocol import FeedbackRequest

        channel = self._channels.get(name)
        if channel is None:
            raise RuntimeError(f"No channel for agent: {name}")

        resp = channel.submit(FeedbackRequest(message=message), timeout=timeout)
        if hasattr(resp, "success") and not resp.success:
            raise RuntimeError(f"Agent {name} feedback failed: {getattr(resp, 'error', 'unknown')}")

    def shutdown(self) -> None:
        """Shut down all running agents."""
        for handle in self._registry.handles():
            if handle.state == State.RUNNING:
                try:
                    self.stop(handle.name)
                except Exception as e:
                    self._lg.warning(
                        "error stopping agent during shutdown",
                        extra={"agent": handle.name, "exception": e},
                    )

    # -------------------------------------------------------------------------
    # Internal
    # -------------------------------------------------------------------------

    def _require_running(self, name: str) -> AgentHandle:
        """Get handle for a running agent."""
        handle = self._registry.get(name)
        if handle is None:
            raise KeyError(f"Agent not found: {name}")
        if handle.state != State.RUNNING:
            raise RuntimeError(f"Agent not running: {name} (state={handle.state.value})")
        return handle

    def _start_service(self, handle: AgentHandle) -> None:
        """Create ZMQ transport + channel, and spawn the AgentService; return once it runs."""
        config = handle.config
        config["name"] = handle.name

        channel = self._bus.create_agent_transport(handle.name).correlator
        self._channels[handle.name] = channel

        try:
            self._spawn_service(handle)
        except Exception:
            self._channels.pop(handle.name, None)
            channel.close()
            self._bus.remove_agent_transport(handle.name)
            raise

        self._lg.debug("agent service started", extra={"agent": handle.name})

    def _spawn_service(self, handle: AgentHandle) -> None:
        """Spawn the agent's AgentService: on a thread for ``execution: thread``,
        else in a process of its own."""
        config = handle.config

        service = AgentService(
            lg=self._lg,
            agent_name=handle.name,
            config=config,
            llm_config=self._llm_config,
            bus_config=self._bus_config,
            learn_config=self._learn_config,
            variables=self._variables,
            factory_module=config.get("module", self._factory_module),
        )
        spawn_agent(
            self._services,
            service,
            target=target_of(config),
            restart=None,
            stop_timeout=self._stop_timeout,
        )

    def _stop_service(self, name: str) -> None:
        """Stop the agent's service and clean up channel/transport.

        Always cleans up channel and transport even if the stop fails.
        Re-raises the stop's error after cleanup.
        """
        runner_error: Exception | None = None
        try:
            stop_agent(self._services, name, self._stop_timeout)
        except Exception as e:
            runner_error = e
        finally:
            channel = self._channels.pop(name, None)
            if channel is not None:
                channel.close()
            self._bus.remove_agent_transport(name)
        if runner_error is not None:
            raise runner_error
