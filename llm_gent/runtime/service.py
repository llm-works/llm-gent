# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Agent service: an agent as a service of an appinfra ``Services``.

It runs on a thread (``Target.LOCAL``) or in a process of its own
(``Target.ISOLATED``), where setup() builds the agent.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from appinfra import DotDict
from appinfra.runtime import Target, this_task
from appinfra.service import RestartPolicy, Service, Services, ServiceTask

from ..core.platform import Factory as PlatformFactory
from ..core.platform import Platform
from .runner import ManagedAgentRunner


if TYPE_CHECKING:
    from appinfra.log import Logger

    from ..bus.transport import WorkerBusConfig


READY_TIMEOUT = 30.0
"""Seconds an agent service has to set up and run before its start fails."""

STOP_TIMEOUT = 30.0
"""Seconds a stopped agent service has to end before it is killed."""

KILL_TIMEOUT = 1.0
"""Seconds waited for a killed agent service to end."""


def target_of(config: DotDict) -> Target:
    """Where an agent's ``execution`` setting runs it: ``thread`` here, else its own process."""
    return Target.LOCAL if config.get("execution", "process") == "thread" else Target.ISOLATED


def spawn_agent(
    lg: Logger,
    services: Services,
    service: AgentService | Callable[[], AgentService],
    *,
    target: Target,
    restart: RestartPolicy | None,
) -> ServiceTask:
    """Spawn an agent service on ``services`` and wait until it runs.

    ``service`` is the service, or a factory that makes one for each run.

    Raises:
        NotReadyError: The agent did not run, e.g. caused by a ``SetupError``;
            it has left ``services`` by then.
        TimeoutError: It did not run within ``READY_TIMEOUT``; it has left too.
    """
    task = services.spawn(service, target=target, restart=restart)
    assert task.name is not None, "a service's task is named after it"
    try:
        task.wait_ready(READY_TIMEOUT)
    except Exception:
        stop_agent(lg, services, task.name)  # drops a restart due, too
        raise
    return task


def stop_agent(lg: Logger, services: Services, name: str) -> None:
    """End agent service ``name`` for good, killing it if it has not ended within ``STOP_TIMEOUT``."""
    task = services.remove(name)
    if task is None or task.join(STOP_TIMEOUT):
        return
    lg.warning("agent service did not stop, killing it", extra={"agent": name})
    task.kill().join(KILL_TIMEOUT)


class AgentService(Service):
    """Wraps agent creation and execution as an appinfra Service.

    Lifecycle:
    - setup(): Create platform, factory, agent, start agent
    - run(): Run the agent's runner until the service's ``stopping`` signal is set
    - finalize(): Close the platform
    """

    def __init__(
        self,
        lg: Logger,
        agent_name: str,
        config: DotDict,
        llm_config: Any,
        bus_config: WorkerBusConfig,
        learn_config: Any | None = None,
        variables: dict[str, str] | None = None,
        factory_module: str = "llm_gent.agents.default",
    ) -> None:
        self._lg = lg
        self._agent_name = agent_name
        self._config = config
        self._llm_config = llm_config
        self._bus_config = bus_config
        self._learn_config = learn_config
        self._variables = variables or {}
        self._factory_module = factory_module
        self._runner: ManagedAgentRunner | None = None
        self._platform: Platform | None = None

    @property
    def name(self) -> str:
        return self._agent_name

    def setup(self) -> None:
        """Create platform, load factory, create and start agent."""
        # The run's logger: in a process of its own, the one whose records reach the parent
        self._lg = this_task().lg
        self._platform = PlatformFactory(self._lg).from_config(
            {"llm": self._llm_config or {}, "memory": self._learn_config}
        )
        agent: Any = None
        try:
            factory = self._load_factory(self._platform)
            agent = factory.create(self._config, variables=self._variables)
            agent.start()
            self._runner = ManagedAgentRunner(
                lg=self._lg,
                agent=agent,
                bus_config=self._bus_config,
                stopping=self.stopping,
                schedule_interval=self._extract_schedule(),
            )
        except Exception:
            self._abort_setup(agent)
            raise
        self._lg.info("agent service setup complete", extra={"agent": self._agent_name})

    def _abort_setup(self, agent: Any) -> None:
        """Undo a failed setup: stop the agent (a no-op unless it started), then close the platform."""
        if agent is not None:
            try:
                agent.stop()
            except Exception as e:
                self._lg.warning("agent stop failed", extra={"exception": e})
        self._close_platform()

    def run(self) -> None:
        """Run the agent runner until ``stopping`` is set."""
        if self._runner is None:
            raise RuntimeError("setup() must be called before run()")
        self._runner.run()

    def finalize(self) -> None:
        """Close the platform once the run has ended; the runner has stopped the agent by now."""
        self._close_platform()

    def _close_platform(self) -> None:
        """Close the platform's shared clients."""
        if self._platform is not None:
            self._platform.close()
            self._platform = None

    def _load_factory(self, platform: Any) -> Any:
        """Load agent factory from module."""
        import importlib

        module = self._config.get("module", self._factory_module)
        try:
            mod = importlib.import_module(module)
            return mod.Factory(platform=platform)
        except (ImportError, AttributeError) as e:
            raise RuntimeError(f"Failed to load factory from {module}: {e}") from e

    def _extract_schedule(self) -> float | None:
        """Extract schedule interval from config."""
        schedule = self._config.get("schedule")
        if schedule and isinstance(schedule, dict):
            interval = schedule.get("interval")
            if interval is not None:
                try:
                    return float(interval)
                except (ValueError, TypeError):
                    return None
        return None
