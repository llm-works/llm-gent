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


def target_of(config: DotDict) -> Target:
    """Where an agent's ``execution`` setting runs it: ``thread`` here, else its own process."""
    return Target.LOCAL if config.get("execution", "process") == "thread" else Target.ISOLATED


def spawn_agent(
    services: Services,
    service: AgentService | Callable[[], AgentService],
    *,
    target: Target,
    restart: RestartPolicy | None,
) -> ServiceTask:
    """Spawn an agent service on ``services`` and wait until it runs.

    ``service`` is the service, or a factory that makes one for each run.

    Raises:
        NotReadyError: The agent did not run, e.g. caused by a ``SetupError``,
            or ``StartTimeoutError`` past the Services' ``start_timeout``; it
            has left ``services`` by then.
    """
    task = services.spawn(service, target=target, restart=restart)
    assert task.name is not None, "a service's task is named after it"
    try:
        task.wait_ready()  # bounded by the Services' start_timeout
    except Exception:
        stop_agent(services, task.name)  # drops a restart due, too
        raise
    return task


def stop_agent(services: Services, name: str) -> None:
    """End agent service ``name`` for good and wait until its run has ended."""
    task = services.remove(name)
    if task is not None:
        # Unbounded: Services.remove() bounds no stop, and a run that ignores
        # its stop signal holds this until it returns.
        task.join()


class AgentService(Service):
    """Wraps agent creation and execution as an appinfra Service.

    Lifecycle:
    - setup(): Create platform, factory, agent, start agent
    - run(): Run the agent's runner until the service's ``stopping`` signal is set
    - finalize(): Stop the agent if run() did not, close the platform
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
        self._agent: Any = None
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
        try:
            factory = self._load_factory(self._platform)
            self._agent = factory.create(self._config, variables=self._variables)
            self._agent.start()
            self._runner = ManagedAgentRunner(
                lg=self._lg,
                agent=self._agent,
                bus_config=self._bus_config,
                stopping=self.stopping,
                schedule_interval=self._extract_schedule(),
            )
        except Exception:
            self._release()
            raise
        self._lg.info("agent service setup complete", extra={"agent": self._agent_name})

    def _release(self) -> None:
        """Stop the agent (a no-op unless it started, or once stopped), then close the platform."""
        if self._agent is not None:
            try:
                self._agent.stop()
            except Exception as e:
                self._lg.warning("agent stop failed", extra={"exception": e})
        self._close_platform()

    def run(self) -> None:
        """Run the agent runner until ``stopping`` is set."""
        if self._runner is None:
            raise RuntimeError("setup() must be called before run()")
        self._runner.run()

    def finalize(self) -> None:
        """Stop the agent, if run() did not (stopped during setup), then close the platform."""
        self._release()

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
