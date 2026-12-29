# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Agent service: an agent as a service of an appinfra ``Services``.

It runs on a thread (``Target.LOCAL``) or in a process of its own
(``Target.ISOLATED``), where setup() builds the agent.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from appinfra import DotDict
from appinfra.runtime import Chan, InboxConfig, Target, this_task
from appinfra.service import (
    DuplicateServiceError,
    RestartPolicy,
    Service,
    Services,
    ServiceTask,
)

from ..bus.client import Link
from ..core.errors import ConfigError
from ..core.platform import Factory as PlatformFactory
from ..core.platform import Platform
from ..core.traits.builtin.bus import BusTrait
from .link import RunStarted
from .runner import ManagedAgentRunner


if TYPE_CHECKING:
    from appinfra.log import Logger


def target_of(config: DotDict) -> Target:
    """Where an agent's ``execution`` setting runs it: ``thread`` here, else its own process."""
    return Target.LOCAL if config.get("execution", "process") == "thread" else Target.ISOLATED


def spawn_agent(
    services: Services,
    service: AgentService | Callable[[], AgentService],
    *,
    target: Target,
    restart: RestartPolicy | None,
    stop_timeout: float,
) -> ServiceTask:
    """Spawn an agent service on ``services`` and wait, without a limit, until it runs.

    ``service`` is the service, or a factory that makes one for each run.
    ``stop_timeout`` bounds its removal after a failed start.

    Raises:
        DuplicateServiceError: Another service holds the name; it runs on.
        NotReadyError: The agent did not run, e.g. caused by a ``SetupError``;
            it has left ``services`` by then.
    """
    task = services.spawn(service, target=target, restart=restart)
    assert task.name is not None, "a service's task is named after it"
    try:
        task.wait_ready()  # no timeout: it could not tell a slow start from a hung one
    except DuplicateServiceError:
        raise  # refused before it started: the name is another service's
    except Exception:
        stop_agent(services, task.name, stop_timeout)  # drops a restart due, too
        raise
    return task


def stop_agent(services: Services, name: str, timeout: float) -> None:
    """End agent service ``name`` for good and wait until its run has ended.

    Past ``timeout`` seconds its process is killed; a thread is left running.
    """
    # Given here, not left to the runtime's stop_timeout: the runtime may be shared
    task = services.remove(name, timeout=timeout)
    if task is not None:
        task.join()


class AgentService(Service):
    """Wraps agent creation and execution as an appinfra Service.

    ``runs`` is where a run tells the hub that it can be asked, over an Inbox with the limits
    of ``inbox_config``. An agent with a ``BusTrait`` joins the bus that ``bus`` leads to.

    Lifecycle:
    - setup(): Create platform, factory, agent, start agent, tell the hub, then join the bus if the
      agent has a BusTrait (ready after both)
    - run(): Serve the agent through its runner until the service's ``stopping`` signal is set
    - finalize(): Close the Inbox, stop the agent, close the platform
    """

    def __init__(
        self,
        lg: Logger,
        agent_name: str,
        config: DotDict,
        llm_config: Any,
        runs: Chan[RunStarted],
        inbox_config: InboxConfig,
        bus: Link,
        learn_config: Any | None = None,
        variables: dict[str, str] | None = None,
        factory_module: str = "llm_gent.agents.default",
    ) -> None:
        self._lg = lg
        self._agent_name = agent_name
        self._config = config
        self._llm_config = llm_config
        self._runs = runs
        self._inbox_config = inbox_config
        self._bus = bus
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
        """Create platform, load factory, create and start agent, tell the hub it can be asked."""
        # The run's logger: in a process of its own, the one whose records reach the parent
        self._lg = this_task().lg
        schedule_interval = self._extract_schedule()  # a bad one fails before anything is built
        platforms = PlatformFactory(self._lg).with_bus(self._bus)
        self._platform = platforms.from_config(
            {"llm": self._llm_config or {}, "memory": self._learn_config}
        )
        try:
            self._agent = self._create_agent(self._platform)
            self._agent.start()
            self._runner = ManagedAgentRunner(
                lg=self._lg,
                agent=self._agent,
                runs=self._runs,
                inbox_config=self._inbox_config,
                service=self,
                schedule_interval=schedule_interval,
            )
            self._runner.connect()  # ready once the hub knows: it can be asked
            self._join_bus(self._runner)
        except Exception:
            self._release()
            raise
        self._lg.info("agent service setup complete", extra={"agent": self._agent_name})

    def _create_agent(self, platform: Platform) -> Any:
        """The agent its factory makes of the config; ConfigError if that gives it another name."""
        agent = self._load_factory(platform).create(self._config, variables=self._variables)
        if agent.name != self._agent_name:  # another agent's, perhaps: it would be asked as that
            raise ConfigError(
                f"agent {self._agent_name} has identity.name {agent.name!r} in its config; "
                "the two must be the same"
            )
        return agent

    def _join_bus(self, runner: ManagedAgentRunner) -> None:
        """Have others ask the agent too, if it has a BusTrait; it leaves the bus as it stops."""
        bus = self._agent.get(BusTrait)
        if bus is not None:
            bus.join(runner.client(), self.stopping)

    def _release(self) -> None:
        """Disconnect the runner, stop the agent (a no-op unless it started, or once
        stopped), then close the platform."""
        self._disconnect_runner()
        if self._agent is not None:
            try:
                self._agent.stop()
            except Exception as e:
                self._lg.warning("agent stop failed", extra={"exception": e})
        self._close_platform()

    def _disconnect_runner(self) -> None:
        """End the agent's Inbox, if a runner was made; a failure is logged."""
        if self._runner is None:
            return
        try:
            self._runner.disconnect()
        except Exception as e:
            self._lg.warning(
                "runner disconnect failed", extra={"agent": self._agent_name, "exception": e}
            )

    def run(self) -> None:
        """Serve the agent through its runner until ``stopping`` is set."""
        if self._runner is None:
            raise RuntimeError("setup() must be called before run()")
        self._runner.serve()

    def finalize(self) -> None:
        """Disconnect the runner, stop the agent, then close the platform."""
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
        """Extract schedule interval from config.

        Raises:
            ValueError: An interval below 0 or past what a wait can take.
        """
        schedule = self._config.get("schedule")
        if schedule and isinstance(schedule, dict):
            interval = schedule.get("interval")
            if interval is not None:
                try:
                    value = float(interval)
                except (ValueError, TypeError):
                    return None
                # The runner waits up to an interval for a request: a longer wait is refused
                if not 0 <= value <= threading.TIMEOUT_MAX:  # NaN too
                    raise ValueError(
                        f"schedule interval must be between 0 and {threading.TIMEOUT_MAX} "
                        f"seconds, got {interval!r}"
                    )
                return value
        return None
