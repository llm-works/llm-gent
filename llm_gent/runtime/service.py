# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Agent service: an agent as a service of an appinfra ``Services``.

It is a coroutine, in this process (``Target.LOCAL``) or in one of its own
(``Target.ISOLATED``), where setup() builds the agent. What may block, such as
an ask or a cycle, runs on a thread meanwhile. An agent built already, which
cannot be sent to another process, runs in this one.
"""

from __future__ import annotations

import math
import threading
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from appinfra import DotDict
from appinfra.runtime import Chan, FlatTimeout, StoppedError, Target, this_task
from appinfra.service import (
    AsyncService,
    DuplicateServiceError,
    RestartPolicy,
    Services,
    ServiceTask,
)

from ..bus.client import Link
from ..core._platform import Config as PlatformConfig
from ..core._platform import Factory as PlatformFactory
from ..core._platform import Platform
from ..core.agent import RunnableAgent
from ..core.errors import ConfigError
from ..core.traits.builtin.bus import BusTrait
from ..mailbox import Config as MailboxConfig
from .link import RunStarted
from .runner import ManagedAgentRunner


if TYPE_CHECKING:
    from appinfra.log import Logger


def target_of(config: DotDict) -> Target:
    """Where an agent's ``execution`` setting runs it: ``thread`` in this process, else its own."""
    return Target.LOCAL if config.get("execution", "process") == "thread" else Target.ISOLATED


def mailbox_config_of(config: DotDict, default: MailboxConfig) -> MailboxConfig:
    """The limits of an agent's mailbox: ``default``, but for what its ``mailbox`` section sets.

    Raises:
        ConfigError: The section is wrong.
    """
    section = config.get("mailbox")
    try:
        return default if section is None else replace(default, **section)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"mailbox section: {e}") from e


def spawn_agent(
    services: Services,
    service: BaseAgentService | Callable[[], BaseAgentService],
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
    task = end_agent(services, name, timeout)
    if task is not None:
        task.join()


def end_agent(services: Services, name: str, timeout: float) -> ServiceTask | None:
    """Tell agent service ``name`` to end for good, as :func:`stop_agent` does; its run, to join."""
    # Without a limit here: remove() takes seconds only, which give the agent's work a share of them
    task = services.remove(name, timeout=math.inf)
    if task is not None:
        # Given here, not left to the runtime's stop_timeout: the runtime may be shared
        task.cancel(FlatTimeout(timeout))
    return task


@dataclass(frozen=True)
class OwnPlatform:
    """The platform an agent in a process of its own opens there: a built one cannot be sent to it.

    Its agent can use the bus that ``bus`` leads to.
    """

    config: PlatformConfig
    bus: Link

    def open(self, lg: Logger) -> Platform:
        """Build the platform, which is the caller's to close."""
        return PlatformFactory(lg).with_bus(self.bus).from_config(self.config)


class BaseAgentService(AsyncService):
    """Runs an agent as an appinfra AsyncService; a subclass says where a run's agent comes from.

    ``config`` is the agent's. ``runs`` is where a run tells the hub that it can be asked, through a
    mailbox with the limits of ``mailbox_config``.

    Lifecycle:
    - setup(): Get the agent, start it, tell the hub, then join the platform's bus if the agent has
      a BusTrait (ready after both)
    - run(): Serve the agent through its runner until the service is cancelled or retired
    - finalize(): Close the mailbox, stop the agent
    """

    def __init__(
        self,
        lg: Logger,
        agent_name: str,
        config: DotDict,
        runs: Chan[RunStarted],
        mailbox_config: MailboxConfig,
    ) -> None:
        self._lg = lg
        self._agent_name = agent_name
        self._config = config
        self._runs = runs
        self._mailbox_config = mailbox_config
        self._agent: Any = None
        self._runner: ManagedAgentRunner | None = None

    @property
    def name(self) -> str:
        return self._agent_name

    @abstractmethod
    def _make_agent(self) -> RunnableAgent:
        """The agent of this run, called on a thread; what it raises fails the run."""

    async def setup(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Get and start the agent, tell the hub it can be asked."""
        await this_task().call(self._set_up)

    async def run(self) -> None:
        """Serve the agent through its runner until cancelled or retired."""
        if self._runner is None:
            raise RuntimeError("setup() must be called before run()")
        await self._runner.serve()

    async def finalize(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Disconnect the runner, then stop the agent."""
        await this_task().call(self._release)

    def retire(self) -> None:
        """As Service.retire(); the request under way is answered first."""
        super().retire()
        if self._runner is not None:  # else its setup() ends the run, on its stop
            self._runner.finish()

    def _set_up(self) -> None:
        """setup(), on a thread: building an agent blocks."""
        # The run's logger: in a process of its own, the one whose records reach the parent
        self._lg = this_task().lg
        schedule_interval = self._extract_schedule()  # a bad one fails before anything is built
        try:
            self._agent = self._make_agent()
            if self.stopping.is_set():  # the stop may be over by now: nobody expects a start
                raise StoppedError(f"agent {self._agent_name} was stopped as it started")
            self._agent.start()
            self._runner = ManagedAgentRunner(
                lg=self._lg,
                agent=self._agent,
                runs=self._runs,
                mailbox_config=self._mailbox_config,
                service=self,
                schedule_interval=schedule_interval,
            )
            self._runner.connect()  # the hub can ask it from here on
            self._join_bus(self._runner)
        except Exception:
            self._release()
            raise
        self._lg.info("agent service setup complete", extra={"agent": self._agent_name})

    def _join_bus(self, runner: ManagedAgentRunner) -> None:
        """Have others ask the agent too, if it has a BusTrait; it leaves the bus as it stops."""
        bus = self._agent.get(BusTrait)
        if bus is not None:
            bus.join(runner.client(), self.stopping)

    def _release(self) -> None:
        """Disconnect the runner, then stop the agent (a no-op unless it started, or once stopped)."""
        self._disconnect_runner()
        if self._agent is not None:
            try:
                self._agent.stop()
            except Exception as e:
                self._lg.warning("agent stop failed", extra={"exception": e})

    def _disconnect_runner(self) -> None:
        """End the agent's mailbox, if a runner was made; a failure is logged."""
        if self._runner is None:
            return
        try:
            self._runner.disconnect()
        except Exception as e:
            self._lg.warning(
                "runner disconnect failed", extra={"agent": self._agent_name, "exception": e}
            )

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
                # The runner sleeps up to an interval, which has to be a time it can wait
                if not 0 <= value <= threading.TIMEOUT_MAX:  # NaN too
                    raise ValueError(
                        f"schedule interval must be between 0 and {threading.TIMEOUT_MAX} "
                        f"seconds, got {interval!r}"
                    )
                return value
        return None


class AgentService(BaseAgentService):
    """Runs an agent that a factory builds from its config, where the service runs.

    It is built on ``platform``, which stays its owner's to close; an :class:`OwnPlatform` is opened
    and closed here.
    """

    def __init__(
        self,
        lg: Logger,
        agent_name: str,
        config: DotDict,
        platform: Platform | OwnPlatform,
        runs: Chan[RunStarted],
        mailbox_config: MailboxConfig,
        variables: dict[str, str] | None = None,
        factory_module: str = "llm_gent.agents.default",
    ) -> None:
        super().__init__(lg, agent_name, config, runs, mailbox_config)
        self._platform = platform
        self._variables = variables or {}
        self._factory_module = factory_module
        self._opened: Platform | None = None

    def _make_agent(self) -> RunnableAgent:
        """The agent its factory makes of the config; ConfigError if that gives it another name."""
        factory = self._load_factory(self._open_platform())
        agent: RunnableAgent = factory.from_config(self._config, variables=self._variables)
        if agent.name != self._agent_name:  # another agent's, perhaps: it would be asked as that
            raise ConfigError(
                f"agent {self._agent_name} has identity.name {agent.name!r} in its config; "
                "the two must be the same"
            )
        return agent

    def _open_platform(self) -> Platform:
        """The platform given, or one of this run's own, for _release() to close."""
        if not isinstance(self._platform, OwnPlatform):
            return self._platform
        self._opened = self._platform.open(self._lg)
        return self._opened

    def _load_factory(self, platform: Any) -> Any:
        """Load agent factory from module."""
        import importlib

        module = self._config.get("module", self._factory_module)
        try:
            mod = importlib.import_module(module)
            return mod.Factory(platform=platform)
        except (ImportError, AttributeError) as e:
            raise RuntimeError(f"Failed to load factory from {module}: {e}") from e

    def _release(self) -> None:
        """As the base's, then close the platform if this run has opened it."""
        super()._release()
        if self._opened is not None:
            self._opened.close()
            self._opened = None


class BuiltAgentService(BaseAgentService):
    """Runs an agent built in this process, on ``platform``, there.

    ``build`` gives a run its agent: the same one each time, or a new one.
    """

    def __init__(
        self,
        lg: Logger,
        agent_name: str,
        config: DotDict,
        platform: Platform,
        build: Callable[[], RunnableAgent],
        runs: Chan[RunStarted],
        mailbox_config: MailboxConfig,
    ) -> None:
        super().__init__(lg, agent_name, config, runs, mailbox_config)
        self._platform = platform
        self._build = build

    def _make_agent(self) -> RunnableAgent:
        """The agent built; ValueError if it has another name or platform than the first."""
        agent = self._build()
        agent.begin_run()  # before it is this run's to stop: it may be in another, left running
        self._agent = agent  # from here on one that is refused is stopped
        require_platform(agent, self._platform)
        if agent.name != self._agent_name:
            raise ValueError(f"agent {self._agent_name} was built again as {agent.name}")
        return agent

    def _release(self) -> None:
        """As the base's, then free the agent for its next run."""
        super()._release()
        if self._agent is not None:
            self._agent.end_run()
            self._agent = None


def require_platform(agent: RunnableAgent, platform: Platform) -> None:
    """ValueError unless ``agent`` was built on ``platform``, which outlives it."""
    if agent.platform is not platform:
        raise ValueError(f"agent {agent.name} was built on another platform")
