# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The platform as a service: what a program's agents share, with the agents under it."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass

from appinfra.log import Logger
from appinfra.runtime import (
    ChanRecv,
    FlatTimeout,
    Latest,
    StoppedError,
    Target,
    TaskDone,
    select,
    this_task,
)
from appinfra.service import Service, Services, ServiceTask
from pydantic import ConfigDict, Field

from ...bus.transport import ZMQCoordinatorBus
from ...hub import AgentEntry, Hub, HubConfig
from ..agent import RunnableAgent
from ._platform import Platform
from .config import Config
from .factory import Factory


class PlatformServiceConfig(Config):
    """The settings of a platform, and in ``hub`` those of the hub and the bus next to it.

    ``variables`` are what the ``{{VAR}}`` patterns stand for in the configs that the hub builds
    agents from. An unknown section is refused.
    """

    model_config = ConfigDict(extra="forbid")

    hub: HubConfig = Field(default_factory=HubConfig)
    variables: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True)
class _Opened:
    """What a run has opened: ``services`` runs the bus and the hub, as ``bus`` and ``hub_run``."""

    platform: Platform
    services: Services
    bus: ServiceTask
    hub: Hub
    hub_run: ServiceTask


class PlatformService(Service):
    """A platform, the bus and the hub as one service, with the program's agents under it.

    :meth:`stop` ends it: the agents first, each with ``hub.stop_timeout`` to end, then what they
    use. The end of its runtime does so in the same order, but within the runtime's own time. It
    fails, and ends the same way, if the bus or the hub ends by itself.

    Example:
        with Runtime(lg) as runtime:
            service = PlatformService(lg, PlatformServiceConfig(llm=llm_settings))
            Services.start(runtime).spawn(service).wait_ready()
            service.spawn(AgentFactory(service.platform).create("You are a writer.", name="writer"))
            print(service.hub.ask("writer", "Hello").response)
            service.stop()
    """

    name = "platform"
    default_target = Target.LOCAL  # where its agents are, and who asks them

    def __init__(self, lg: Logger, config: PlatformServiceConfig) -> None:
        self._lg = lg
        self._config = config
        self._opened: _Opened | None = None  # by setup(), until all of it has ended
        self._closed = Latest(True)  # False from a run's setup() on, until nothing is open
        self._stop_asked = False  # by stop(): a run that begins later ends at once

    @property
    def running(self) -> bool:
        """True from when the service is ready until all of it has ended."""
        return self._opened is not None

    @property
    def platform(self) -> Platform:
        """The platform, to build agents on; RuntimeError unless the service runs."""
        return self._running().platform

    @property
    def hub(self) -> Hub:
        """The hub, to ask agents through; RuntimeError unless the service runs."""
        return self._running().hub

    def spawn(self, agent: RunnableAgent | Callable[[], RunnableAgent]) -> AgentEntry:
        """Start an agent built on :attr:`platform`, or by a function for each run: ``Hub.spawn()``."""
        return self.hub.spawn(agent)

    def stop(self) -> None:
        """End the service for good: :meth:`retire`, then wait until all of it has ended.

        One that is starting, or not started yet, does not come up. Not for a signal handler, which
        calls :meth:`retire`: the code it has interrupted may be what an agent's end waits for.
        """
        self._stop_asked = True  # before the retire(), which a run that has not begun does not get
        with contextlib.suppress(RuntimeError):  # no run has begun
            self.retire()
        self._closed.wait(bool)

    def setup(self) -> None:
        """Open the platform and the bus's port, then start the bus and the hub."""
        self._closed.set(False)  # before the check: stop() waits from here on
        try:
            if self._stop_asked:
                self.retire()
                raise StoppedError()
            self._opened = self._open()
        except BaseException:
            self._closed.set(True)
            raise

    def _open(self) -> _Opened:
        """What setup() opens; if a step fails, what was opened before is closed."""
        config = self._config
        bus = ZMQCoordinatorBus(self._lg, config.hub.bus_config())
        platforms = Factory(self._lg).with_bus(bus.link())
        with ExitStack() as undo:
            platform = undo.enter_context(platforms.from_config(config))
            hub = Hub(self._lg, config.hub, bus, platform, config.variables)
            services = Services.start(this_task())
            undo.callback(lambda: services.cancel().join())
            bus.bind()
            opened = _Opened(platform, services, services.spawn(bus), hub, services.spawn(hub))
            opened.hub_run.wait_ready()
            undo.pop_all()
        return opened

    def run(self) -> None:
        """Wait for the stop; RuntimeError if the bus or the hub ends before it."""
        opened = self._running()
        with opened.bus.ended() as bus, opened.hub_run.ended() as hub:
            _, ended = select(ChanRecv(bus), ChanRecv(hub), stop=self.stopping)
        if not self.stopping.is_set():  # else the runtime's end has reached them first
            end: TaskDone = ended.wait(0)
            raise RuntimeError(f"{end.name} has ended") from end.error

    def finalize(self) -> None:
        """Stop the agents, then the hub, the bus and the platform."""
        opened = self._running()
        try:
            opened.hub.retire()  # not cancelled: its agents have a time limit of their own
            opened.hub_run.join()
            opened.services.cancel(FlatTimeout(self._config.hub.stop_timeout)).join()
            opened.platform.close()
        finally:
            self._opened = None
            self._closed.set(True)

    def _running(self) -> _Opened:
        """What this run has opened; RuntimeError before it is ready and once it has ended."""
        if self._opened is None:
            raise RuntimeError("the platform service is not running")
        return self._opened
