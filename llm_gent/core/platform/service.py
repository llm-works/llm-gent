# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The platform as a service: what a program's agents share, with the agents under it."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass

from appinfra.log import Logger
from appinfra.runtime import FlatTimeout, Target, this_task
from appinfra.service import Service, Services
from pydantic import Field

from ...bus.transport import ZMQCoordinatorBus
from ...hub import AgentEntry, Hub, HubConfig
from ..agent import RunnableAgent
from ._platform import Platform
from .config import Config
from .factory import Factory


class PlatformServiceConfig(Config):
    """The settings of a platform, and in ``hub`` those of the hub and the bus next to it.

    ``variables`` are what the ``{{VAR}}`` patterns stand for in the configs that the hub builds
    agents from.
    """

    hub: HubConfig = Field(default_factory=HubConfig)
    variables: dict[str, str] = Field(default_factory=dict)

    def platform_config(self) -> Config:
        """The platform's own part."""
        return Config(llm=self.llm, memory=self.memory)


@dataclass(frozen=True)
class _Opened:
    """What a run of the service has opened: ``services`` runs the bus and the hub."""

    platform: Platform
    services: Services
    hub: Hub


class PlatformService(Service):
    """A platform, the bus and the hub as one service, with the program's agents under it.

    :meth:`stop` ends it: the agents first, each with ``hub.stop_timeout`` to end, then what they
    use. The end of its runtime does so in the same order, but within the runtime's own time.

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

    def stop(self, reason: str = "") -> None:
        """Stop the agents, then the hub, the bus and the platform; returns once all have ended.

        Does nothing on a service that is not running.
        """
        opened = self._opened
        if opened is None:
            return
        opened.hub.stop(reason)
        self.finalize()
        self.retire()

    def setup(self) -> None:
        """Open the platform and the bus's port, then start the bus and the hub."""
        settings = self._config.platform_config()
        bus = ZMQCoordinatorBus(self._lg, self._config.hub.bus)
        platforms = Factory(self._lg).with_bus(bus.link())
        with ExitStack() as undo:  # if a step fails
            platform = undo.enter_context(platforms.from_config(settings))
            variables = self._config.variables
            hub = Hub(self._lg, self._config.hub, bus, platform, settings, variables)
            services = Services.start(this_task())
            undo.callback(lambda: services.cancel().join())
            bus.bind()
            services.spawn(bus)
            services.spawn(hub).wait_ready()
            undo.pop_all()
        self._opened = _Opened(platform, services, hub)

    def run(self) -> None:
        """Wait for the stop: the work is done in the services under this one."""
        self.stopping.wait()

    def finalize(self) -> None:
        """End what setup() has opened, unless :meth:`stop` has."""
        opened = self._opened
        if opened is None:
            return
        opened.services.cancel(FlatTimeout(self._config.hub.stop_timeout)).join()
        opened.platform.close()
        self._opened = None  # last: a stop that was interrupted can be repeated

    def _running(self) -> _Opened:
        """What this run has opened; RuntimeError before it is ready and once it has ended."""
        if self._opened is None:
            raise RuntimeError("the platform service is not running")
        return self._opened
