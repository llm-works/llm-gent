# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The platform as a service: what a program's agents share, with the agents under it."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from types import TracebackType
from typing import Any

from appinfra.log import Logger
from appinfra.runtime import (
    ChanRecv,
    FlatTimeout,
    Latest,
    Runtime,
    StoppedError,
    Target,
    TaskDone,
    select,
    this_task,
)
from appinfra.service import NotReadyError, Service, Services, ServiceTask, SetupError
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


class RunningPlatform(Platform):
    """A platform with a hub, and agents under it, that runs until it is closed.

    ``PlatformFactory.create()`` gives one. Agents and flows are built on it as on any other, and
    :meth:`spawn` has its hub run an agent. :meth:`close`, which its block ends with, stops the
    agents, then the hub and its bus, and closes what the platform owns.

    It ends the same way if the bus or the hub ends by itself. The block then raises what it has
    failed with, in place of an error that it ended with, but not of an interrupt.
    """

    def __init__(self, service: PlatformService, lg: Logger, **parts: Any) -> None:
        """Hold the ``parts`` of a :class:`Platform`, and the service that runs them."""
        super().__init__(lg, **parts)
        self._service = service
        self._around = ExitStack()  # what create() has made to run the service, to end after it

    @property
    def running(self) -> bool:
        """True until all of it has ended."""
        return self._service.running

    @property
    def hub(self) -> Hub:
        """The hub, to ask agents through; RuntimeError once the platform has ended."""
        return self._service.hub

    def spawn(self, agent: RunnableAgent | Callable[[], RunnableAgent]) -> AgentEntry:
        """Start an agent built on this platform, or by a function for each run: ``Hub.spawn()``."""
        return self.hub.spawn(agent)

    def retire(self) -> None:
        """Have it end, without waiting for that: for a signal handler, which must not wait."""
        self._service.retire()

    def close(self) -> None:
        """Stop the agents, the hub and the bus, then close what the platform owns.

        RuntimeError on an event loop's thread, which has :meth:`aclose`.
        """
        _refuse_an_event_loop("the end", "await platform.aclose(), or async with")
        with self._around:
            self._service.stop()

    def _release(self) -> None:
        """Close what the platform owns: the last step of its service, as the agents use it."""
        super().close()

    async def aclose(self) -> None:
        """As :meth:`close`, on another thread, then the owned resources' clients of this loop."""
        await asyncio.to_thread(self.close)
        await self._aclose_owned()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the platform; raises what it has failed with."""
        self.close()
        self._raise_failure(exc)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the platform; raises what it has failed with."""
        await self.aclose()
        self._raise_failure(exc)

    def _raise_failure(self, exc: BaseException | None) -> None:
        """Raise what the platform has failed with, if so; an interrupt in flight goes on."""
        failure = self._service.failure
        if failure is not None and (exc is None or isinstance(exc, Exception)):
            raise failure


@dataclass(frozen=True)
class _Opened:
    """What a run has opened: ``services`` runs the bus and the hub, as ``bus`` and ``hub_run``."""

    platform: RunningPlatform
    services: Services
    bus: ServiceTask
    hub: Hub
    hub_run: ServiceTask


class PlatformService(Service):
    """A platform, the bus and the hub as one service, with the program's agents under it.

    For a program that runs it among services of its own; others use ``PlatformFactory.create()``.
    ``platforms`` builds the platform, which has the bus of the hub: ValueError if it has another.

    :meth:`stop` ends it: the agents first, each with ``hub.stop_timeout`` to end, then what they
    use. The end of its runtime does so in the same order, but within the runtime's own time. It
    fails, and ends the same way, if the bus or the hub ends by itself.

    Example:
        service = PlatformService(lg, PlatformServiceConfig(llm=llm_settings), PlatformFactory(lg))
        services.spawn(service).wait_ready()
        service.spawn(AgentFactory(service.platform).create("You are a writer.", name="writer"))
        print(service.hub.ask("writer", "Hello").response)
        service.stop()
    """

    name = "platform"
    default_target = Target.LOCAL  # where its agents are, and who asks them

    def __init__(self, lg: Logger, config: PlatformServiceConfig, platforms: Factory) -> None:
        if platforms._bus is not None:
            raise ValueError("a platform with a hub has the hub's bus: leave out with_bus()")
        self._lg = lg
        self._config = config
        self._platforms = platforms
        self.failure: Exception | None = None  # what ended the last run(), if not a stop
        self._opened: _Opened | None = None  # by setup(), until all of it has ended
        self._closed = Latest(True)  # False from a run's setup() on, until nothing is open
        self._stop_asked = False  # by stop(): a run that begins later ends at once

    @property
    def running(self) -> bool:
        """True from when the service is ready until all of it has ended."""
        return self._opened is not None

    @property
    def platform(self) -> RunningPlatform:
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
        self.failure = None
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
        platforms = self._platforms.with_bus(bus.link())
        with ExitStack() as undo:
            platform = platforms._build(config, partial(RunningPlatform, self))
            undo.callback(platform._release)
            hub = Hub(self._lg, config.hub, bus, platform, config.variables)
            undo.callback(bus.unbind)  # a cancel may end the bus before it runs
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
            self.failure = RuntimeError(f"{end.name} has ended")
            raise self.failure from end.error

    def finalize(self) -> None:
        """Stop the agents, then the hub, the bus and the platform."""
        opened = self._running()
        try:
            opened.hub.retire()  # not cancelled: its agents have a time limit of their own
            opened.hub_run.join()
            opened.services.cancel(FlatTimeout(self._config.hub.stop_timeout)).join()
            opened.platform._release()
        finally:
            self._opened = None
            self._closed.set(True)

    def _running(self) -> _Opened:
        """What this run has opened; RuntimeError before it is ready and once it has ended."""
        if self._opened is None:
            raise RuntimeError("the platform service is not running")
        return self._opened


def start(
    lg: Logger, config: PlatformServiceConfig, platforms: Factory, runtime: Runtime | None
) -> RunningPlatform:
    """Run a :class:`PlatformService` on ``runtime``, or on one of its own; returns its platform.

    What a failed or interrupted start has opened is closed.
    """
    _refuse_an_event_loop("the start", "asyncio.to_thread(factory.create, ...)")
    service = PlatformService(lg, config, platforms)
    with ExitStack() as around:
        on = around.enter_context(Runtime(lg)) if runtime is None else runtime
        services = Services.start(on)
        around.callback(lambda: services.cancel().join())
        with ExitStack() as undo:
            undo.callback(service.stop)
            try:
                services.spawn(service).wait_ready()
            except NotReadyError as e:
                why = _cause(e)
                raise why from why.__cause__
            platform = service.platform
            undo.pop_all()  # its close() calls the stop, once
        platform._around = around.pop_all()
    return platform


def _refuse_an_event_loop(what: str, instead: str) -> None:
    """RuntimeError on an event loop's thread, which ``what`` would block: use ``instead``."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(f"{what} of a platform would block the event loop: use {instead}")


def _cause(error: BaseException) -> BaseException:
    """What a service's start failed with, without what appinfra wraps it in."""
    while isinstance(error, NotReadyError | SetupError) and error.__cause__ is not None:
        error = error.__cause__
    return error
