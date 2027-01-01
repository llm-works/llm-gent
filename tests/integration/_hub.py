# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A hub with what its program gives it: a bus and a platform, on the program's runtime."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from appinfra.runtime import Runtime
from appinfra.service import Services, ServiceTask

from llm_gent.bus.transport import ZMQCoordinatorBus
from llm_gent.core.platform import Factory as PlatformFactory
from llm_gent.hub import Hub, HubConfig

from ._ports import bind_on_a_free_port


class RunningHub(Hub):
    """A hub, with the task it runs as."""

    task: ServiceTask

    def end(self) -> None:
        """End it as its program does; returns once it has ended."""
        self.retire()
        self.task.join()


@contextmanager
def running_hub(runtime: Runtime, bus_port: int) -> Iterator[RunningHub]:
    """A hub that runs on ``runtime``, its bus on ``bus_port``, without a shutdown grace.

    The hub stops at the end of the block, then its bus and platform.
    """
    config = HubConfig(
        router_port=bus_port,
        health_check_interval=60.0,
        shutdown_grace_secs=0.0,
    )
    lg = runtime.lg
    bus = ZMQCoordinatorBus(lg, config.bus_config())
    with PlatformFactory(lg).with_bus(bus.link()).from_config({}) as platform:
        bus.bind()
        hub = RunningHub(lg, config, bus, platform)
        services = Services.start(runtime)
        try:
            services.spawn(bus)
            hub.task = services.spawn(hub)
            hub.task.wait_ready()
            yield hub
            hub.end()
        finally:
            services.cancel().join()


@contextmanager
def hub_on_a_free_port(runtime: Runtime) -> Iterator[tuple[RunningHub, int]]:
    """A :func:`running_hub`, and its bus's port."""
    with ExitStack() as stack:

        def start(port: int) -> tuple[RunningHub, int]:
            return stack.enter_context(running_hub(runtime, port)), port

        yield bind_on_a_free_port(start)
