# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A hub with what its program gives it: a runtime, a bus and a platform."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from appinfra.log import Logger
from appinfra.runtime import Runtime
from appinfra.service import Services

from llm_gent.bus.transport import CoordinatorBusConfig, ZMQCoordinatorBus
from llm_gent.core.platform import Config as PlatformConfig
from llm_gent.core.platform import Factory as PlatformFactory
from llm_gent.hub import Hub, HubConfig

from ._ports import bind_on_a_free_port


@contextmanager
def running_hub(lg: Logger, bus_port: int) -> Iterator[Hub]:
    """A started hub whose bus is on ``bus_port``, without a shutdown grace.

    The hub stops at the end of the block, then its bus, runtime and platform.
    """
    config = HubConfig(
        bus=CoordinatorBusConfig(router_port=bus_port),
        health_check_interval=60.0,
        shutdown_grace_secs=0.0,
    )
    bus = ZMQCoordinatorBus(lg, config.bus)
    platforms, settings = PlatformFactory(lg).with_bus(bus.link()), PlatformConfig()
    with platforms.from_config(settings) as platform, Runtime(lg) as runtime:
        bus.bind()
        hub = Hub(lg, config, runtime, bus, platform, settings)
        services = Services.start(runtime)
        try:
            services.spawn(bus).wait_ready()
            hub.start()
            yield hub
        finally:
            hub.stop()
            services.cancel().join()


@contextmanager
def hub_on_a_free_port(lg: Logger) -> Iterator[tuple[Hub, int]]:
    """A :func:`running_hub`, and its bus's port."""
    with ExitStack() as stack:

        def start(port: int) -> tuple[Hub, int]:
            return stack.enter_context(running_hub(lg, port)), port

        yield bind_on_a_free_port(start)
