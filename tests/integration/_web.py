# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A platform with a web server, on ports of its own, and requests to it."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from typing import Any, TypeVar

import httpx
from appinfra.log import Logger
from llm_infer.client import ChatClient

from llm_gent import PlatformFactory, RunningPlatform

from ._ports import bind_on_a_free_port, serve_on_a_free_port
from .test_hub import _Echo


T = TypeVar("T")


@contextmanager
def held_ask(http: httpx.Client) -> Iterator[Iterator[str]]:
    """Echo agent "a" at work on an ask until ``_Echo.release`` is set; the lines of its reply."""
    _Echo.release.clear()
    try:
        with http.stream("POST", "/agents/a/ask/stream", json={"question": "hold"}) as reply:
            lines = reply.iter_lines()
            assert next(lines) == "event: step"
            yield lines
    finally:
        _Echo.release.set()


def health(http: httpx.Client) -> int | None:
    """The status of ``/health``; None while nothing answers at the address."""
    try:
        return http.get("/health").status_code
    except httpx.TransportError:
        return None


def on_free_ports(start: Callable[[dict[str, Any], dict[str, Any]], T]) -> T:
    """``start(http, hub)``, two sections of settings, again while one of their ports is taken.

    The hub's end is not held up: no grace for the agents of other programs, 5 s for its own.
    """

    def with_web_port(web_port: int) -> T:
        def with_bus_port(bus_port: int) -> T:
            hub = {"router_port": bus_port, "stop_timeout": 5.0, "shutdown_grace_secs": 0.0}
            return start({"host": "127.0.0.1", "port": web_port}, hub)

        return bind_on_a_free_port(with_bus_port)

    return serve_on_a_free_port(with_web_port)


@contextmanager
def served_platform(
    lg: Logger,
    llm: ChatClient | None = None,
    memory: Mapping[str, Any] | None = None,
    **http: Any,
) -> Iterator[tuple[RunningPlatform, str]]:
    """A platform that runs, and the URL it is served at; ``http`` has more of its web settings."""
    factory = PlatformFactory(lg) if llm is None else PlatformFactory(lg).with_llm(llm)
    with ExitStack() as stack:

        def start(web: dict[str, Any], hub: dict[str, Any]) -> tuple[RunningPlatform, str]:
            platform = factory.create({"hub": hub, "http": web | http, "memory": memory})
            return stack.enter_context(platform), f"http://127.0.0.1:{web['port']}"

        yield on_free_ports(start)
