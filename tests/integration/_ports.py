# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Free TCP ports for tests that bind a coordinator bus or start a web server.

A port is found by binding port 0 and closing the socket, and the bus
binds it afterwards. The port comes from the ephemeral range, so in
between any outgoing connection on the machine can take it (under
parallel test runs, often enough to fail a run). Starting retries with
a fresh port when a bind finds its port in use.
"""

import contextlib
import errno
import socket
from collections.abc import Callable
from typing import TypeVar

import zmq
from appinfra.app.fastapi import StartError


T = TypeVar("T")


def free_port() -> int:
    """A port that was free a moment ago."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def serve_on_a_free_port(serve: Callable[[int], T], attempts: int = 5) -> T:
    """``serve(port)``, which starts a web server, again with a fresh port while it does not start.

    Raises:
        StartError: The last attempt's, whatever the reason.
    """
    for _ in range(attempts - 1):
        with contextlib.suppress(StartError):  # another program may have taken the port meanwhile
            return serve(free_port())
    return serve(free_port())


def bind_on_a_free_port(bind: Callable[[int], T], attempts: int = 5) -> T:
    """``bind(port)``, which builds and starts a bus, again with a fresh port while one is taken.

    One whose bind fails must leave nothing bound (as ``ZMQCoordinatorBus.bind`` does).

    Raises:
        Exception: The last attempt's, when every one found its port in use, or the first that
            failed otherwise.
    """
    for _ in range(attempts - 1):
        try:
            return bind(free_port())
        except Exception as e:
            if not _port_in_use(e):
                raise
    return bind(free_port())


def _port_in_use(error: BaseException | None) -> bool:
    """Whether ``error`` is a bus's for a port in use, or has one as its cause."""
    while error is not None:
        if isinstance(error, zmq.ZMQError) and error.errno == errno.EADDRINUSE:
            return True
        error = error.__cause__
    return False
