# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""How an agent, or the hub, talks to the bus of its process: over Chans."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from appinfra.runtime import Chan, ChanClosedError

from .protocol import Message, Request, Response


#: The hub's own name on the bus.
HUB = "hub"


@dataclass
class Reply:
    """A response, or a chunk of one, for a caller in ``peer``, another program."""

    peer: bytes
    response: Response


@dataclass
class Call:
    """A request on its way from ``source`` to agent ``to``, and the Chan for its reply.

    ``replies`` is the caller's own Chan or, for a caller in another program
    (``peer``), the bus's. ``inbox`` is the Chan of an agent that registers.
    """

    source: str
    to: str
    request: Request
    replies: Chan[Any]
    peer: bytes | None = None
    inbox: Chan[Any] | None = None

    def answer(self, response: Response) -> None:
        """Send back a response, or a chunk of one; dropped once the caller has gone."""
        with contextlib.suppress(ChanClosedError):
            self.replies.post(response if self.peer is None else Reply(self.peer, response))

    def fail(self, error: str) -> None:
        """Answer with a failed response."""
        self.answer(Response(id=self.request.id, success=False, error=error))


@dataclass
class Publication:
    """A message ``source`` publishes on a topic."""

    source: str
    topic: str
    message: Message


@dataclass
class GaveUp:
    """The caller of request ``id`` waits for its reply no more."""

    id: str


class Client:
    """The bus as ``name``, an agent or the hub, uses it: from any thread, or a process task."""

    def __init__(self, name: str, bus: Chan[Any]) -> None:
        self.name = name
        self._bus = bus

    def submit(
        self, to: str, request: Request, timeout: float, *, inbox: Chan[Any] | None = None
    ) -> Response:
        """Send ``request`` to agent ``to``, or the ``HUB``; its response, also a failed one.

        Raises:
            TimeoutError: No response came within ``timeout`` seconds.
            ChanClosedError: The bus has stopped.
        """
        *_, response = self.stream(to, request, timeout, inbox=inbox)
        return response

    def stream(
        self, to: str, request: Request, timeout: float, *, inbox: Chan[Any] | None = None
    ) -> Iterator[Response]:
        """As :meth:`submit`, yielding each chunk of the reply; ``timeout`` bounds each wait."""
        replies: Chan[Any] = Chan(None)
        self._bus.post(Call(self.name, to, request, replies, inbox=inbox))
        final = False
        try:
            while not final:
                chunk = replies.recv(timeout)
                final = getattr(chunk, "is_final", True)
                yield chunk
        finally:
            replies.close()
            if not final:
                with contextlib.suppress(ChanClosedError):
                    self._bus.post(GaveUp(request.id))

    def publish(self, topic: str, message: Message) -> None:
        """Publish ``message``: the hub to every agent's program, an agent to the hub."""
        self._bus.post(Publication(self.name, topic, message))
