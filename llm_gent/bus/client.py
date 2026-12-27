# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""How an agent, or the hub, talks to the bus of its process: over Chans."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from appinfra.runtime import Chan, ChanClosedError

from .protocol import Message, RegisterRequest, Request, Response


#: The hub's own name on the bus.
HUB = "hub"


@dataclass
class Mailbox:
    """The Chans the bus posts to for an agent: requests on one, the hub's broadcasts on another.

    A heartbeat or a shutdown notice then waits for no request.
    """

    requests: Chan[Any]
    broadcasts: Chan[Any]


@dataclass
class Reply:
    """A response, or a chunk of one, to the call ``call`` of another program."""

    call: str
    response: Response


@dataclass
class Call:
    """A request on its way from ``source`` to agent ``to``, and the Chan for its reply.

    ``caller`` is the id of the :class:`Client` that makes it or, for one from
    another program, that program's ZMQ identity; ``replies`` is then the
    bus's own Chan. ``mailbox`` is that of an agent that registers.
    """

    source: str
    to: str
    request: Request
    replies: Chan[Any]
    caller: str | bytes
    mailbox: Mailbox | None = None
    id: str = field(default_factory=lambda: uuid4().hex)  # the request's may be sent twice

    @property
    def peer(self) -> bytes | None:
        """The ZMQ identity of the program it comes from; None if that is this one."""
        return self.caller if isinstance(self.caller, bytes) else None

    def answer(self, response: Response) -> None:
        """Send back a response, or a chunk of one; dropped once the caller has gone."""
        with contextlib.suppress(ChanClosedError):
            self.replies.post(response if self.peer is None else Reply(self.id, response))

    def failure(self, error: str) -> Response:
        """A failed response to it."""
        return Response(id=self.request.id, success=False, error=error)


@dataclass
class Publication:
    """A message ``source`` publishes on a topic."""

    source: str
    topic: str
    message: Message


@dataclass
class Finished:
    """The caller of ``call`` has its answer, or waits for it no more."""

    call: str


class Client:
    """The bus as ``name``, an agent or the hub, uses it: from any thread, or a process task.

    An agent's name is held by the client that registered it.
    """

    def __init__(self, name: str, bus: Chan[Any]) -> None:
        self.name = name
        self.id = uuid4().hex  # also in another process, where the agent has a copy
        self._bus = bus

    def register(self, request: RegisterRequest, mailbox: Mailbox, timeout: float) -> Response:
        """Register an agent, what the bus has for it going to ``mailbox``; the hub's response.

        Raises:
            TimeoutError: No response came within ``timeout`` seconds.
            ChanClosedError: The bus has stopped.
        """
        if request.agent_id != self.name:
            raise ValueError(f"client of {self.name} cannot register {request.agent_id}")
        *_, response = self._chunks(self._call(HUB, request, mailbox), timeout)
        return response

    def submit(self, to: str, request: Request, timeout: float) -> Response:
        """Send ``request`` to agent ``to``, or the ``HUB``; its response, also a failed one.

        Raises:
            TimeoutError: No response came within ``timeout`` seconds.
            ChanClosedError: The bus has stopped.
        """
        *_, response = self.stream(to, request, timeout)
        return response

    def stream(self, to: str, request: Request, timeout: float) -> Iterator[Response]:
        """As :meth:`submit`, yielding each chunk of the reply; ``timeout`` bounds each wait."""
        if isinstance(request, RegisterRequest):
            raise ValueError("an agent registers with register(), which gives the bus its mailbox")
        return self._chunks(self._call(to, request, None), timeout)

    def _call(self, to: str, request: Request, mailbox: Mailbox | None) -> Call:
        """A call of this client, with a Chan of its own for the reply."""
        return Call(self.name, to, request, Chan(None), self.id, mailbox)

    def _chunks(self, call: Call, timeout: float) -> Iterator[Response]:
        """Make the call, and yield its reply; the bus is told once that has ended."""
        self._bus.post(call)
        final = False
        try:
            while not final:
                chunk = call.replies.recv(timeout)
                final = getattr(chunk, "is_final", True)
                yield chunk
        finally:
            call.replies.close()
            with contextlib.suppress(ChanClosedError):
                self._bus.post(Finished(call.id))

    def publish(self, topic: str, message: Message) -> None:
        """Publish ``message``: the hub to every agent's program, an agent to the hub."""
        self._bus.post(Publication(self.name, topic, message))
