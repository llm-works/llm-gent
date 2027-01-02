# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""How an agent, or the hub, talks to the bus of its program: over the bus's Inbox."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import Any

from appinfra.runtime import Chan, ChanClosedError, InboxClient, StopSignal, this_task

from ..mailbox import Client as MailboxClient
from .protocol import Message, RegisterRequest, Request, Response, UnregisterRequest


#: The hub's own name on the bus.
HUB = "hub"


@dataclass
class Call:
    """A request of ``source`` to agent ``to``."""

    source: str
    to: str
    request: Request

    def failure(self, error: str, *, timed_out: bool = False, not_asked: bool = False) -> Response:
        """A failed response to it."""
        return Response(
            id=self.request.id,
            success=False,
            error=error,
            timed_out=timed_out,
            not_asked=not_asked,
        )


@dataclass
class Join(Call):
    """An agent's registration: it is on the bus for as long as its client reads the reply.

    It is asked through ``mailbox``. The bus closes ``notices`` once the agent
    is off it, or as it stops. Outside the hub's program, the hub's broadcasts
    come on it: a heartbeat or a shutdown notice then waits for no request.
    """

    mailbox: MailboxClient
    notices: Chan[Message]


@dataclass
class Publication:
    """A message ``source`` publishes on a topic."""

    source: str
    topic: str
    message: Message


def callers_stop() -> StopSignal | None:
    """The stop of the task this is called in; None outside of one."""
    try:
        return this_task().stop
    except RuntimeError:
        return None


class Membership:
    """An agent's place on the bus: until it leaves, or nothing refers to this any more."""

    def __init__(self, reply: Generator[Response], notices: Chan[Message]) -> None:
        """The place that the bus keeps while ``reply``, to the agent's Join, is open."""
        self._reply = reply
        self._notices = notices

    def leave(self, timeout: float) -> None:
        """Take the agent off the bus: what it has not answered fails.

        Waits up to ``timeout`` seconds until the hub knows; it may be away.
        """
        self._reply.close()
        with contextlib.suppress(ChanClosedError, TimeoutError):
            while True:  # past the notices it has not taken
                self._notices.recv(timeout)


class Client:
    """The bus as ``name``, an agent or the hub, uses it: from any thread, in any process."""

    def __init__(self, name: str, bus: InboxClient, publications: Chan[Any]) -> None:
        self.name = name
        self._bus = bus
        self._publications = publications

    def join(
        self,
        request: RegisterRequest,
        mailbox: MailboxClient,
        notices: Chan[Message],
        timeout: float,
        stop: StopSignal,
    ) -> Membership:
        """Put the agent on the bus, to be asked through ``mailbox``; see :class:`Join`.

        Keep the result: the agent leaves once nothing refers to it.

        Raises:
            RuntimeError: The hub refused it, or the bus stopped meanwhile.
            TimeoutError: No response came within ``timeout`` seconds.
            StoppedError: ``stop`` was set meanwhile.
            ChanClosedError: The bus has stopped.
        """
        if request.agent_id != self.name:
            raise ValueError(f"client of {self.name} cannot register {request.agent_id}")
        reply = self._reply(Join(self.name, HUB, request, mailbox, notices), timeout, stop)
        response = next(reply)
        if not response.success:
            reply.close()
            raise RuntimeError(f"registration refused: {response.error}")
        return Membership(reply, notices)

    def submit(self, to: str, request: Request, timeout: float | None) -> Response:
        """Send ``request`` to agent ``to``, or the ``HUB``; its response, also a failed one.

        While the agent is busy it is sent again later. It fails once the agent, or its program, is
        gone.

        Raises:
            TimeoutError: No response came within ``timeout`` seconds, None for no limit.
            StoppedError: The caller's task was stopped meanwhile.
            ChanClosedError: The bus has stopped.
        """
        *_, response = self.stream(to, request, timeout)
        return response

    def stream(self, to: str, request: Request, timeout: float | None) -> Iterator[Response]:
        """As :meth:`submit`, yielding each chunk of the reply; ``timeout`` bounds each wait."""
        if isinstance(request, RegisterRequest | UnregisterRequest):
            raise ValueError("an agent registers with join(), and unregisters as it leaves")
        limit = math.inf if timeout is None else timeout  # to the Inbox, None is its own default
        return self._reply(Call(self.name, to, request), limit, callers_stop())

    def _reply(self, call: Call, timeout: float, stop: StopSignal | None) -> Generator[Response]:
        """Send ``call`` to the bus, and yield its reply; the bus knows once this is closed."""
        yield from self._bus.stream(call, timeout, stop=stop)

    def publish(self, topic: str, message: Message) -> None:
        """Publish ``message``: the hub to every agent's program, an agent to the hub.

        What an agent publishes while the hub is away waits until that is back, however much it is.
        """
        self._publications.post(Publication(self.name, topic, message))


@dataclass(frozen=True)
class Link:
    """A program's bus as all of its agents reach it: from any thread, in any process."""

    bus: InboxClient
    publications: Chan[Any]

    def client(self, name: str) -> Client:
        """The bus as agent ``name`` uses it."""
        return Client(name, self.bus, self.publications)
