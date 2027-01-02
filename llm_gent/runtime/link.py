# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""How the hub and a run of one of its agents reach each other: its mailbox, and Chans."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime

from appinfra.runtime import (
    Chan,
    ChanClosedError,
    ChanRecv,
    ChanReply,
    Promise,
    Scope,
    StoppedError,
    StopSignal,
    Target,
    Task,
    TaskDone,
    select,
)

from ..bus.client import callers_stop
from ..bus.delivery import deliver, is_final, new_reply
from ..bus.protocol import AgentStats, Request, Response
from ..mailbox import Client


@dataclass(frozen=True)
class Activity:
    """What an agent has done so far: its stats, and when it completed its last cycle."""

    stats: AgentStats = field(default_factory=AgentStats)
    last_run: datetime | None = None


@dataclass
class RunStarted:
    """What a run of agent ``name`` tells the hub once it can be asked, through ``client``.

    ``activity`` brings its activity as it changes; it closes as the run ends, or its process dies.
    ``http`` says whether the agent has an ``HTTPTrait``. The hub answers ``accepted``.
    """

    name: str
    client: Client
    activity: Chan[Activity]
    http: bool
    accepted: ChanReply[None]


class Run:
    """A run of agent ``name``, as the hub asks it, with a task in ``scope`` for each request."""

    def __init__(self, name: str, client: Client, scope: Scope[Task]) -> None:
        self._name = name
        self._client = client
        self._scope = scope

    def stream(self, request: Request, timeout: float | None) -> Iterator[Response]:
        """Send ``request``, again later while the agent is busy; its reply chunk by chunk.

        The last is a failed response if the run ends first. The agent waits while too much of
        the reply is unread, and drops the request once this is closed.

        Raises:
            TimeoutError: No chunk came within ``timeout`` seconds, None for no limit.
            StoppedError: The caller's task was stopped meanwhile.
        """
        reply, stop, final = new_reply(), callers_stop(), False
        call = (deliver, self._name, self._client.ask, request, reply)
        try:
            asking = self._scope.spawn(*call, name=f"ask-{self._name}", target=Target.LOCAL)
        except StoppedError:  # the scope's, not the caller's: the hub has stopped
            yield self._stopped(request)
            return
        try:
            with asking.ended() as end:
                while not final:
                    chunk = _next_chunk(reply, end, timeout, stop)
                    final = is_final(chunk)
                    yield chunk
        except ChanClosedError:  # the hub has stopped, and so the asking
            yield self._stopped(request)
        finally:
            reply.close()
            asking.cancel()

    def _stopped(self, request: Request) -> Response:
        """What is answered in the agent's place once its run has ended."""
        return Response(id=request.id, success=False, error=f"agent {self._name} has stopped")


def _next_chunk(
    reply: Chan[Response], end: Promise[TaskDone], timeout: float | None, stop: StopSignal | None
) -> Response:
    """The next chunk of ``reply``; ChanClosedError if its task, which ``end`` is of, left none."""
    ready, received = select(ChanRecv(reply), ChanRecv(end), timeout=timeout, stop=stop)
    if ready == 1:
        reply.close()  # a task cancelled before its first step has not closed it
        return reply.recv(0)
    chunk: Response = received
    return chunk
