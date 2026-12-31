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
    Runtime,
    StopSignal,
    Target,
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
    The hub answers ``accepted``.
    """

    name: str
    client: Client
    activity: Chan[Activity]
    accepted: ChanReply[None]


class Run:
    """A run of agent ``name``, as the hub, whose ``runtime`` it is, asks it."""

    def __init__(self, name: str, client: Client, runtime: Runtime) -> None:
        self._name = name
        self._client = client
        self._runtime = runtime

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
        asking = self._runtime.spawn(*call, name=f"ask-{self._name}", target=Target.LOCAL)
        try:
            with asking.ended() as end:
                while not final:
                    chunk = _next_chunk(reply, end, timeout, stop)
                    final = is_final(chunk)
                    yield chunk
        except ChanClosedError:  # the hub has stopped, and so the asking
            yield Response(id=request.id, success=False, error=f"agent {self._name} has stopped")
        finally:
            reply.close()
            asking.cancel()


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
