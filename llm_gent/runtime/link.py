# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""How the hub and a run of one of its agents reach each other: the run's Inbox, and Chans."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from appinfra.runtime import (
    BacklogError,
    Chan,
    ChanClosedError,
    ChanReply,
    InboxClient,
    StoppedError,
    StopSignal,
)

from ..bus.client import no_answer
from ..bus.protocol import AgentStats, Request, Response


@dataclass
class RunStarted:
    """What a run of agent ``name`` tells the hub once it can be asked, through ``client``.

    ``stats`` brings its stats as they change; it closes as the run ends, or its process dies.
    The hub answers ``accepted``.
    """

    name: str
    client: InboxClient
    stats: Chan[AgentStats]
    accepted: ChanReply[None]


class Run:
    """A run of agent ``name``, as the hub asks it."""

    def __init__(self, name: str, client: InboxClient) -> None:
        self._name = name
        self._client = client
        self._over = StopSignal()

    def end(self) -> None:
        """The run is over: what still waits for its answer fails."""
        self._over.set()

    def stream(self, request: Request, timeout: float) -> Iterator[Response]:
        """Send ``request``; its reply chunk by chunk.

        The last is a failed response if the agent is busy, the run ends first, or the chunks are
        read too slowly.

        Raises:
            TimeoutError: No chunk came within ``timeout`` seconds.
        """
        try:
            yield from self._client.stream(request, timeout, stop=self._over)
        except (StoppedError, ChanClosedError):
            yield Response(id=request.id, success=False, error=f"agent {self._name} has stopped")
        except RuntimeError as e:
            error = no_answer(self._name, self._client, e)
            yield Response(id=request.id, success=False, error=error)
        except BacklogError as e:
            yield Response(id=request.id, success=False, error=str(e))
