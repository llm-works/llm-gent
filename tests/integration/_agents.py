# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""An agent on a bus without a runner: the test answers what comes to its mailbox."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from appinfra.runtime import Chan, ChanClosedError, StopSignal

from llm_gent.bus.client import Membership
from llm_gent.bus.protocol import Message, RegisterRequest, Request, Response
from llm_gent.bus.transport import ZMQCoordinatorBus, ZMQWorkerBus
from llm_gent.mailbox import Client, Config
from llm_gent.mailbox.letter import Asked, Outcome


LIMIT = 10.0
"""Seconds a wait may take before the test fails."""


class HandMailbox:
    """A mailbox that the test works on: it takes each request, and answers it when it wants."""

    def __init__(self, config: Config = Config()) -> None:
        self._config = config
        self._letters: Chan[Asked] = Chan(config.capacity)
        self._opened: Chan[None] = Chan(None)

    def client(self) -> Client:
        """A client that writes to it."""
        return Client(self._letters, self._opened, self._config)

    def recv(self, timeout: float) -> tuple[Asked, Request]:
        """The next request, and the letter to answer it by."""
        asked = self._letters.recv(timeout)
        return asked, asked.content.request

    def __iter__(self) -> Iterator[tuple[Asked, Request]]:
        """Each request as it comes, until the mailbox is closed."""
        for asked in self._letters:
            yield asked, asked.content.request

    def step(self, asked: Asked, chunk: Response) -> None:
        """Send a chunk that precedes the response, once there is room for it."""
        asked.content.reply.send(chunk, LIMIT)

    def answer(self, asked: Asked, response: Response) -> None:
        """Send the response; as with a real mailbox, one who has left misses it."""
        with contextlib.suppress(ChanClosedError):
            asked.answer.send(Outcome(response, None), LIMIT)

    def has_left(self, asked: Asked) -> bool:
        """Whether who asked has left, or does within the limit."""
        try:
            asked.asker.recv(LIMIT)
        except ChanClosedError:
            return True
        except TimeoutError:
            return False
        raise AssertionError("nothing is sent on this Chan")

    def close(self) -> None:
        """Take no more requests, and fail those not answered."""
        self._opened.close()
        self._letters.close()


class BusAgent:
    """Agent ``name`` of the program whose bus is ``bus``; it leaves once nothing refers to it."""

    def __init__(
        self,
        bus: ZMQCoordinatorBus | ZMQWorkerBus,
        name: str,
        mailbox: Config = Config(),
    ) -> None:
        self.client = bus.client(name)
        self.mailbox = HandMailbox(mailbox)
        self.notices: Chan[Message] = Chan(None)
        self._membership: Membership | None = None

    def join(self, timeout: float = LIMIT, **fields: Any) -> BusAgent:
        """Register the agent, with ``fields``, and return it."""
        request = RegisterRequest(agent_id=self.client.name, **fields)
        self._membership = self.client.join(
            request, self.mailbox.client(), self.notices, timeout, StopSignal()
        )
        return self

    def leave(self, timeout: float = LIMIT) -> None:
        """Take it off the bus; the hub knows then, unless ``timeout`` passed."""
        assert self._membership is not None
        self._membership.leave(timeout)
