# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Bus trait: an agent that has it asks other agents by name, and can be asked by them."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING

from appinfra.log import Logger
from appinfra.runtime import Chan, StopSignal

from ....bus.client import Client, Link, Membership
from ....bus.protocol import RegisterRequest, Request, Response
from ....mailbox import Client as MailboxClient
from ....runtime.asker import Asker


if TYPE_CHECKING:
    from ...agent import Agent


#: Seconds an agent that stops waits until the hub knows that it has left.
_LEAVE_SECS = 2.0


class BusTrait:
    """The bus of the platform's program, for its agents.

    A :class:`ScopedTrait`: an agent holds its own :class:`BusBinding`. An agent of a hub without
    it is not on the bus: it asks nobody, and only its hub can ask it. In another program, the
    agent's ``AgentRunner`` puts it on the bus either way, and the trait lets it ask others.

    Example:
        agent.use(BusTrait)
        answer = agent.require(BusTrait).ask("researcher", "What changed since May?")
    """

    trait_name = "bus"

    def __init__(self, link: Link) -> None:
        """The trait of the bus that ``link`` leads to."""
        self._link = link

    def bind(self, agent: Agent) -> BusBinding:
        """``agent``'s place on the bus, under its name; it can be asked once it has joined."""
        return BusBinding(agent.lg, self._link.client(agent.name))

    def on_start(self) -> None:
        """Nothing to start: the bus is a service of its program."""

    def on_stop(self) -> None:
        """Nothing to stop: the bus is a service of its program."""


class BusBinding(Asker):
    """An agent on the bus: it asks others, wherever they run, and is asked once it has joined."""

    def __init__(self, lg: Logger, client: Client) -> None:
        """The agent that ``client`` is of."""
        self._lg = lg
        self._client = client
        self._membership: Membership | None = None

    def on_start(self) -> None:
        """Nothing to start: what serves the agent's mailbox has it join."""

    def on_stop(self) -> None:
        """Leave the bus, if the agent has joined."""
        membership, self._membership = self._membership, None
        if membership is not None:
            membership.leave(_LEAVE_SECS)

    def join(self, mailbox: MailboxClient, stop: StopSignal) -> None:
        """Have others ask the agent, through ``mailbox``, until it stops.

        Raises:
            RuntimeError: The hub refused it, or the bus stopped meanwhile.
            StoppedError: ``stop`` was set meanwhile.
            ChanClosedError: The bus has stopped.
        """
        name = self._client.name
        request = RegisterRequest(agent_id=name)
        self._membership = self._client.join(request, mailbox, Chan(None), math.inf, stop)
        self._lg.info("agent joined the bus", extra={"agent": name})

    def forward(
        self, name: str, request: Request, timeout: float | None = None
    ) -> Iterator[Response]:
        """As :meth:`Asker.forward`; fails at once if agent ``name`` is not on the bus.

        Raises:
            StoppedError: The task this is called in, the agent's, was stopped meanwhile.
        """
        return self._client.stream(name, request, timeout)
