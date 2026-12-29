# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Asking agents by name: what the hub and an agent on the bus have in common."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from ..bus.protocol import AskProgress, AskRequest, Request, Response
from ..core.agent.chat import AskStep
from .answer import Answer, answer


class Asker(ABC):
    """Asks agents by name; a subclass says how a request reaches one."""

    @abstractmethod
    def forward(
        self, name: str, request: Request, timeout: float | None = None
    ) -> Iterator[Response]:
        """Send ``request`` to agent ``name``; its reply chunk by chunk, as the agent sends it.

        A streamed ask's reply is its :class:`AskProgress` chunks, then the
        response; any other reply is the response alone. While the agent is busy, the request is
        sent again later. ``timeout`` bounds the wait for each chunk; without one there is no limit.
        """

    def ask(
        self,
        name: str,
        question: str,
        session: str | None = None,
        *,
        kwargs: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Answer:
        """Ask an agent a question; its answer, and the session it ran in.

        ``session`` is one an earlier answer returned, ``None`` a new one; ``kwargs`` are
        keyword arguments of the agent's own ``ask``, passed through unread. Raises what
        :meth:`forward` does, and:

        Raises:
            KeyError: Asked through the ``Hub``: it knows no agent of that name.
            RuntimeError: The agent's response is a failure or no answer, it is not on the bus, or
                it stops, or its program is gone, before it answers.
            TimeoutError: No response came within ``timeout`` seconds, in which the request may
                have to wait for its turn. Without one, the wait has no limit.
            ChanClosedError: The bus the agent is on has stopped.
        """
        req = AskRequest(question=question, session=session, kwargs=kwargs or {})
        *_, response = self.forward(name, req, timeout)
        return answer(name, response)

    def ask_stream(
        self,
        name: str,
        question: str,
        session: str | None = None,
        *,
        kwargs: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Iterator[AskStep | Answer]:
        """Ask as :meth:`ask` does, yielding the agent's steps as it reports them, then the answer.

        ``timeout`` bounds the wait for each step, not the whole ask. Asked by its own hub, an
        agent waits while 100 steps are unread; over the bus, more are buffered.
        """
        req = AskRequest(question=question, session=session, kwargs=kwargs or {}, stream=True)
        for chunk in self.forward(name, req, timeout):
            if isinstance(chunk, AskProgress):
                yield AskStep(chunk.name, chunk.data)
            else:
                yield answer(name, chunk)
