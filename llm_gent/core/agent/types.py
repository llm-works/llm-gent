# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""What an agent's execution returns: the result, and the session it can go on in."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Self


class Session:
    """One conversation with an agent: an ask in it knows what was said before.

    It comes with an answer (``answer.session``) or from ``agent.session()``. An agent can have
    any number of them side by side; the asks in one run one at a time.
    """

    def __init__(self, ask: Callable[..., ChatAnswer], session_id: str | None) -> None:
        """The session ``session_id`` of the agent whose ``ask`` this is; ``None`` for a new one."""
        self._ask = ask
        self._id = session_id
        self._opening = threading.Lock()

    def __repr__(self) -> str:
        """The session's id, without the agent."""
        return f"Session({self._id!r})"

    def __copy__(self) -> Self:
        """The session itself: a copy would be the same conversation."""
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """The session itself, as :meth:`__copy__`."""
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle the id alone: the agent stays in its process."""
        return Session, (_ask_without_agent, self._id)

    @property
    def id(self) -> str | None:
        """What to save, or send to another program, to go on later; ``None`` before the first ask."""
        return self._id

    def ask(self, question: str, **kwargs: Any) -> ChatAnswer:
        """Ask in this conversation; ``kwargs`` are those of the agent's ``ask``.

        Raises:
            SessionNotFoundError: The agent has no session of this id.
        """
        if self._id is None:
            with self._opening:  # of several first asks at once, one opens the session
                if self._id is None:
                    return self._open(question, kwargs)
        return self._ask(question, self._id, **kwargs)

    def _open(self, question: str, kwargs: dict[str, Any]) -> ChatAnswer:
        """The first ask, which gives the session its id."""
        answer = self._ask(question, None, **kwargs)
        self._id = answer.session.id
        return answer


def _ask_without_agent(question: str, session_id: str | None, **kwargs: Any) -> ChatAnswer:
    """The ``ask`` of a session that was pickled."""
    raise RuntimeError("a pickled session has no agent: reopen it with agent.session(session.id)")


@dataclass
class ExecutionResult:
    """Result from agent execution."""

    success: bool
    content: str
    iterations: int = 1
    tokens_used: int = 0
    latency_ms: int = 0
    trace_id: str = ""


@dataclass
class ChatAnswer(ExecutionResult):
    """What an ask returns: its result, and the session it ran in.

    ``answer.session.ask(...)`` goes on in that conversation. An agent that keeps none passes a
    new session, ``self.session()``.
    """

    session: Session = field(kw_only=True)
