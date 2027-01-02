# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""What an ask returns, and how it is read from an agent's reply."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...bus.protocol import AskResponse


@dataclass(frozen=True)
class Answer:
    """What an ask returns: the response text and the id of the session it ran in."""

    response: str
    session: str


def answer(name: str, reply: Any) -> Answer:
    """The answer in agent ``name``'s reply to an ask.

    Raises:
        RuntimeError: The reply is a failure, or no answer to an ask.
    """
    if isinstance(reply, AskResponse):
        if not reply.success:
            raise RuntimeError(f"Agent {name} ask failed: {reply.error}")
        return Answer(response=reply.response, session=reply.session)
    raise RuntimeError(f"Agent {name} did not answer the ask: {getattr(reply, 'error', reply)}")
