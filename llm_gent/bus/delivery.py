# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A request in an agent's mailbox, and its reply, chunk by chunk, on a Chan of the asker."""

from __future__ import annotations

import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from appinfra.runtime import Chan, ChanClosedError

from ..mailbox import Client, FullError, GoneError
from .protocol import AgentBusy, Request, RequestReceived, Response


#: Chunks of a reply that may wait to be read: with that many, the agent waits to send the next.
_MAX_UNREAD = 100


@dataclass(frozen=True)
class Delivery:
    """What an agent finds in its mailbox: a request, and where the steps of a streamed ask go."""

    request: Request
    reply: Chan[Response]


def new_reply() -> Chan[Response]:
    """A Chan for the reply to a request; it is the asker's, who reads it to its final chunk."""
    return Chan(_MAX_UNREAD)


def is_final(response: Response) -> bool:
    """False for a chunk with more of its reply to come."""
    return getattr(response, "is_final", True)


async def deliver(
    name: str, ask: Callable[[Any], Awaitable[Any]], request: Request, reply: Chan[Response]
) -> None:
    """Have agent ``name`` answer ``request``: ``reply`` gets its steps, then its response.

    ``ask`` is a method of its mailbox's client; what it raises becomes a failed response.
    """
    try:
        try:
            response = await ask(Delivery(request, reply))
        except GoneError:
            response = Response(id=request.id, success=False, error=f"agent {name} has stopped")
        except Exception as e:
            error, late = f"agent {name} did not answer: {e}", isinstance(e, TimeoutError)
            response = Response(id=request.id, success=False, error=error, timed_out=late)
        with contextlib.suppress(ChanClosedError):  # its reader has left
            await reply.asend(response)
    finally:
        reply.close()  # if this is cancelled, its reader would wait for more


async def ask_once(mailbox: Client, delivery: Delivery) -> Any:
    """Have an agent answer; its reply says once that it has the request.

    With its mailbox full, the answer is an :class:`AgentBusy`. Raises what the client's ``ask()``
    does.
    """
    request_id = delivery.request.id
    try:
        async with mailbox.asking(delivery) as answer:
            with contextlib.suppress(ChanClosedError):  # its reader has left
                await delivery.reply.asend(RequestReceived(id=request_id))
            return await answer()
    except FullError as e:
        base, limit = mailbox.config.backoff_base, mailbox.config.backoff_max
        return AgentBusy(id=request_id, error=str(e), backoff_base=base, backoff_max=limit)
