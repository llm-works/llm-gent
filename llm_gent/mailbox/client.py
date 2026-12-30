# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Writing to a mailbox: from any task of the runtime, in any process."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from functools import partial
from typing import Any

from appinfra.rate_limit import Backoff
from appinfra.runtime import Chan, ChanClosedError, Latest, this_task

from .letter import Announcement, Asked, Config, FailedError, FullError, GoneError, Outcome


class Client:
    """Writes to the mailbox it came from, in any process it is handed to.

    Every method is a coroutine. A thread runs one in a scope, so that its own stop ends the wait:
    ``with Scope(this_task()) as scope: scope.spawn(client.ask, content).wait()``.
    An asker that is cancelled, or whose process ends, has left: its request is dropped.
    """

    def __init__(self, letters: Chan[Asked | Announcement], opened: Chan[None], config: Config):
        """The client of a mailbox taking ``letters`` until ``opened`` closes."""
        self._letters = letters
        self._opened = opened
        self._config = config

    @property
    def config(self) -> Config:
        """The mailbox's limits."""
        return self._config

    async def ask(self, content: Any) -> Any:
        """Have a request answered; while the mailbox is full, back off and try again.

        Those who back off get in in no order: a later one may be first.

        Waits for the answer without a limit: ``asyncio.timeout()`` around it sets one. Called in a
        task of the runtime. Raises what :meth:`try_ask` does, but for ``FullError``.
        """
        config = self._config
        backoff = Backoff(this_task().lg, base=config.backoff_base, max_delay=config.backoff_max)
        while True:
            try:
                return await self.try_ask(content)
            except FullError:
                await self._back_off(backoff.next_delay())

    async def _back_off(self, delay: float) -> None:
        """Wait ``delay`` seconds; raises GoneError once the mailbox is closed."""
        try:
            with contextlib.suppress(TimeoutError):
                await self._opened.arecv(delay)  # nothing is sent on it: it only closes
        except ChanClosedError as e:
            raise GoneError("the mailbox is closed") from e

    async def try_ask(self, content: Any) -> Any:
        """Have a request answered, unless the mailbox is full.

        Raises:
            FullError: The mailbox is full.
            GoneError: The mailbox was closed, or its process ended, before the answer.
            FailedError: The request failed; the message says why.
            TimeoutError: It was neither accepted nor refused in time.
        """
        async with self.asking(content) as answer:
            return await answer()

    @contextlib.asynccontextmanager
    async def asking(self, content: Any) -> AsyncIterator[Callable[[], Awaitable[Any]]]:
        """As :meth:`try_ask`, in two steps: entered once the request is accepted.

        What it gives waits for the answer. Leaving the context drops an unanswered request.
        """
        asked = Asked(content, Chan(None), Chan(None))
        # One wait for both: the answer sets it, the end of either Chan closes it
        outcome: Latest[Any] = Latest(None)
        outcome.follow(asked.answer)
        try:
            unfollow = outcome.follow(self._opened)
        except ChanClosedError as e:
            raise GoneError("the mailbox's process has ended") from e
        try:
            await self._put(asked)
            yield partial(_answered, outcome)
        finally:
            unfollow()
            asked.asker.close()
            asked.answer.close()

    async def tell(self, content: Any) -> None:
        """Leave an announcement; returns once it is in the mailbox.

        Raises:
            FullError: The mailbox is full.
            GoneError: The mailbox is closed, or its process has ended.
            TimeoutError: It was neither accepted nor refused in time, and may still arrive.
        """
        await self._put(Announcement(content))

    async def _put(self, letter: Asked | Announcement) -> None:
        """Put ``letter`` in the mailbox: its process accepts it, whatever its owner is doing."""
        limit = asyncio.timeout(self._config.accept_timeout)
        try:
            async with limit:
                await self._letters.asend(letter, timeout=0)
        except ChanClosedError as e:
            raise GoneError("the mailbox is closed") from e
        except TimeoutError as e:
            if limit.expired():
                raise TimeoutError(f"not accepted in {self._config.accept_timeout} s") from e
            raise FullError(f"the mailbox is full: {self._config.capacity} letters wait") from e


async def announce(clients: Iterable[Client], content: Any) -> list[Client]:
    """Leave ``content`` in the mailbox of each of ``clients``; those that did not confirm it.

    One that is full or closed misses it: nobody waits for one. One too slow to answer may still get
    it. Any other error, as for content that cannot be sent to another process, is raised once all
    were tried: some may have it then.
    """
    to = list(clients)
    told = await asyncio.gather(*(client.tell(content) for client in to), return_exceptions=True)
    for error in told:
        if error is not None and not isinstance(error, FullError | GoneError | TimeoutError):
            raise error
    return [client for client, error in zip(to, told, strict=True) if error is not None]


async def _answered(outcome: Latest[Any]) -> Any:
    """The answer to a request, once ``outcome`` is there."""
    try:
        return _result(await outcome.awaited(_is_there))
    except ChanClosedError as e:
        raise GoneError("the mailbox is closed") from e


def _is_there(outcome: Outcome | None) -> bool:
    """Whether a request has its outcome."""
    return outcome is not None


def _result(outcome: Outcome) -> Any:
    """The answer in ``outcome``; raises FailedError if it is a failure."""
    if outcome.error is not None:
        raise FailedError(outcome.error)
    return outcome.result
