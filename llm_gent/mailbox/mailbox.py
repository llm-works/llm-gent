# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A mailbox, worked through letter by letter by the task that owns it."""

from __future__ import annotations

import asyncio
import inspect
import math
from dataclasses import dataclass
from typing import Any

from appinfra.log import Logger
from appinfra.runtime import (
    Chan,
    ChanClosedError,
    ChanRecv,
    Latest,
    Scope,
    Target,
    Task,
    TaskDone,
    TaskKind,
    aselect,
    this_task,
)

from .client import Client
from .letter import Announcement, Asked, Config, Handler, Outcome, Request


class Mailbox:
    """Letters for one owner: requests, each answered, and announcements.

    They wait here, in the process that made it, and are worked on one by one, in order. A request
    whose asker has left is dropped, also while it is worked on; if the asker was in another
    process, the work may start before that is known. It takes content only: whether its owner
    lives, and what it is doing, is asked of its task.

    Example:
        mailbox = Mailbox(lg, Config())
        ready.settle(mailbox.client())  # to whoever writes to it, in any process
        await mailbox.serve(handler)
    """

    def __init__(self, lg: Logger, config: Config) -> None:
        self._lg = lg
        self._config = config
        self._letters: Chan[Asked | Announcement] = Chan(config.capacity)
        # Nothing is sent on it: it closes with the mailbox, or its process, and ends every ask
        self._opened: Chan[None] = Chan(None)

    def client(self) -> Client:
        """A client that writes to it."""
        return Client(self._letters, self._opened, self._config)

    def close(self) -> None:
        """Take no more letters, and fail the requests not answered yet with a ``GoneError``."""
        self._opened.close()
        self._letters.close()

    async def serve(self, handler: Handler) -> None:
        """Have ``handler`` work on each letter, until the mailbox is closed; closes it at the end.

        The one task an idle owner needs: each letter is worked on in a task of its own.
        """
        async with Scope(this_task()) as scope:
            try:
                async for letter in self._letters:
                    if isinstance(letter, Asked):
                        await self._work(scope, handler, letter)
                    else:
                        await self._heed(scope, handler, letter)
            finally:
                self.close()  # before the wait for the work under way: its asker is told at once

    async def _work(self, scope: Scope, handler: Handler, asked: Asked) -> None:
        """Have a request answered; stop the work once its asker has left."""
        # One wait for both: the work's end sets it, the asker's leaving closes it
        over: Latest[Any] = Latest(None)
        try:
            over.follow(asked.asker)
        except ChanClosedError:
            return  # its process has ended
        if over.is_closed():
            return
        done: Chan[TaskDone] = Chan(None)
        work = scope.spawn(handler, Request(asked.content), target=Target.LOCAL, done=done)
        over.follow(done)
        try:
            ended = await over.awaited(lambda end: end is not None)
        except ChanClosedError:
            # A thread cannot be ended: given up, it would work on beside the next letter's
            limit = math.inf if work.kind is TaskKind.THREAD else None
            await work.cancel(limit).ajoin()
            return
        await self._answer(asked, ended)

    async def _heed(self, scope: Scope, handler: Handler, letter: Announcement) -> None:
        """Have an announcement read; nobody waits, so a failure is logged."""
        done: Chan[TaskDone] = Chan(None)
        scope.spawn(handler, letter, target=Target.LOCAL, done=done)
        ended = await done.arecv()
        if ended.error is not None:
            self._lg.warning("announcement not handled", extra={"exception": ended.error})

    async def _answer(self, asked: Asked, ended: TaskDone) -> None:
        """Send the asker how the work ended; one that has left misses it."""
        error = None if ended.error is None else _describe(ended.error)
        try:
            try:
                await self._send(asked, Outcome(ended.result, error))
            except (ChanClosedError, TimeoutError):
                raise
            except Exception as e:  # it cannot go to the asker's process
                await self._send(asked, Outcome(None, f"the answer cannot be sent: {_describe(e)}"))
        except (ChanClosedError, TimeoutError) as e:
            self._lg.debug("answer not taken", extra={"exception": e})

    async def _send(self, asked: Asked, outcome: Outcome) -> None:
        """Send ``outcome`` and wait until the asker's process has it, though not for long."""
        async with asyncio.timeout(self._config.accept_timeout):
            await asked.answer.asend(outcome)


@dataclass(frozen=True)
class Helper:
    """A task with a mailbox: ``client`` writes to it, ``task`` says how it is and ends it.

    The task is detached: its failure is logged, and ``task.ended()`` tells it, not an ``await``.
    """

    task: Task
    client: Client


async def spawn(
    scope: Scope, name: str, handler: Handler, config: Config, target: Target
) -> Helper:
    """Start a helper in ``scope``, which it stops with; returns once it can be written to.

    ``target`` says where it runs. In a process of its own, ``handler`` is pickled to it.

    Raises:
        RuntimeError: It did not start.
    """
    if inspect.isasyncgenfunction(handler):  # else the first letter would end the helper
        raise TypeError("an async generator function cannot be a handler: it answers nothing")
    ready: Chan[Client] = Chan(None)
    task = scope.spawn(_help, handler, config, ready, name=name, target=target)
    try:
        with task.ended() as end:
            _, first = await aselect(ChanRecv(ready), ChanRecv(end))
    except BaseException:  # cancelled: its caller gets no helper to end it with
        task.cancel()
        raise
    if first is end:
        raise RuntimeError(f"helper {name} did not start") from (await end).error
    task.detach()  # so that its failure is logged: its askers only learn that it is gone
    return Helper(task, first)


async def _help(handler: Handler, config: Config, ready: Chan[Client]) -> None:
    """A helper: makes its mailbox where it runs, so that its process's end closes it."""
    mailbox = Mailbox(this_task().lg, config)
    ready.post(mailbox.client())
    await mailbox.serve(handler)


def _describe(error: BaseException) -> str:
    """``error`` as its asker, perhaps in another process, reads it."""
    kind = type(error).__name__
    try:
        return f"{kind}: {error}"
    except Exception:  # its __str__ fails
        return kind
