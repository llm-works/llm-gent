# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A mailbox, worked through letter by letter by the task that owns it."""

from __future__ import annotations

import asyncio
import contextlib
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
    StoppedError,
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
        self._finishing = False

    def client(self) -> Client:
        """A client that writes to it."""
        return Client(self._letters, self._opened, self._config)

    def close(self) -> None:
        """Take no more letters, and fail the requests not answered yet with a ``GoneError``."""
        self._opened.close()
        self._letters.close()

    def finish(self) -> None:
        """Take no more letters, and have :meth:`serve` end once it is done with the one it is at.

        The requests that wait fail with a ``GoneError`` at once. For any thread, a handler's too.
        """
        self._finishing = True  # first: the loop looks at it once it has taken a letter
        self._letters.close()
        with contextlib.suppress(ChanClosedError):  # none is left
            while True:
                letter = self._letters.recv(timeout=0)
                if isinstance(letter, Asked):
                    letter.answer.close()

    async def serve(self, handler: Handler) -> None:
        """Have ``handler`` work on each letter, until the mailbox is closed; closes it at the end.

        The one task an idle owner needs: each letter is worked on in a task of its own.
        """
        try:
            async with Scope(this_task()) as scope:
                try:
                    _check(handler)
                    async for letter in self._letters:
                        if self._finishing:
                            break
                        if isinstance(letter, Asked):
                            await self._work(scope, handler, letter)
                        else:
                            await self._heed(scope, handler, letter)
                except asyncio.CancelledError:
                    self.close()  # before the wait for the work under way: its asker is told now
                    raise
        finally:
            self.close()  # last: an asker, once told, may cancel this task, which hides its failure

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
        try:
            work = scope.spawn(handler, Request(asked.content), target=Target.LOCAL, done=done)
        except StoppedError:
            raise  # the owner is being stopped
        except Exception as e:  # e.g. no thread is to be had now: the next letter may get one
            await self._answer(asked, Outcome(None, _describe(e)))
            return
        over.follow(done)
        try:
            ended = await over.awaited(lambda end: end is not None)
        except ChanClosedError:
            # A thread cannot be ended: given up, it would work on beside the next letter's
            limit = math.inf if work.kind is TaskKind.THREAD else None
            await work.cancel(limit).ajoin()
            return
        error = None if ended.error is None else _describe(ended.error)
        await self._answer(asked, Outcome(ended.result, error))

    async def _heed(self, scope: Scope, handler: Handler, letter: Announcement) -> None:
        """Have an announcement read; nobody waits, so a failure is logged."""
        done: Chan[TaskDone] = Chan(None)
        try:
            scope.spawn(handler, letter, target=Target.LOCAL, done=done)
        except StoppedError:
            raise  # the owner is being stopped
        except Exception as e:
            error: BaseException | None = e
        else:
            error = (await done.arecv()).error
        if error is not None:
            self._lg.warning("announcement not handled", extra={"exception": error})

    async def _answer(self, asked: Asked, outcome: Outcome) -> None:
        """Send the asker how the work ended; one that has left misses it."""
        try:
            try:
                await self._send(asked, outcome)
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
    _check(handler)  # here too, so that the lead is told, and not whoever asks first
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


def _check(handler: Handler) -> None:
    """Refuse what could answer no request."""
    if not callable(handler):
        raise TypeError(f"a handler must be callable, not {handler!r}")
    if any(map(inspect.isasyncgenfunction, (handler, type(handler).__call__))):
        raise TypeError("an async generator cannot be a handler: it answers nothing")


def _describe(error: BaseException) -> str:
    """``error`` as its asker, perhaps in another process, reads it."""
    kind = type(error).__name__
    try:
        return f"{kind}: {error}"
    except Exception:  # its __str__ fails
        return kind
