# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""What goes through a mailbox, its limits, and the errors an asker gets."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from appinfra.runtime import Chan


class FullError(RuntimeError):
    """The mailbox has no room for another letter now."""


class GoneError(RuntimeError):
    """The mailbox is closed, or the process it is in has ended."""


class FailedError(RuntimeError):
    """The request was worked on, and failed."""


@dataclass(frozen=True)
class Config:
    """A mailbox's limits, which its clients carry with them.

    Attributes:
        capacity: Letters that may wait while one is worked on; one more finds it full.
        accept_timeout: Seconds a letter may take to be accepted, or refused.
        backoff_base: Seconds that bound the first wait of an asker who finds it full.
        backoff_max: Seconds that bound each later wait, which doubles until then.
    """

    capacity: int = 100
    accept_timeout: float = 5.0
    backoff_base: float = 0.1
    backoff_max: float = 10.0


@dataclass(frozen=True)
class Request:
    """A letter to be answered: what its handler returns goes to the asker."""

    content: Any


@dataclass(frozen=True)
class Announcement:
    """A letter to many: each receiver decides what it means to it, and nobody waits."""

    content: Any


Handler = Callable[[Request | Announcement], Any]
"""Works on one letter: a coroutine function, or a plain one, which gets a thread meanwhile."""


@dataclass(frozen=True)
class Outcome:
    """How a request ended: with ``result``, unless ``error`` says why it failed."""

    result: Any
    error: str | None


@dataclass(frozen=True)
class Asked:
    """A request on its way: ``answer`` takes its outcome, ``asker`` closes as the asker leaves.

    Both Chans are of the asker's process, whose end closes them.
    """

    content: Any
    answer: Chan[Outcome]
    asker: Chan[None]
