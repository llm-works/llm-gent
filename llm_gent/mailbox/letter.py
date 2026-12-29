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
    """No answer: the work failed or did not start, or its answer could not be sent."""


@dataclass(frozen=True)
class Config:
    """A mailbox's limits, which its clients carry with them.

    Attributes:
        capacity: Letters that may wait while one is worked on; one more finds it full. A request
            whose asker has left counts until its turn, when it is dropped.
        accept_timeout: Seconds a letter may take to be accepted, or refused.
        backoff_base: Seconds that bound the first wait of an asker who finds it full.
        backoff_max: Seconds that bound each later wait, which doubles until then.
    """

    capacity: int = 100
    accept_timeout: float = 5.0
    backoff_base: float = 0.1
    backoff_max: float = 10.0

    def __post_init__(self) -> None:
        """Refuse a limit that no mailbox can keep."""
        if self.capacity < 0:
            raise ValueError(f"capacity must be 0 or more, not {self.capacity}")
        for name in ("accept_timeout", "backoff_base", "backoff_max"):
            value = getattr(self, name)
            if not value > 0:  # nor is NaN
                raise ValueError(f"{name} must be positive, not {value}")


@dataclass(frozen=True)
class Request:
    """A letter to be answered: what its handler returns goes to the asker."""

    content: Any


@dataclass(frozen=True)
class Announcement:
    """A letter to many: each receiver decides what it means to it, and nobody waits."""

    content: Any


Handler = Callable[[Request | Announcement], Any]
"""Works on one letter: a coroutine function, or a plain one, which gets a thread meanwhile.

Work whose asker has left is cancelled. A plain function sees that in ``this_task().stop`` and
should return then: the next letter waits until it does.
"""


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
