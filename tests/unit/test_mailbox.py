# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for writing to a mailbox that nobody works through."""

import asyncio
from typing import Any

import pytest
from appinfra.runtime import Chan

from llm_gent.mailbox import Client, Config, FullError, GoneError, announce


pytestmark = pytest.mark.unit


def _client(capacity: int = 1) -> Client:
    """A client of a mailbox with room for ``capacity`` letters."""
    return Client(Chan(capacity), Chan(None), Config(capacity=capacity))


def _closed() -> Client:
    """A client of a mailbox that is closed."""
    letters: Chan = Chan(1)
    opened: Chan = Chan(None)
    letters.close()
    opened.close()
    return Client(letters, opened, Config(capacity=1))


class _Silent:
    """The letters of a mailbox whose process does not answer."""

    async def asend(self, letter, timeout):
        """Neither accept ``letter`` nor refuse it."""
        await asyncio.Event().wait()


def _silent() -> Client:
    """A client of a mailbox that does not answer in the time it is given."""
    return Client(_Silent(), Chan(None), Config(accept_timeout=0.001))


async def _try_ask(client: Client) -> Any:
    """A request that is refused, or fails the test: nobody is there to answer it."""
    return await asyncio.wait_for(client.try_ask("hello"), 10.0)


class TestConfig:
    """A wrong limit is refused where it is written."""

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("capacity", -1),
            ("accept_timeout", 0),
            ("backoff_base", 0),
            ("backoff_max", -1),
            ("backoff_max", float("nan")),
        ],
    )
    def test_a_wrong_limit_is_named(self, name, value):
        with pytest.raises(ValueError, match=f"{name} must be .*, not {value}"):
            Config(**{name: value})

    def test_a_mailbox_may_let_nothing_wait(self):
        assert Config(capacity=0).capacity == 0


class TestClient:
    """What a writer is told at once."""

    async def test_a_full_mailbox_refuses(self):
        client = _client(capacity=1)
        await client.tell("fills it")

        with pytest.raises(FullError, match="1 letters wait"):
            await client.tell("one more")
        with pytest.raises(FullError):
            await _try_ask(client)

    async def test_a_closed_mailbox_is_gone(self):
        with pytest.raises(GoneError):
            await _closed().tell("hello")
        with pytest.raises(GoneError):
            await _try_ask(_closed())

    async def test_one_that_does_not_answer_is_not_a_full_one(self):
        with pytest.raises(TimeoutError, match="not accepted"):
            await _silent().tell("hello")
        with pytest.raises(TimeoutError, match="not accepted"):
            await _try_ask(_silent())


class TestAnnounce:
    """An announcement goes to every mailbox that takes it."""

    async def test_it_names_those_that_missed_it(self):
        full, closed, silent = _client(), _closed(), _silent()
        await full.tell("fills it")

        missed = await announce([_client(), full, closed, silent, _client()], "news")

        assert missed == [full, closed, silent]

    async def test_it_raises_what_no_mailbox_is_to_blame_for(self):
        class _Broken(Client):
            async def tell(self, content):
                raise TypeError("cannot be sent")

        broken = _Broken(Chan(1), Chan(None), Config())

        with pytest.raises(TypeError, match="cannot be sent"):
            await announce([broken], "news")
