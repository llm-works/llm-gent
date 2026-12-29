# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for writing to a mailbox that nobody works through."""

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


class TestClient:
    """What a writer is told at once."""

    async def test_a_full_mailbox_refuses(self):
        client = _client(capacity=1)
        await client.tell("fills it")

        with pytest.raises(FullError, match="1 letters wait"):
            await client.tell("one more")
        with pytest.raises(FullError):
            await client.try_ask("one more")

    async def test_a_closed_mailbox_is_gone(self):
        with pytest.raises(GoneError):
            await _closed().tell("hello")
        with pytest.raises(GoneError):
            await _closed().try_ask("hello")


class TestAnnounce:
    """An announcement goes to every mailbox that takes it."""

    async def test_it_names_those_that_missed_it(self):
        full, closed, first, last = _client(), _closed(), _client(), _client()
        await full.tell("fills it")

        missed = await announce([first, full, closed, last], "news")

        assert missed == [full, closed]

    async def test_it_raises_what_no_mailbox_is_to_blame_for(self):
        class _Broken(Client):
            async def tell(self, content):
                raise TypeError("cannot be sent")

        broken = _Broken(Chan(1), Chan(None), Config())

        with pytest.raises(TypeError, match="cannot be sent"):
            await announce([broken], "news")
