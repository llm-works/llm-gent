# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for how the hub asks a run of one of its agents."""

from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from appinfra.runtime import BacklogError, InboxConfig

from llm_gent.bus.protocol import AskProgress, AskRequest, Response
from llm_gent.runtime.link import Run


pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("pending", "error"), [(1, "agent a is busy: no more"), (0, "agent a did not answer: no more")]
)
def test_a_request_that_fails_ends_in_a_failed_response(pending, error):
    """It says that the agent is busy only if it has no room for another request."""
    client = MagicMock(pending_count=pending, config=InboxConfig(max_pending=1))
    client.stream.side_effect = RuntimeError("no more")
    request = AskRequest(question="what?")

    [last] = Run("a", client).stream(request, 5.0)

    assert (last.id, last.success, last.error) == (request.id, False, error)


def test_an_answer_read_too_slowly_ends_in_a_failed_response():
    """After the steps that came before it was cut off."""
    step = AskProgress(id="x", name="model_call", data={})

    def cut_off(*_args: object, **_kwargs: object) -> Iterator[Response]:
        yield step
        raise BacklogError("answer ended: 10 bytes of it unread")

    run = Run("a", MagicMock(stream=cut_off))
    request = AskRequest(question="what?", stream=True)

    first, last = run.stream(request, 5.0)

    assert first is step
    assert (last.id, last.success) == (request.id, False)
    assert last.error == "answer ended: 10 bytes of it unread"
