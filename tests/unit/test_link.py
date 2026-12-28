# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for how the hub asks a run of one of its agents."""

from unittest.mock import MagicMock

import pytest
from appinfra.runtime import InboxConfig

from llm_gent.bus.protocol import AskRequest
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
