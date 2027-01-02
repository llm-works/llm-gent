# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Fixtures that several modules of integration tests use."""

from __future__ import annotations

import contextlib
from collections.abc import Callable

import pytest
from appinfra.service import Services, ServiceTask
from appinfra.testing import FakeClock

from ._zmq import send_until


@pytest.fixture
def next_run(fake_clock: FakeClock) -> Callable[[Services, ServiceTask], ServiceTask]:
    """Gives the run that follows a failed one, without the wait for the delay before it."""
    fake_clock.patch("appinfra.service.manager")

    def next_run(services: Services, failed: ServiceTask) -> ServiceTask:
        runs: list[ServiceTask | None] = []

        def spawned(wait: float) -> bool:
            # The manager reads the clock when it is asked something, as it is here
            with contextlib.suppress(TimeoutError):
                runs.append(services.current(failed.name, after=failed, timeout=wait))
            return bool(runs)

        send_until(lambda: fake_clock.sleep(1.0), spawned, timeout=30.0)
        assert runs[0] is not None, f"no run of {failed.name} follows"
        return runs[0]

    return next_run
