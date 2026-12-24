# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""spawn_agent() and stop_agent() on a real runtime."""

import threading
from collections.abc import Generator

import pytest
from appinfra.log import Logger
from appinfra.runtime import Config as RuntimeConfig
from appinfra.runtime import Runtime, Target, TaskState
from appinfra.service import Config as ServicesConfig
from appinfra.service import Service, Services

from llm_gent.runtime.service import spawn_agent, stop_agent


pytestmark = pytest.mark.integration


class _DeafService(Service):
    """Runs on past its stop, as an agent in an LLM call does, until released."""

    name = "deaf"

    def __init__(self, lg: Logger) -> None:
        self._lg = lg
        self.released = threading.Event()

    def run(self) -> None:
        self.stopping.wait()
        self.released.wait(10.0)  # runs out only if the stop limit does not hold


@pytest.fixture
def services(test_logger: Logger) -> Generator[Services, None, None]:
    """Services on a runtime whose own stop_timeout is far past any limit given here."""
    with Runtime(test_logger, RuntimeConfig(stop_timeout=3600.0)) as rt:
        yield Services.start(rt, ServicesConfig(target=Target.LOCAL))


def test_the_limit_given_bounds_the_stop_whatever_the_runtimes_own(services, test_logger):
    service = _DeafService(test_logger)
    task = spawn_agent(services, service, target=Target.LOCAL, restart=None, stop_timeout=0.05)

    try:
        stop_agent(services, "deaf", 0.05)

        assert task.state is TaskState.LOST  # given up on: a thread cannot be killed
    finally:
        service.released.set()
