# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""AgentRunner's background thread: start and stop."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from appinfra.runtime import Correlator, Latest, Runtime, StopSignal, Target, this_task

from llm_gent.bus.protocol import FeedbackRequest, Message
from llm_gent.bus.transport import WorkerBusConfig
from llm_gent.runtime.runner import AgentRunner, ManagedAgentRunner

from ..unit.test_runner import MockHandler


pytestmark = pytest.mark.integration


class _OwnLoopAgent:
    """An agent with its own run(): it sends itself a request and returns once it is served."""

    name = "own-loop"
    cycle_count = 0

    def __init__(self, channel: Correlator[Any], replies: Latest[list[Message]]) -> None:
        self.feedback: list[str] = []
        self._channel = channel
        self._replies = replies

    def run(self) -> None:
        self._channel.deliver(FeedbackRequest(message="hello"))
        self._replies.wait(lambda sent: len(sent) == 1, timeout=10.0)

    def record_feedback(self, message: str) -> None:
        self.feedback.append(message)

    def stop(self) -> None:
        pass


def _run_own_loop() -> tuple[list[str], list[str]]:
    """In a task: an agent's own loop, served by the runner; the feedback and replies."""
    replies: Latest[list[Message]] = Latest([])

    def send(message: Message, timeout: float | None) -> None:
        replies.set([*replies.get(), message])

    channel: Correlator[Any] = Correlator(
        send, key=lambda m: m.id, failed=lambda _: False, final=lambda _: True
    )
    agent = _OwnLoopAgent(channel, replies)
    runner = ManagedAgentRunner(
        lg=this_task().lg, agent=agent, bus_config=WorkerBusConfig(), stopping=StopSignal()
    )
    runner._channel = channel
    runner._run_agent_loop()  # returns once the poller task has ended
    return agent.feedback, [type(m).__name__ for m in replies.get()]


class TestManagedAgentLoop:
    """A task of the service serves requests while the agent's own run() runs."""

    @pytest.fixture
    def runtime(self, test_logger):
        rt = Runtime(test_logger)
        rt.start()
        yield rt
        rt.shutdown()

    @pytest.mark.parametrize("target", [Target.LOCAL, Target.ISOLATED])
    def test_requests_are_served_and_the_poller_ends_with_the_run(self, runtime, target):
        task = runtime.spawn(_run_own_loop, target=target)

        assert task.wait(timeout=30.0) == (["hello"], ["FeedbackResponse"])


@pytest.fixture
def ext_runner() -> AgentRunner:
    """AgentRunner for an external agent (not connected to a bus)."""
    return AgentRunner(
        lg=MagicMock(), handler=MockHandler(), agent_id="ext-agent", bus_config=WorkerBusConfig()
    )


class TestExtStartStop:
    """Tests for AgentRunner start/stop (background thread)."""

    def _blocking_run(self, runner: AgentRunner) -> None:
        """Replacement for run() that blocks until stop is requested."""
        runner._stop.wait()

    def test_start_creates_thread(self, ext_runner):
        """start() creates a background thread."""
        with patch.object(ext_runner, "run", lambda: self._blocking_run(ext_runner)):
            ext_runner.start()
            assert ext_runner._bg_thread is not None
            assert ext_runner._bg_thread.is_alive()
            ext_runner.stop()

    def test_start_raises_if_already_running(self, ext_runner):
        """start() raises if already started."""
        with patch.object(ext_runner, "run", lambda: self._blocking_run(ext_runner)):
            ext_runner.start()
            with pytest.raises(RuntimeError, match="already started"):
                ext_runner.start()
            ext_runner.stop()

    def test_stop_clears_thread(self, ext_runner):
        """stop() joins and clears the background thread."""
        with patch.object(ext_runner, "run", lambda: self._blocking_run(ext_runner)):
            ext_runner.start()
            ext_runner.stop()
            assert ext_runner._bg_thread is None

    def test_stop_without_start_is_noop(self, ext_runner):
        """stop() when not started is safe."""
        ext_runner.stop()  # Should not raise
