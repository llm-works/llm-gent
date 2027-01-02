# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for agent runners (ManagedAgentRunner and AgentRunner)."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from appinfra.runtime import ChanClosedError, StoppedError, StopSignal, Target
from appinfra.service import Service

from llm_gent.agents.default import ChatAgent
from llm_gent.bus.delivery import Delivery, new_reply
from llm_gent.bus.protocol import (
    AgentStats,
    AskProgress,
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    HeartbeatRequest,
    HeartbeatResponse,
    HTTPRequest,
    HTTPResponse,
    RegisterRequest,
    Request,
    Response,
    ShutdownNotice,
    ShutdownRequest,
    ShutdownResponse,
)
from llm_gent.bus.transport import HEARTBEAT
from llm_gent.core.agent import Answer, AskStep, ChatAnswer, OnAskStep, Session
from llm_gent.core.traits import HTTPBinding
from llm_gent.mailbox import Announcement, GoneError
from llm_gent.mailbox import Client as MailboxClient
from llm_gent.mailbox import Config as MailboxConfig
from llm_gent.mailbox import Request as Letter
from llm_gent.runtime import Handler
from llm_gent.runtime.runner import AgentHandler, AgentRunner, ManagedAgentRunner


pytestmark = pytest.mark.unit


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_agent():
    """Create mock agent."""
    agent = MagicMock()
    agent.name = "test-agent"
    agent.cycle_count = 0
    return agent


@pytest.fixture
def chat_agent():
    """A mock agent with chat."""
    agent = MagicMock(spec=ChatAgent)
    agent.name = "test-agent"
    return agent


def _answer(content: str, session_id: str | None) -> ChatAnswer:
    """What an agent returns from an ask."""
    return ChatAnswer(success=True, content=content, session=Session(MagicMock(), session_id))


@pytest.fixture
def bus():
    """The bus of an external runner's program."""
    return MagicMock()


@pytest.fixture
def task():
    """this_task(), patched: the task a runner runs on, which calls a function where it is."""

    async def call(fn: Any, *args: Any) -> Any:
        return fn(*args)

    with patch("llm_gent.runtime.runner.this_task") as this_task:
        this_task.return_value.stop = StopSignal()
        this_task.return_value.call = call
        yield this_task.return_value


class StubService(Service):
    """A service whose run has begun, on no runtime; it notes that it was retired."""

    name = "stub"

    def __init__(self) -> None:
        self.stopping = StopSignal()
        self.retired = False

    def run(self) -> None:
        """Nothing: the tests drive the runner themselves."""

    def retire(self) -> None:
        self.retired = True
        self.stopping.set()


def _managed(agent: Any, **kwargs: Any) -> ManagedAgentRunner:
    """A ManagedAgentRunner of ``agent`` whose hub is a mock; ``kwargs`` override its arguments."""
    defaults = {"runs": MagicMock(), "mailbox_config": MailboxConfig(), "service": StubService()}
    return ManagedAgentRunner(lg=MagicMock(), agent=agent, **(defaults | kwargs))


@pytest.fixture
def managed_runner(mock_agent):
    """Create ManagedAgentRunner (its hub not told yet)."""
    return _managed(mock_agent)


def _handle(runner: AgentRunner | ManagedAgentRunner, request: Request) -> Response:
    """The runner's response to ``request``; what precedes it goes nowhere."""
    return runner._handle_request(request, MagicMock())


class MockHandler:
    """Test handler implementation."""

    def __init__(self) -> None:
        self.ask_response = "test answer"
        self.ask_steps: list[AskStep] = []
        self.ask_calls: list[str] = []
        self.feedback_calls: list[str] = []
        self.shutdown_called = False

    def on_ask(
        self,
        question: str,
        session: str | None,
        kwargs: dict[str, Any],
        on_step: OnAskStep | None,
    ) -> Answer:
        self.ask_calls.append(question)
        for step in self.ask_steps:
            assert on_step is not None
            on_step(step)
        return Answer(response=self.ask_response, session=session or "s-new")

    def on_feedback(self, message: str) -> None:
        self.feedback_calls.append(message)

    def on_shutdown(self) -> None:
        self.shutdown_called = True


@pytest.fixture
def handler():
    return MockHandler()


@pytest.fixture
def ext_runner(handler, bus):
    """Create AgentRunner for external agents (not connected to bus), as its run begins."""
    lg = MagicMock()
    runner = AgentRunner(
        lg=lg,
        handler=handler,
        agent_id="ext-agent",
        bus=bus,
        capabilities=["search", "summarize"],
        metadata={"version": "1.0"},
    )
    runner.stopping = StopSignal()  # appinfra sets it as a run begins
    runner.retire = MagicMock(side_effect=runner.stopping.set)  # works in a run only
    return runner


# =============================================================================
# Handler protocol
# =============================================================================


class TestHandlerProtocol:
    """Tests for Handler protocol compliance."""

    def test_mock_handler_is_handler(self, handler):
        """MockHandler satisfies Handler protocol."""
        assert isinstance(handler, Handler)

    def test_object_not_handler(self):
        """Arbitrary object does not satisfy Handler protocol."""
        assert not isinstance(object(), Handler)

    def test_partial_impl_not_handler(self):
        """Class with only some methods does not satisfy Handler."""

        class Partial:
            def on_ask(self, question: str) -> str:
                return ""

        assert not isinstance(Partial(), Handler)


# =============================================================================
# AgentHandler adapter
# =============================================================================


class TestAgentHandler:
    """Tests for the AgentHandler adapter that wraps Agent as Handler."""

    def test_on_ask_delegates_to_agent(self, chat_agent):
        """on_ask calls agent.ask() in the session, with its kwargs, and answers."""
        chat_agent.ask.return_value = _answer("hello", "s-1")
        on_step = MagicMock()

        result = AgentHandler(chat_agent).on_ask("question?", "s-1", {"job": "j-1"}, on_step)

        assert result == Answer(response="hello", session="s-1")
        chat_agent.ask.assert_called_once_with("question?", "s-1", on_step=on_step, job="j-1")

    def test_an_answer_whose_session_has_no_id_names_none(self, chat_agent):
        chat_agent.ask.return_value = _answer("hello", None)

        result = AgentHandler(chat_agent).on_ask("question?", None, {}, None)

        assert result == Answer(response="hello", session="")

    def test_an_agent_without_chat_is_refused(self, mock_agent):
        with pytest.raises(TypeError, match="agent test-agent has no chat"):
            AgentHandler(mock_agent).on_ask("question?", None, {}, None)
        mock_agent.ask.assert_not_called()

    def test_on_feedback_delegates_to_agent(self, mock_agent):
        """on_feedback calls agent.record_feedback()."""
        adapter = AgentHandler(mock_agent)

        adapter.on_feedback("good job")

        mock_agent.record_feedback.assert_called_once_with("good job")

    def test_on_shutdown_is_noop(self, mock_agent):
        """on_shutdown does nothing (runner handles shutdown via stop event)."""
        adapter = AgentHandler(mock_agent)
        adapter.on_shutdown()  # Should not raise


# =============================================================================
# BaseAgentRunner (tested via AgentRunner)
# =============================================================================


class TestRunningProperty:
    """Tests for the _running property."""

    def test_running_true_initially(self, ext_runner):
        """Runner is not stopped initially (its signal is not set)."""
        assert ext_runner._running is True

    def test_running_false_once_shut_down(self, ext_runner):
        ext_runner.request_shutdown()
        assert ext_runner._running is False


# =============================================================================
# Broadcast handling (AgentRunner)
# =============================================================================


class TestBroadcastHandling:
    """Tests for _handle_broadcast dispatch in AgentRunner."""

    def test_heartbeat_dispatches_to_respond(self, ext_runner):
        """HeartbeatRequest dispatches to _respond_heartbeat."""
        ext_runner._bus = MagicMock()
        req = HeartbeatRequest(round_id="r1")

        ext_runner._handle_broadcast(req)

        ext_runner._bus.publish.assert_called_once()

    def test_shutdown_notice_sets_stop_event(self, ext_runner):
        """ShutdownNotice sets stop event and logs."""
        notice = ShutdownNotice(reason="maintenance", grace_period_secs=3.0)

        ext_runner._handle_broadcast(notice)

        assert ext_runner._running is False
        ext_runner._lg.info.assert_called()

    def test_unknown_broadcast_ignored(self, ext_runner):
        """Unknown broadcast type is silently ignored."""
        msg = MagicMock(spec=[])
        ext_runner._handle_broadcast(msg)  # Should not raise

    async def test_a_broadcast_that_fails_does_not_end_the_heeding(self, ext_runner, task):
        error = RuntimeError("no run")
        ext_runner.retire.side_effect = error
        await ext_runner.setup()
        ext_runner._notices.post(ShutdownNotice(reason="bye"))
        ext_runner._notices.post(HeartbeatRequest(round_id="r1"))
        ext_runner._notices.close()

        await ext_runner._heed()

        ext_runner._lg.warning.assert_called_once_with(
            "broadcast not handled", extra={"agent": "ext-agent", "exception": error}
        )
        ext_runner._bus.publish.assert_called_once()

    async def test_the_end_of_the_broadcasts_closes_the_mailbox(self, ext_runner, task):
        """The bus is gone: the run does not wait for requests that cannot come."""
        await ext_runner.setup()
        ext_runner._notices.close()

        await ext_runner._heed()

        with pytest.raises(GoneError):
            await ext_runner._mailbox.client().tell("news")


class TestRespondHeartbeat:
    """Tests for _respond_heartbeat."""

    def test_publishes_heartbeat_with_stats(self, ext_runner):
        """Heartbeat response publishes stats via bus."""
        ext_runner._bus = MagicMock()
        req = HeartbeatRequest(round_id="r42")

        ext_runner._respond_heartbeat(req)

        ext_runner._bus.publish.assert_called_once()
        topic, response = ext_runner._bus.publish.call_args.args
        assert topic == HEARTBEAT
        assert isinstance(response, HeartbeatResponse)
        assert (response.id, response.agent_id) == (req.id, "ext-agent")
        assert (response.round_id, response.stats) == ("r42", AgentStats())

    def test_publish_failure_logged_as_debug(self, ext_runner):
        """Heartbeat publish failure is logged at debug level."""
        ext_runner._bus = MagicMock()
        ext_runner._bus.publish.side_effect = ChanClosedError()
        req = HeartbeatRequest(round_id="r1")

        ext_runner._respond_heartbeat(req)  # Should not raise

        ext_runner._lg.debug.assert_called()
        call_args = ext_runner._lg.debug.call_args
        assert "heartbeat" in call_args[0][0]


class TestHandleShutdownNotice:
    """Tests for _handle_shutdown_notice."""

    def test_sets_stop_event(self, ext_runner):
        """Shutdown notice sets stop event."""
        notice = ShutdownNotice(reason="upgrade", grace_period_secs=10.0)

        ext_runner._handle_shutdown_notice(notice)

        assert ext_runner._running is False

    def test_logs_reason_and_grace_period(self, ext_runner):
        """Shutdown notice logs the reason and grace period."""
        notice = ShutdownNotice(reason="upgrade", grace_period_secs=10.0)

        ext_runner._handle_shutdown_notice(notice)

        ext_runner._lg.info.assert_called_once()
        extra = ext_runner._lg.info.call_args[1]["extra"]
        assert extra["reason"] == "upgrade"
        assert extra["grace_secs"] == 10.0


# =============================================================================
# Request dispatch (BaseAgentRunner)
# =============================================================================


class TestHandleRequest:
    """Tests for _handle_request dispatch."""

    def test_ask_request_dispatched(self, ext_runner, handler):
        """AskRequest dispatched to _handle_ask."""
        handler.ask_response = "42"

        resp = _handle(ext_runner, AskRequest(question="meaning?"))

        assert isinstance(resp, AskResponse)
        assert resp.success is True
        assert resp.response == "42"

    def test_feedback_request_dispatched(self, ext_runner, handler):
        """FeedbackRequest dispatched to _handle_feedback."""
        resp = _handle(ext_runner, FeedbackRequest(message="nice"))

        assert isinstance(resp, FeedbackResponse)
        assert resp.success is True

    def test_shutdown_request_dispatched(self, ext_runner):
        """ShutdownRequest dispatched to _handle_shutdown."""
        resp = _handle(ext_runner, ShutdownRequest())

        assert isinstance(resp, ShutdownResponse)
        assert resp.success is True
        assert ext_runner._running is False

    @pytest.mark.parametrize(
        "request_", [RegisterRequest(agent_id="x"), HTTPRequest(method="GET", path="/notes")]
    )
    def test_unknown_request_returns_error(self, ext_runner, request_):
        """Also one for a route, of an agent that does not answer over HTTP."""
        resp = _handle(ext_runner, request_)

        assert resp.success is False
        assert "unknown" in resp.error

    def test_a_route_of_the_agents_own_answers(self, handler, bus):
        http = HTTPBinding(MagicMock())
        http.route("GET", "/notes/{day}", lambda call: call.args)
        runner = AgentRunner(MagicMock(), handler, "ext-agent", bus, http=http)
        request = HTTPRequest(method="GET", path="/notes/monday")

        assert _handle(runner, request) == HTTPResponse(id=request.id, body={"day": "monday"})


class TestHandleAsk:
    """Tests for _handle_ask."""

    def test_success(self, ext_runner, handler):
        """Successful ask returns response text."""
        handler.ask_response = "the answer"
        req = AskRequest(question="what?")

        resp = ext_runner._handle_ask(req, None)

        assert isinstance(resp, AskResponse)
        assert resp.success is True
        assert resp.response == "the answer"
        assert resp.id == req.id

    def test_handler_error(self, ext_runner, handler):
        """Handler exception returns error response."""
        handler.on_ask = MagicMock(side_effect=ValueError("bad input"))
        req = AskRequest(question="crash")

        resp = ext_runner._handle_ask(req, None)

        assert isinstance(resp, AskResponse)
        assert resp.success is False
        assert "bad input" in resp.error
        assert resp.id == req.id

    def test_a_streamed_ask_sends_each_step_before_the_response(self, ext_runner, handler):
        handler.ask_steps = [AskStep("model_call", {"iteration": 1})]
        request, send = AskRequest(question="what?", stream=True), MagicMock()

        resp = ext_runner._handle_request(request, send)

        send.assert_called_once_with(
            AskProgress(id=request.id, name="model_call", data={"iteration": 1})
        )
        assert resp.response == "test answer"

    def test_an_ask_not_streamed_takes_no_steps(self, ext_runner, handler):
        handler.on_ask = MagicMock(return_value=Answer("a", "s-1"))

        _handle(ext_runner, AskRequest(question="what?", kwargs={"job": "j-1"}))

        handler.on_ask.assert_called_once_with("what?", None, {"job": "j-1"}, None)


class TestHandleFeedback:
    """Tests for _handle_feedback."""

    def test_success(self, ext_runner, handler):
        """Successful feedback returns success response."""
        req = FeedbackRequest(message="well done")

        resp = ext_runner._handle_feedback(req)

        assert isinstance(resp, FeedbackResponse)
        assert resp.success is True
        assert resp.id == req.id
        assert handler.feedback_calls == ["well done"]

    def test_handler_error(self, ext_runner, handler):
        """Handler exception returns error response."""
        handler.on_feedback = MagicMock(side_effect=RuntimeError("storage fail"))
        req = FeedbackRequest(message="boom")

        resp = ext_runner._handle_feedback(req)

        assert isinstance(resp, FeedbackResponse)
        assert resp.success is False
        assert "storage fail" in resp.error
        assert resp.id == req.id


class TestHandleShutdown:
    """Tests for _handle_shutdown."""

    def test_calls_handler_and_stops(self, ext_runner, handler):
        """Shutdown calls handler.on_shutdown() and sets the stop signal."""
        req = ShutdownRequest()

        resp = ext_runner._handle_shutdown(req)

        assert isinstance(resp, ShutdownResponse)
        assert resp.success is True
        assert handler.shutdown_called is True
        assert ext_runner._running is False

    def test_survives_handler_error(self, ext_runner, handler):
        """Shutdown still stops even if handler.on_shutdown() raises."""
        handler.on_shutdown = MagicMock(side_effect=RuntimeError("cleanup boom"))
        req = ShutdownRequest()

        resp = ext_runner._handle_shutdown(req)

        assert isinstance(resp, ShutdownResponse)
        assert resp.success is True
        assert ext_runner._running is False
        ext_runner._lg.warning.assert_called()


# =============================================================================
# Relay (AgentRunner)
# =============================================================================


class TestRelay:
    """Tests for relay() agent-to-agent messaging."""

    def test_the_other_agents_own_response_comes_back(self, ext_runner):
        """relay() sends the request to the agent named, and returns what it answers."""
        ext_runner._bus = MagicMock()
        response = ext_runner._bus.submit.return_value = AskResponse(id="r1", response="42")
        request = AskRequest(question="hello")

        assert ext_runner.relay("target", request, timeout=10.0) is response

        ext_runner._bus.submit.assert_called_once_with("target", request, 10.0)


# =============================================================================
# ManagedAgentRunner
# =============================================================================


class TestManagedAgentRunner:
    """Tests for ManagedAgentRunner initialization."""

    def test_runner_init(self, managed_runner, mock_agent):
        """Runner is named after its agent, and has no schedule by default."""
        assert managed_runner._agent is mock_agent
        assert managed_runner.agent_id == "test-agent"
        assert managed_runner._ticker is None

    def test_runner_init_with_schedule(self, mock_agent):
        """Runner creates Ticker when schedule_interval provided."""
        assert _managed(mock_agent, schedule_interval=60.0)._ticker is not None

    def test_runner_init_zero_schedule_no_ticker(self, mock_agent):
        """Schedule interval of 0 (continuous) does not create a Ticker."""
        assert _managed(mock_agent, schedule_interval=0)._ticker is None


class TestManagedAgentRunnerStopping:
    """The service's signal stops the runner's loops; a shutdown retires the service."""

    def test_stops_running_once_the_signal_is_set(self, mock_agent):
        service = StubService()
        runner = _managed(mock_agent, service=service)
        assert runner._running is True

        service.stopping.set()

        assert runner._running is False

    @pytest.mark.parametrize(
        "stop",
        [
            lambda r: r.request_shutdown(),
            lambda r: _handle(r, ShutdownRequest()),
        ],
        ids=["request_shutdown", "request"],
    )
    def test_a_shutdown_retires_the_service(self, mock_agent, stop):
        """Setting its signal alone would leave the restart policy in force."""
        service = StubService()

        stop(_managed(mock_agent, service=service))

        assert service.retired

    async def test_each_cycle_waits_until_it_is_due(self, mock_agent, task):
        runner = _managed(mock_agent, schedule_interval=60.0)
        runner._ticker = MagicMock()
        runner._ticker.time_until_next_tick.side_effect = [12.0, 0.5, 60.0]
        runner._ticker.try_tick.side_effect = [False, True]
        waits = AsyncMock(side_effect=[None, None, asyncio.CancelledError])

        with (
            patch("llm_gent.runtime.runner.asyncio.sleep", waits),
            pytest.raises(asyncio.CancelledError),
        ):
            await runner._run_cycles()

        assert [wait.args for wait in waits.await_args_list] == [(12.0,), (0.5,), (60.0,)]
        mock_agent.run_once.assert_called_once()

    def test_no_cycle_runs_once_stopped_while_it_waited_for_its_turn(self, mock_agent):
        service = StubService()
        runner = _managed(mock_agent, service=service, schedule_interval=0)
        service.stopping.set()

        runner._run_cycle()

        mock_agent.run_once.assert_not_called()


class TestManagedLifecycle:
    """connect(), serve() and disconnect(): the steps of the service's setup, run and finalize."""

    def test_connect_tells_the_hub_how_to_ask_the_agent(self, managed_runner):
        managed_runner.connect()

        make = managed_runner._runs.call.call_args.args[0]
        msg = make(accepted := MagicMock())
        assert (msg.name, msg.accepted) == ("test-agent", accepted)
        assert msg.activity is managed_runner._activity
        assert isinstance(msg.client, MailboxClient)
        assert managed_runner._runs.call.call_args.kwargs == {"stop": managed_runner._stop}

    def test_a_run_stopped_meanwhile_does_not_tell_the_hub(self, managed_runner):
        """The hub may have given up on it, and have another start's run by now."""
        managed_runner._stop.set()

        with pytest.raises(StoppedError, match="agent test-agent was stopped as it started"):
            managed_runner.connect()

        managed_runner._runs.call.assert_not_called()

    async def test_after_disconnect_a_request_fails(self, managed_runner):
        """A caller hears that the agent is gone, instead of waiting out its limit."""
        managed_runner.disconnect()

        with pytest.raises(GoneError):
            await managed_runner.client().try_ask(
                Delivery(AskRequest(question="late"), new_reply())
            )

    def test_disconnect_stops_the_agent_and_tells_the_hub(self, managed_runner, mock_agent):
        """The Chan of its activity is closed: the hub takes that for the run's end."""
        managed_runner.disconnect()

        with pytest.raises(ChanClosedError):
            managed_runner._activity.recv(0)
        mock_agent.stop.assert_called_once_with()

    def test_disconnect_ends_the_agents_reports_to_it(self, managed_runner, mock_agent):
        """The agent may run again, with a runner of that run's own."""
        managed_runner.disconnect()

        mock_agent.on_cycle.return_value.assert_called_once_with()

    async def test_only_the_cycles_of_its_own_run_are_reported(self, mock_agent):
        mock_agent.cycle_count = 5
        runner = _managed(mock_agent)
        self._serve_on(runner, asyncio.get_running_loop())

        mock_agent.on_cycle.call_args.args[0](6)
        await asyncio.sleep(0)

        assert runner._activity.recv(0).stats == AgentStats(ticks=1)

    async def test_a_cycle_is_reported_at_the_event_loops_next_turn(
        self, managed_runner, mock_agent
    ):
        (completed,), reported = mock_agent.on_cycle.call_args.args, []
        self._serve_on(managed_runner, asyncio.get_running_loop())

        for cycles in (1, 2):
            completed(cycles)
            await asyncio.sleep(0)
            reported.append(managed_runner._activity.recv(0))

        first, second = reported
        assert (first.stats, second.stats) == (AgentStats(ticks=1), AgentStats(ticks=2))
        assert first.last_run <= second.last_run

    async def test_a_cycle_completed_after_the_end_is_not_reported(
        self, managed_runner, mock_agent
    ):
        """A thread left running goes on counting: that must not fail on the event loop."""
        loop, failed = asyncio.get_running_loop(), MagicMock()
        loop.set_exception_handler(failed)
        self._serve_on(managed_runner, loop)
        managed_runner.disconnect()

        mock_agent.on_cycle.call_args.args[0](1)
        await asyncio.sleep(0)

        failed.assert_not_called()

    def test_a_cycle_completed_after_the_event_loop_has_ended_does_not_fail(
        self, managed_runner, mock_agent
    ):
        ended = asyncio.new_event_loop()
        ended.close()
        self._serve_on(managed_runner, ended)

        mock_agent.on_cycle.call_args.args[0](1)

    @staticmethod
    def _serve_on(runner: ManagedAgentRunner, loop: asyncio.AbstractEventLoop) -> None:
        """Have ``runner`` report on ``loop``, as serve() does at first."""
        runner._loop = loop
        runner._tell()


class TestWorkOn:
    """_work_on(), the handler of both runners' mailbox: it answers the request in a letter."""

    def test_the_response_is_what_it_returns(self, chat_agent, task):
        chat_agent.ask.return_value = _answer("42", "s")
        reply = new_reply()

        response = _managed(chat_agent)._work_on(
            Letter(Delivery(AskRequest(question="test?"), reply))
        )

        assert response.response == "42"
        assert len(reply) == 0

    def test_the_steps_of_a_streamed_ask_go_on_the_reply(self, chat_agent, task):
        def ask(question: str, session: str | None, on_step: OnAskStep) -> ChatAnswer:
            on_step(AskStep("model_call", {"iteration": 1}))
            return _answer("42", "s")

        chat_agent.ask.side_effect = ask
        request, reply = AskRequest(question="test?", stream=True), new_reply()

        response = _managed(chat_agent)._work_on(Letter(Delivery(request, reply)))

        assert reply.recv(0) == AskProgress(id=request.id, name="model_call", data={"iteration": 1})
        assert isinstance(response, AskResponse)

    def test_a_step_waits_for_its_reader_until_the_work_is_given_up(self, ext_runner, task):
        ext_runner._handler.ask_steps = [AskStep("model_call", {})]
        request, reply = AskRequest(question="test?", stream=True), MagicMock()

        ext_runner._work_on(Letter(Delivery(request, reply)))

        assert reply.send.call_args.kwargs == {"timeout": None, "stop": task.stop}

    def test_one_given_up_on_while_it_waited_for_its_turn_is_not_begun(self, chat_agent, task):
        task.stop.set()

        with pytest.raises(StoppedError):
            _managed(chat_agent)._work_on(Letter(Delivery(AskRequest(question="?"), new_reply())))

        chat_agent.ask.assert_not_called()

    def test_what_is_no_request_is_refused(self, ext_runner, task):
        with pytest.raises(TypeError, match="answers requests, not a str"):
            ext_runner._work_on(Announcement("news"))


class TestManagedOnStopped:
    """Tests for ManagedAgentRunner._on_stopped."""

    def test_calls_agent_stop(self, managed_runner, mock_agent):
        """_on_stopped calls agent.stop()."""
        managed_runner._on_stopped()

        mock_agent.stop.assert_called_once()
        managed_runner._lg.info.assert_called()

    def test_survives_agent_stop_error(self, managed_runner, mock_agent):
        """_on_stopped handles agent.stop() exceptions."""
        mock_agent.stop.side_effect = RuntimeError("cleanup failed")

        managed_runner._on_stopped()  # Should not raise

        managed_runner._lg.warning.assert_called()


class TestManagedRunLoop:
    """Tests for ManagedAgentRunner._run_loop delegation."""

    async def test_delegates_to_agent_run_when_available(self, mock_agent):
        """When agent has run(), delegates to _run_agent_loop."""
        mock_agent.run = MagicMock()  # Agent has a run() method
        runner, scope = _managed(mock_agent), MagicMock()

        with patch.object(runner, "_run_agent_loop") as mock_agent_loop:
            await runner._run_loop(scope)
            mock_agent_loop.assert_awaited_once_with(scope, mock_agent.run)

    async def test_falls_back_to_framework_loop(self, mock_agent):
        """When agent has no run(), uses _run_framework_loop."""
        del mock_agent.run  # Remove run attribute
        runner, scope = _managed(mock_agent), MagicMock()

        with patch.object(runner, "_run_framework_loop") as mock_fw_loop:
            await runner._run_loop(scope)
            mock_fw_loop.assert_awaited_once_with(scope)

    @pytest.mark.parametrize(("interval", "tasks"), [(None, 0), (0, 1), (60.0, 1)])
    async def test_only_a_schedule_needs_a_task_for_its_cycles(self, mock_agent, interval, tasks):
        runner, scope = _managed(mock_agent, schedule_interval=interval), MagicMock()

        with patch.object(runner._mailbox, "serve") as serve:
            await runner._run_framework_loop(scope)

        serve.assert_awaited_once_with(runner._work_on)
        assert scope.spawn.call_count == tasks


class TestManagedRequestHandling:
    """Tests for ManagedAgentRunner request dispatch (via AgentHandler adapter)."""

    def test_handle_ask(self, chat_agent):
        """Ask request calls agent.ask() and returns response and session."""
        chat_agent.ask.return_value = _answer("Test answer", "s-new")

        resp = _handle(_managed(chat_agent), AskRequest(question="What?"))

        assert isinstance(resp, AskResponse)
        assert resp.success is True
        assert resp.response == "Test answer"
        assert resp.session == "s-new"
        chat_agent.ask.assert_called_once_with("What?", None, on_step=None)

    def test_an_ask_of_an_agent_without_chat_fails(self, managed_runner):
        resp = _handle(managed_runner, AskRequest(question="What?"))

        assert resp.success is False
        assert resp.error == "agent test-agent has no chat"

    def test_handle_ask_error(self, chat_agent):
        """Ask request returns error response on exception."""
        chat_agent.ask.side_effect = RuntimeError("LLM failed")

        resp = _handle(_managed(chat_agent), AskRequest(question="What?"))

        assert isinstance(resp, AskResponse)
        assert resp.success is False
        assert "LLM failed" in resp.error

    def test_handle_feedback(self, managed_runner, mock_agent):
        """Feedback request calls agent.record_feedback()."""
        resp = _handle(managed_runner, FeedbackRequest(message="Good job!"))

        assert isinstance(resp, FeedbackResponse)
        assert resp.success is True
        mock_agent.record_feedback.assert_called_once_with("Good job!")

    def test_handle_shutdown(self, managed_runner):
        """Shutdown request sets running to False."""
        resp = _handle(managed_runner, ShutdownRequest())

        assert isinstance(resp, ShutdownResponse)
        assert resp.success is True
        assert managed_runner._running is False

    def test_handle_unknown_request(self, managed_runner):
        """Unknown request type returns error response."""
        resp = _handle(managed_runner, RegisterRequest(agent_id="x"))

        assert resp.success is False
        assert "unknown" in resp.error


class TestManagedScheduling:
    """Tests for scheduled execution."""

    def test_should_run_cycle_continuous(self, mock_agent):
        """Continuous mode (interval=0) always runs cycle."""
        runner = _managed(mock_agent, schedule_interval=0)

        assert runner._should_run_cycle() is True

    def test_should_run_cycle_message_only(self, managed_runner):
        """Message-only mode (no interval) never runs cycle."""
        assert managed_runner._should_run_cycle() is False

    def test_should_run_cycle_with_ticker(self, mock_agent):
        """Scheduled mode delegates to ticker.try_tick()."""
        runner = _managed(mock_agent, schedule_interval=60.0)
        runner._ticker.try_tick = MagicMock(return_value=True)

        assert runner._should_run_cycle() is True
        runner._ticker.try_tick.assert_called_once()

    def test_should_run_cycle_ticker_not_ready(self, mock_agent):
        """Ticker not ready returns False."""
        runner = _managed(mock_agent, schedule_interval=60.0)
        runner._ticker.try_tick = MagicMock(return_value=False)

        assert runner._should_run_cycle() is False

    def test_run_cycle_calls_run_once(self, managed_runner, mock_agent):
        """Cycle calls agent.run_once()."""
        managed_runner._run_cycle()
        mock_agent.run_once.assert_called_once()

    def test_run_cycle_handles_error(self, managed_runner, mock_agent):
        """Cycle handles agent.run_once() exceptions."""
        mock_agent.run_once.side_effect = RuntimeError("cycle failed")
        managed_runner._run_cycle()  # Should not raise
        managed_runner._lg.warning.assert_called()


class TestManagedExecutionMode:
    """Tests for _get_execution_mode."""

    def test_continuous_mode(self, mock_agent):
        """Schedule interval 0 => continuous mode."""
        runner = _managed(mock_agent, schedule_interval=0)
        assert runner._get_execution_mode() == "continuous"

    def test_scheduled_mode(self, mock_agent):
        """Positive schedule interval with ticker => scheduled mode."""
        runner = _managed(mock_agent, schedule_interval=30.0)
        assert runner._get_execution_mode() == "scheduled"

    def test_message_only_mode(self, managed_runner):
        """No schedule interval => message-only mode."""
        assert managed_runner._get_execution_mode() == "message-only"


class TestManagedNextCycleIn:
    """Tests for _next_cycle_in."""

    def test_with_ticker(self, mock_agent):
        """With ticker, the wait is ticker.time_until_next_tick()."""
        runner = _managed(mock_agent, schedule_interval=60.0)
        runner._ticker.time_until_next_tick = MagicMock(return_value=5.0)

        assert runner._next_cycle_in() == 5.0

    def test_with_ticker_negative_clamped(self, mock_agent):
        """Negative time_until_next_tick is clamped to 0."""
        runner = _managed(mock_agent, schedule_interval=60.0)
        runner._ticker.time_until_next_tick = MagicMock(return_value=-1.0)

        assert runner._next_cycle_in() == 0.0

    def test_continuous_mode(self, mock_agent):
        """Continuous mode (interval=0) returns 0."""
        runner = _managed(mock_agent, schedule_interval=0)
        assert runner._next_cycle_in() == 0.0


# =============================================================================
# AgentRunner (external)
# =============================================================================


class TestAgentRunner:
    """Tests for AgentRunner initialization."""

    def test_runner_init(self, handler, bus):
        """Runner initializes with its handler and what it registers."""
        lg = MagicMock()
        runner = AgentRunner(
            lg=lg,
            handler=handler,
            agent_id="my-agent",
            bus=bus,
            capabilities=["search"],
            metadata={"v": "1"},
        )

        assert runner.agent_id == "my-agent"
        assert runner._capabilities == ["search"]
        assert runner._metadata == {"v": "1"}

    def test_runner_default_capabilities(self, handler, bus):
        """Runner defaults to empty capabilities and metadata."""
        lg = MagicMock()
        runner = AgentRunner(lg=lg, handler=handler, agent_id="x", bus=bus)

        assert runner._capabilities == []
        assert runner._metadata == {}


class TestAgentRunnerService:
    """AgentRunner is a Service: setup() joins the bus, run() serves, finalize() leaves."""

    def test_is_a_local_service_named_after_the_agent(self, ext_runner):
        assert isinstance(ext_runner, Service)
        assert ext_runner.name == "ext-agent"
        assert ext_runner.default_target is Target.LOCAL

    def test_a_shutdown_retires_the_runner(self, ext_runner):
        ext_runner.request_shutdown()
        ext_runner.retire.assert_called_once_with()

    def test_a_shutdown_before_any_run_is_a_clear_error(self, handler, bus):
        """There is no run to end yet."""
        runner = AgentRunner(MagicMock(), handler, "ext-agent", bus)

        with pytest.raises(RuntimeError, match="'ext-agent' is not running"):
            runner.request_shutdown()

    async def test_setup_joins_the_bus(self, bus, handler, task):
        """With a mailbox of the limits the runner was given."""
        limits, about = MailboxConfig(capacity=3), {"version": "1.0"}
        runner = AgentRunner(
            MagicMock(), handler, "ext-agent", bus, ["search"], about, mailbox_config=limits
        )
        runner.stopping = StopSignal()  # appinfra sets it before setup()

        await runner.setup()

        assert runner._bus.join.call_args.kwargs == {"timeout": 5.0, "stop": runner.stopping}
        request, mailbox, notices = runner._bus.join.call_args.args
        assert request.agent_id == "ext-agent"
        assert request.capabilities == ["search"]
        assert request.metadata == about
        assert isinstance(mailbox, MailboxClient)
        assert mailbox._config is limits
        assert notices is runner._notices

    @pytest.mark.parametrize("http", [HTTPBinding(MagicMock()), None])
    async def test_it_registers_whether_it_answers_over_http(self, bus, handler, task, http):
        runner = AgentRunner(MagicMock(), handler, "ext-agent", bus, http=http)
        runner.stopping = StopSignal()

        await runner.setup()

        assert runner._bus.join.call_args.args[0].http is (http is not None)

    async def test_a_refused_registration_fails_the_setup(self, ext_runner, task):
        error = RuntimeError("registration refused: not you")
        ext_runner._bus.join.side_effect = error

        with pytest.raises(RuntimeError, match="not you"):
            await ext_runner.setup()

        ext_runner._lg.warning.assert_called_once_with(
            "bus registration failed", extra={"agent": "ext-agent", "exception": error}
        )

    async def test_each_run_has_a_mailbox_of_its_own(self, ext_runner, task):
        """That of the run before is closed for good."""
        await ext_runner.setup()
        await ext_runner.finalize()

        await ext_runner.setup()

        await ext_runner._mailbox.client().tell("news")

    async def test_finalize_closes_the_mailbox_and_leaves_the_bus(self, ext_runner, task):
        """A caller hears that the agent has stopped, instead of waiting out its limit."""
        await ext_runner.setup()

        await ext_runner.finalize()

        with pytest.raises(GoneError):
            await ext_runner._mailbox.client().tell("news")
        ext_runner._bus.join.return_value.leave.assert_called_once_with(2.0)
        ext_runner._lg.info.assert_called_with("runner stopped", extra={"agent": "ext-agent"})
