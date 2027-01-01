#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

# ci-skip: requires a running llm-gent hub (bus + service) on default ports

"""Minimal external agent that joins a running hub through AgentRunner.

Usage:
    python -m llm_gent.examples.external_agent

Requires a hub running (llm-gent serve) on the default bus port. The program's
one bus and each agent's runner are appinfra services on its own Services. A
runner is ready once registered with the hub; it dispatches requests to
EchoHandler, and unregisters once stopped, on Ctrl+C, SIGTERM or the hub's
shutdown notice. A hub that crashes sends none: the runner then runs on.

It answers over HTTP too, at the address of ``llm-gent serve``: questions at
/agents/external-dummy/ask, and at a route of its own, /agents/external-dummy/echo.
"""

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import signal
from typing import Any

from appinfra.log import Logger, create_lg
from appinfra.runtime import Runtime
from appinfra.service import Services

from llm_gent.bus.transport import WorkerBusConfig, ZMQWorkerBus
from llm_gent.core.agent import Answer, OnAskStep
from llm_gent.core.traits import HTTPBinding
from llm_gent.runtime import AgentRunner


class EchoHandler:
    """Answers each question with itself and prints what else the hub sends."""

    def on_ask(
        self,
        question: str,
        session: str | None,
        kwargs: dict[str, Any],
        on_step: OnAskStep | None,
    ) -> Answer:
        return Answer(response=f"echo: {question}", session=session or "echo")

    def on_feedback(self, message: str) -> None:
        print(f"Feedback: {message}")

    def on_shutdown(self) -> None:
        print("Shutdown requested.")


def run(lg: Logger, bus_config: WorkerBusConfig) -> None:
    """Join the hub as ``external-dummy`` until the runner stops."""
    with Runtime(lg) as rt:  # leaving the block stops what still runs
        services = Services.start(rt)
        bus = ZMQWorkerBus(lg, bus_config)  # one, however many agents the program has
        services.spawn(bus)
        http = HTTPBinding(lg)  # with it, the hub's web server passes requests on to the agent
        http.route("POST", "/echo", lambda call: call.body)
        runner = AgentRunner(
            lg, EchoHandler(), "external-dummy", bus, capabilities=["echo", "demo"], http=http
        )
        task = services.spawn(runner)
        task.wait_ready()  # registered with the hub
        print("Agent 'external-dummy' registered. Ctrl+C to stop.")

        def stop(sig: int, frame: Any) -> None:
            runner.request_shutdown()

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        task.join()  # until stopped here or by the hub's shutdown notice
        print("Unregistered.")


def main() -> None:
    run(create_lg("external_agent", "info"), WorkerBusConfig())


if __name__ == "__main__":
    main()
