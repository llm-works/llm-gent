# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""``llm-gent serve`` as a process of its own, from its start to a SIGTERM."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from appinfra.app.fastapi import StartError

from tests.integration._ports import free_port, serve_on_a_free_port
from tests.integration._zmq import holds, send_until


pytestmark = [pytest.mark.e2e, pytest.mark.timeout(60, method="thread")]

#: Seconds until what hangs fails its test.
LIMIT = 30.0


@contextmanager
def _serving(config: Path, log: Path) -> Iterator[subprocess.Popen[bytes]]:
    """The command's process, killed at the end if it still runs."""
    command = [sys.executable, "-m", "llm_gent.cli.cli", "--config", str(config), "serve"]
    with log.open("wb") as out, subprocess.Popen(command, stdout=out, stderr=out) as process:
        try:
            yield process
        finally:
            process.kill()


def _agents() -> dict[str, Any]:
    """The agents served: on a thread, in a process, and one that does not answer over HTTP."""
    task = {"description": "Answer questions."}
    given = {
        "a": {"execution": "thread", "http": {}},
        "b": {"execution": "process", "http": {}},
        "closed": {"execution": "thread"},
    }
    return {
        name: {"identity": {"name": name}, "task": task, **more} for name, more in given.items()
    }


def _use(http: httpx.Client) -> None:
    """Have each agent asked what takes no model, then one of them stopped."""
    for name in ("a", "b"):
        assert http.post(f"/agents/{name}/feedback", json={"message": "ok"}).is_success
        assert http.get(f"/agents/{name}/insights").json() == {"insights": []}
    assert http.post("/agents/closed/feedback", json={"message": "ok"}).status_code == 404

    assert http.post("/agents/a/stop").json()["status"] == "stopped"

    assert http.get("/agents/a/insights").status_code == 404
    left = {agent["name"]: agent["status"] for agent in http.get("/agents").json()["agents"]}
    assert left == {"b": "healthy", "closed": "healthy"}


def test_it_serves_until_a_sigterm_which_ends_it_cleanly(tmp_path: Path) -> None:
    config, log = tmp_path / "serve.yaml", tmp_path / "serve.log"

    def serve(web: int) -> None:
        bus = free_port()
        settings = {
            "server": {"host": "127.0.0.1", "port": web},
            "hub": {"router_port": bus, "shutdown_grace_secs": 0},
            "llm": {},
            "agents": _agents(),
        }
        config.write_text(json.dumps(settings))  # which is YAML too
        url = f"http://127.0.0.1:{web}"
        with _serving(config, log) as process, httpx.Client(base_url=url, timeout=LIMIT) as http:

            def serves() -> bool:
                if process.poll() is not None:  # one of its ports may have been taken meanwhile
                    raise StartError(log.read_text())
                try:
                    agents = http.get("/agents").json()["agents"]
                except httpx.TransportError:
                    return False
                return [agent["status"] for agent in agents] == ["healthy"] * 3

            send_until(lambda: None, holds(serves), timeout=LIMIT)
            assert http.get("/bus/config").json()["router_port"] == bus
            _use(http)

            process.send_signal(signal.SIGTERM)

            assert process.wait(LIMIT) == 0, log.read_text()

    serve_on_a_free_port(serve)
