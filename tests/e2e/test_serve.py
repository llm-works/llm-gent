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


def test_it_serves_until_a_sigterm_which_ends_it_cleanly(tmp_path: Path) -> None:
    config, log = tmp_path / "serve.yaml", tmp_path / "serve.log"

    def serve(web: int) -> None:
        bus = free_port()
        settings = {
            "server": {"host": "127.0.0.1", "port": web},
            "hub": {"router_port": bus, "shutdown_grace_secs": 0},
            "llm": {},
            "agents": {},
        }
        config.write_text(json.dumps(settings))  # which is YAML too
        url = f"http://127.0.0.1:{web}"
        with _serving(config, log) as process, httpx.Client(base_url=url, timeout=LIMIT) as http:

            def serves() -> bool:
                if process.poll() is not None:  # one of its ports may have been taken meanwhile
                    raise StartError(log.read_text())
                try:
                    return http.get("/health").json() == {"status": "ok", "agent_count": 0}
                except httpx.TransportError:
                    return False

            send_until(lambda: None, holds(serves), timeout=LIMIT)
            assert http.get("/bus/config").json()["router_port"] == bus

            process.send_signal(signal.SIGTERM)

            assert process.wait(LIMIT) == 0, log.read_text()

    serve_on_a_free_port(serve)
