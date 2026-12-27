# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""HTTP server for agent communication using FastAPI.

Uses appinfra's subprocess + IPC pattern: FastAPI runs in a subprocess,
handlers forward requests to the main process, which takes them from an inbox.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from appinfra.log import Logger
from appinfra.runtime import Inbox


if TYPE_CHECKING:
    from appinfra.app.fastapi import Server
    from fastapi import APIRouter


@dataclass
class HTTPServerConfig:
    """Configuration for HTTP server.

    Attributes:
        host: Host to bind to.
        port: Port to bind to.
        title: API title for OpenAPI docs.
        description: API description for OpenAPI docs.
        version: API version for OpenAPI docs.
        auto_restart: Whether to auto-restart on crash.
        max_restarts: Maximum restart attempts (0 = unlimited).
        response_timeout: Request timeout in seconds.
    """

    host: str = "127.0.0.1"
    port: int = 8080
    title: str = "Agent API"
    description: str = "Agent HTTP API"
    version: str = "1.0.0"
    auto_restart: bool = True
    max_restarts: int = 5
    response_timeout: float = 60.0


class HTTPServer:
    """HTTP server for agent communication.

    Uses appinfra's FastAPI framework with subprocess isolation.
    FastAPI runs in a subprocess, handlers forward requests to the inbox of
    the main process for processing.

    Architecture:
        HTTP Request -> FastAPI subprocess -> inbox -> Main process
        HTTP Response <- FastAPI subprocess <- inbox.reply() <- Main process

    Usage:
        def create_routes() -> APIRouter:
            router = APIRouter(prefix="/v1")
            # ... define routes ...
            return router

        server = HTTPServer(lg, HTTPServerConfig(port=8080), create_routes)
        server.start()  # Non-blocking: returns once the subprocess serves

        # Main process answers each request by its key; the inbox exists once started
        for key, request in server.inbox:
            server.inbox.reply(key, handle(request))

        server.stop()
    """

    def __init__(
        self,
        lg: Logger,
        config: HTTPServerConfig,
        router_factory: Callable[[], APIRouter],
    ) -> None:
        """Initialize the HTTP server.

        Args:
            lg: Logger instance.
            config: Server configuration.
            router_factory: Function that creates the APIRouter for this server. The
                subprocess calls it, so it has to pickle, as a module's function does.
        """
        self._lg = lg
        self._config = config
        self._router_factory = router_factory
        self._server: Server | None = None

    @property
    def config(self) -> HTTPServerConfig:
        """Server configuration."""
        return self._config

    @property
    def inbox(self) -> Inbox:
        """The FastAPI subprocess's requests, each answered by its key.

        Raises:
            RuntimeError: The server is not started.
        """
        if self._server is None or self._server.inbox is None:
            raise RuntimeError("HTTP server not started")
        return self._server.inbox

    @property
    def is_running(self) -> bool:
        """Check if server subprocess is running."""
        return self._server is not None and self._server.is_running

    def start(self) -> None:
        """Start the server in its subprocess; returns once it serves."""
        self._server = self._build_server()
        self._server.start_subprocess()

    def stop(self) -> None:
        """Stop the server subprocess."""
        if self._server:
            self._server.stop()
            self._server = None

    def _build_server(self) -> Server:
        """Build the FastAPI server with subprocess mode.

        The subprocess calls the router factory (``Lazy``): a FastAPI router does not pickle.
        """
        from appinfra.app.fastapi import Lazy, ServerBuilder

        return (
            ServerBuilder(self._lg, self._config.title)
            .with_host(self._config.host)
            .with_port(self._config.port)
            .with_title(self._config.title)
            .with_description(self._config.description)
            .with_version(self._config.version)
            .with_auto_restart(self._config.auto_restart)
            .with_max_restarts(self._config.max_restarts)
            .subprocess.with_ipc()
            .with_response_timeout(self._config.response_timeout)
            .done()
            .routes.with_router(Lazy("operator:call", self._router_factory))
            .done()
            .build()
        )
