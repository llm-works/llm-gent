# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""HTTP server trait for agents."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

from fastapi import APIRouter

from ....runtime.server.protocol.base import Request, Response
from ..base import BaseTrait


if TYPE_CHECKING:
    from ....runtime.server.http import HTTPServer
    from ...agent import Agent


@dataclass
class HTTPConfig:
    """Configuration for HTTP trait.

    Attributes:
        host: Host to bind to.
        port: Port to bind to. Use 0 for ephemeral port.
        title: API title for OpenAPI docs (defaults to "{agent_name} API").
        description: API description for OpenAPI docs.
    """

    host: str = "127.0.0.1"
    port: int = 8080
    title: str | None = None
    description: str | None = None


class HTTPTrait(BaseTrait):
    """HTTP server trait with request handling.

    Runs a FastAPI server in a subprocess and takes its requests from an inbox.
    Handles standard agent protocol requests (complete, remember, recall, etc.).

    Architecture:
        HTTP Request -> FastAPI subprocess -> inbox -> IPC thread -> handle_request()
        HTTP Response <- FastAPI subprocess <- inbox.reply() <- handle_request()

    The trait handles protocol requests by calling methods on the attached agent:
    - /health -> agent.name
    - /complete -> agent.complete()
    - /remember -> agent.remember()
    - /forget -> agent.forget()
    - /recall -> agent.recall()
    - /feedback -> agent.feedback()

    Example:
        from appinfra.log import quick_console_logger

        lg = quick_console_logger("agent", "info")
        agent = MyAgent(lg, platform, config)  # Your Agent subclass
        agent.add_trait(HTTPTrait(agent, HTTPConfig(port=8080)))
        agent.start()

    Dependency ownership: the trait builds its own ``HTTPServer`` at
    construction from ``config`` + the agent's ``create_routes``, if it has
    one: a staticmethod, as the server's process calls it. The trait owns
    the server and stops it on ``on_stop``. Advanced callers (typically
    tests) can inject a pre-built server via ``server=`` at construction;
    ``owns_server=False`` keeps caller-owned server lifecycle. See
    ``.with_server()`` for the immutable-view fluent form.

    Lifecycle:
        - __init__(): builds HTTPServer (or takes an injected one)
        - on_start(): Starts server subprocess and IPC thread
        - on_stop(): Stops IPC thread; stops the server iff owned
    """

    def __init__(
        self,
        agent: Agent,
        config: HTTPConfig | None = None,
        handler: Any | None = None,
        *,
        server: HTTPServer | None = None,
        owns_server: bool = False,
    ) -> None:
        """Initialize HTTP trait.

        Args:
            agent: The agent this trait belongs to.
            config: HTTP configuration.
            handler: Optional HTTP protocol handler (must implement complete, remember, etc.).
            server: Pre-built ``HTTPServer`` for injection. When None, the
                trait builds one from ``config`` + agent's router factory.
            owns_server: If True, ``on_stop`` stops the server. Set
                automatically to True when the trait builds its own server.
                Injected servers default to False so the caller keeps the
                lifecycle.
        """
        super().__init__(agent)
        self.config = config or HTTPConfig()
        self._handler = handler
        if server is None:
            self._server: HTTPServer | None = self._build_server(agent)
            self._owns_server = True
        else:
            self._server = server
            self._owns_server = owns_server
        self._ipc_thread: threading.Thread | None = None
        self._ipc_shutdown = threading.Event()

        self.agent.lg.trace(
            "HTTP server configured",
            extra={"host": self.config.host, "port": self.config.port},
        )

    def _build_server(self, agent: Agent) -> HTTPServer:
        """Build an HTTPServer from ``self.config`` + the agent's router factory."""
        from ....runtime.server.http import HTTPServer, HTTPServerConfig

        router_factory = self._get_router_factory(agent)
        title = self.config.title or f"{agent.name} API"
        description = self.config.description or f"HTTP API for {agent.name}"
        http_config = HTTPServerConfig(
            host=self.config.host,
            port=self.config.port,
            title=title,
            description=description,
        )
        return HTTPServer(agent.lg, http_config, router_factory=router_factory)

    def _get_router_factory(self, agent: Agent) -> Callable[[], APIRouter]:
        """Return the agent's own ``create_routes``, or the default one."""
        from ....runtime.server.routes import create_agent_routes

        create_routes: Callable[[], APIRouter] | None = getattr(agent, "create_routes", None)
        if create_routes is None:
            return create_agent_routes
        if getattr(create_routes, "__self__", None) is agent:  # it would be pickled with the agent
            raise TypeError(
                f"{type(agent).__name__}.create_routes has to be a staticmethod: "
                "the server's own process calls it"
            )
        return create_routes

    def on_start(self) -> None:
        """Start HTTP server and IPC thread."""
        if self._server is None:
            raise RuntimeError("HTTPServer not initialized")

        self.agent.lg.trace(
            "starting HTTP trait...",
            extra={
                "agent": self.agent.name,
                "owns_server": self._owns_server,
                "host": self.config.host,
                "port": self.config.port,
            },
        )
        self._server.start()
        self._start_ipc_thread()
        self.agent.lg.trace(
            "HTTP trait started",
            extra={
                "agent": self.agent.name,
                "owns_server": self._owns_server,
                "host": self.config.host,
                "port": self.config.port,
            },
        )

    def on_stop(self) -> None:
        """Stop IPC thread. Stop the server iff this trait owns it."""
        self.agent.lg.trace(
            "stopping HTTP trait...",
            extra={"agent": self.agent.name, "owns_server": self._owns_server},
        )
        self._stop_ipc_thread()
        stopped_server = False
        if self._owns_server and self._server:
            self._server.stop()
            stopped_server = True
        self.agent.lg.trace(
            "HTTP trait stopped",
            extra={"agent": self.agent.name, "stopped_server": stopped_server},
        )

    def with_server(self, server: HTTPServer) -> Self:
        """Return a new trait bound to ``server``, detached from the registry.

        Immutable-view fluent (as ``SAIATrait.with_saia``): ``self``
        stays canonical for ``agent.get(HTTPTrait)`` and its server is
        unchanged. ``owns_server`` on the returned trait is False; the caller
        retains stop responsibility. For a persistent swap, call
        ``agent.replace_trait(new)``.
        """
        new = type(self)(self.agent, self.config, self._handler, server=server, owns_server=False)
        self.agent.lg.debug(
            "HTTP trait detached with new server",
            extra={"agent": self.agent.name, "detached_from_registry": True},
        )
        return new

    @property
    def server(self) -> HTTPServer | None:
        """HTTP server instance (available after attach)."""
        return self._server

    @property
    def url(self) -> str | None:
        """Base URL for the HTTP server."""
        if self.config.port == 0:
            return None
        return f"http://{self.config.host}:{self.config.port}"

    @property
    def is_running(self) -> bool:
        """Check if server subprocess is running."""
        return self._server is not None and self._server.is_running

    # -------------------------------------------------------------------------
    # IPC Thread Management
    # -------------------------------------------------------------------------

    def _start_ipc_thread(self) -> None:
        """Start background thread for IPC processing."""
        self._ipc_shutdown.clear()
        self._ipc_thread = threading.Thread(
            target=self._ipc_loop,
            daemon=True,
            name=f"{self.agent.name}-http-ipc",
        )
        self._ipc_thread.start()
        self.agent.lg.debug("IPC processing thread started")

    def _stop_ipc_thread(self) -> None:
        """Stop IPC processing thread."""
        if self._ipc_thread is None:
            return
        self._ipc_shutdown.set()
        self._ipc_thread.join(timeout=2.0)
        if self._ipc_thread.is_alive():
            self.agent.lg.warning("IPC thread did not stop within timeout, may be orphaned")
        self._ipc_thread = None
        self.agent.lg.debug("IPC processing thread stopped")

    def _ipc_loop(self, poll_timeout: float = 0.1) -> None:
        """Background loop processing IPC requests."""
        assert self._server is not None

        inbox = self._server.inbox
        while not self._ipc_shutdown.is_set():
            try:
                key, request = inbox.recv(poll_timeout)
            except TimeoutError:
                continue
            try:
                inbox.reply(key, self.handle_request(request))
            except Exception as e:
                self.agent.lg.error("IPC request failed", extra={"exception": e})
                error = "Internal server error"
                inbox.reply(key, Response(id=request.id, success=False, error=error))

    # -------------------------------------------------------------------------
    # Request Handling
    # -------------------------------------------------------------------------

    def handle_request(self, request: Request) -> Response:
        """Handle an HTTP protocol request.

        Dispatches to the appropriate handler based on message type.

        Args:
            request: Protocol request message.

        Returns:
            Protocol response message.
        """
        from ....runtime.server.protocol.v1 import (
            CompleteRequest,
            FeedbackRequest,
            ForgetRequest,
            HealthRequest,
            RecallRequest,
            RememberRequest,
        )

        handlers: dict[str, Callable[[Request], Response]] = {
            HealthRequest.message_type: self._handle_health,
            CompleteRequest.message_type: self._handle_complete,
            RememberRequest.message_type: self._handle_remember,
            ForgetRequest.message_type: self._handle_forget,
            RecallRequest.message_type: self._handle_recall,
            FeedbackRequest.message_type: self._handle_feedback,
        }

        handler = handlers.get(request.message_type)
        if handler is None:
            return Response(
                id=request.id,
                success=False,
                error=f"Unknown message type: {request.message_type}",
            )

        return handler(request)

    def _handle_health(self, request: Request) -> Response:
        """Handle health check request."""
        from ....runtime.server.protocol.v1 import HealthResponse

        return HealthResponse(id=request.id, status="ok", agent_name=self.agent.name)

    def _handle_complete(self, request: Request) -> Response:
        """Handle completion request."""
        from ....runtime.server.protocol.v1 import CompleteRequest, CompleteResponse

        if self._handler is None:
            return self._complete_error(request.id, "No HTTP handler configured")

        req = (
            request
            if isinstance(request, CompleteRequest)
            else CompleteRequest(**request.model_dump())
        )
        try:
            result = self._handler.complete(query=req.query, system_prompt=req.system_prompt)
            return CompleteResponse(
                id=req.id,
                response_id=result.id,
                content=result.content,
                model=result.model,
                tokens_used=result.tokens_used,
            )
        except Exception as e:
            self.agent.lg.warning("complete request failed", extra={"exception": e})
            return self._complete_error(req.id, str(e))

    def _complete_error(self, request_id: str, error: str) -> Response:
        """Build a CompleteResponse error."""
        from ....runtime.server.protocol.v1 import CompleteResponse

        return CompleteResponse(
            id=request_id,
            success=False,
            error=error,
            response_id="",
            content="",
            model="",
            tokens_used=0,
        )

    def _handle_remember(self, request: Request) -> Response:
        """Handle remember request."""
        from ....runtime.server.protocol.v1 import RememberRequest, RememberResponse

        if self._handler is None:
            return RememberResponse(
                id=request.id, success=False, error="No HTTP handler configured", fact_id=-1
            )

        req = (
            request
            if isinstance(request, RememberRequest)
            else RememberRequest(**request.model_dump())
        )
        try:
            fact_id = self._handler.remember(fact=req.fact, category=req.category)
            return RememberResponse(id=req.id, fact_id=fact_id)
        except Exception as e:
            self.agent.lg.warning("remember request failed", extra={"exception": e})
            return RememberResponse(id=req.id, success=False, error=str(e), fact_id=-1)

    def _handle_forget(self, request: Request) -> Response:
        """Handle forget request."""
        from ....runtime.server.protocol.v1 import ForgetRequest, ForgetResponse

        if self._handler is None:
            return ForgetResponse(id=request.id, success=False, error="No HTTP handler configured")

        req = (
            request if isinstance(request, ForgetRequest) else ForgetRequest(**request.model_dump())
        )
        try:
            self._handler.forget(fact_id=req.fact_id)
            return ForgetResponse(id=req.id)
        except Exception as e:
            self.agent.lg.warning("forget request failed", extra={"exception": e})
            return ForgetResponse(id=req.id, success=False, error=str(e))

    def _handle_recall(self, request: Request) -> Response:
        """Handle recall request."""
        from ....runtime.server.protocol.v1 import RecallRequest, RecallResponse

        if self._handler is None:
            return RecallResponse(id=request.id, success=False, error="No HTTP handler configured")

        req = (
            request if isinstance(request, RecallRequest) else RecallRequest(**request.model_dump())
        )
        try:
            scored_facts = self._handler.recall(
                query=req.query,
                top_k=req.top_k,
                min_similarity=req.min_similarity,
                categories=req.categories,
            )
            return RecallResponse(id=req.id, facts=self._serialize_facts(scored_facts))
        except Exception as e:
            self.agent.lg.warning("recall request failed", extra={"exception": e})
            return RecallResponse(id=req.id, success=False, error=str(e))

    def _serialize_facts(self, scored_facts: Any) -> list[dict[str, Any]]:
        """Serialize scored facts for recall response."""
        return [
            {
                "fact_id": sf.entity.id,
                "content": sf.entity.content,
                "category": sf.entity.category,
                "similarity": sf.score,
            }
            for sf in scored_facts
        ]

    def _handle_feedback(self, request: Request) -> Response:
        """Handle feedback request."""
        from ....runtime.server.protocol.v1 import FeedbackRequest, FeedbackResponse

        if self._handler is None:
            return FeedbackResponse(
                id=request.id, success=False, error="No HTTP handler configured"
            )

        req = (
            request
            if isinstance(request, FeedbackRequest)
            else FeedbackRequest(**request.model_dump())
        )
        try:
            self._handler.feedback(
                response_id=req.response_id,
                signal=req.signal,
                correction=req.correction,
            )
            return FeedbackResponse(id=req.id)
        except Exception as e:
            self.agent.lg.warning("feedback request failed", extra={"exception": e})
            return FeedbackResponse(id=req.id, success=False, error=str(e))
