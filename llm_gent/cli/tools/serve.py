# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Serve tool - starts the agent gateway server."""

from __future__ import annotations

import argparse
import signal
from collections.abc import Callable, Generator, Hashable, Iterator
from contextlib import closing, contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any

from appinfra import DotDict
from appinfra.app.fastapi import Lazy, Server, ServerBuilder
from appinfra.app.tools import Tool, ToolConfig
from appinfra.runtime import Inbox, Runtime
from appinfra.service import Services


if TYPE_CHECKING:
    from ...bus.protocol import Response as BusResponse
    from ...bus.transport import ZMQCoordinatorBus
    from ...core.platform import Config as PlatformConfig
    from ...core.platform import Platform
    from ...core.traits.builtin.memory import MemoryConfig
    from ...hub import Hub, HubConfig
    from ...runtime.server import AgentServerConfig
    from ...runtime.server.config import HubConfigYAML
    from ...runtime.server.protocol.base import Request, Response
    from ...runtime.server.protocol.management import AskAgentRequest


class ServeTool(Tool):
    """Start the agent gateway server."""

    def __init__(self, parent: Any = None) -> None:
        config = ToolConfig(name="serve", help_text="Start the agent gateway server")
        super().__init__(parent, config)

    def add_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--host",
            help="Host to bind to (overrides config)",
        )
        parser.add_argument(
            "--port",
            type=int,
            help="Port to bind to (overrides config)",
        )
        parser.add_argument(
            "-e",
            "--env",
            action="append",
            metavar="KEY=VALUE",
            dest="env_vars",
            help="Set environment variable for agent configs (e.g., -e CODEBASE_PATH=/path/to/code)",
        )

    def _parse_env_vars(self) -> dict[str, str]:
        """Parse -e KEY=VALUE arguments into a dict."""
        env_vars = {}
        if self.args.env_vars:
            for item in self.args.env_vars:
                if "=" in item:
                    key, value = item.split("=", 1)
                    env_vars[key] = value
        return env_vars

    def run(self, **kwargs: Any) -> int:
        from ...runtime.server import AgentServerConfig

        raw_config = self.app.config or DotDict()
        config = AgentServerConfig.from_dict(raw_config)
        self._apply_cli_overrides(config)

        with self._running_hub(config) as hub:
            self._start_agents(hub, config)
            self._log_startup(config, hub)
            self._run_server(config, hub)

        return 0

    @contextmanager
    def _running_hub(self, config: AgentServerConfig) -> Iterator[Hub]:
        """The hub on this program's one runtime, with its bus and platform; all end with the block."""
        from ...bus.transport import ZMQCoordinatorBus
        from ...core.platform import Config as PlatformConfig
        from ...core.platform import Factory as PlatformFactory

        hub_config = self._hub_config(config.hub)
        platform_config = PlatformConfig(llm=config.llm, memory=self._create_learn_config(config))
        bus = ZMQCoordinatorBus(self.lg, hub_config.bus)
        platforms = PlatformFactory(self.lg).with_bus(bus.link())
        with platforms.from_config(platform_config) as platform, Runtime(self.lg) as runtime:
            bus.bind()
            hub = self._create_hub(hub_config, runtime, bus, platform, platform_config)
            services = Services.start(runtime)
            try:
                services.spawn(bus).wait_ready()
                hub.start()
                yield hub
            finally:
                hub.stop()
                services.cancel(hub_config.stop_timeout).join()

    def _create_learn_config(self, config: AgentServerConfig) -> MemoryConfig | None:
        """Build the platform learn-block dict from server configuration.

        Creates a template config with global settings (llm, db, embedder). Each
        agent resolves its own identity from agent YAML. The returned dict is
        the whole ``learn:`` block: MemoryTrait reads memory-side fields
        (llm, db, embedder_*, training), TrainingTrait reads training-side
        fields (schema, adapters).
        """
        from ...core.traits.builtin.memory import MemoryConfig

        if config.learn is None:
            return None

        return MemoryConfig(
            llm=config.llm,
            db=config.learn.db,
            embedder_url=config.learn.embedder_url,
            embedder_model=config.learn.embedder_model,
            embedder_timeout=config.learn.embedder_timeout,
            training=config.learn.training,
            schema=config.learn.schema,
            adapters=config.learn.adapters,
            # Note: identity is set per-agent in factory
        )

    def _create_hub(
        self,
        config: HubConfig,
        runtime: Runtime,
        bus: ZMQCoordinatorBus,
        platform: Platform,
        platform_config: PlatformConfig,
    ) -> Hub:
        """Create the hub, its agents' configs filled in from the command line's variables."""
        from ...hub import Hub

        return Hub(
            self.lg,
            config,
            runtime,
            bus,
            platform,
            platform_config,
            variables=self._parse_env_vars(),
        )

    @staticmethod
    def _hub_config(hub_yaml: HubConfigYAML) -> HubConfig:
        """The hub's settings from the server config's ``hub`` section."""
        from ...bus.transport import CoordinatorBusConfig
        from ...hub import HubConfig

        return HubConfig(
            bus=CoordinatorBusConfig(
                router_port=hub_yaml.router_port, lost_after=hub_yaml.lost_after
            ),
            dead_timeout=hub_yaml.dead_timeout,
            health_check_interval=hub_yaml.health_check_interval,
            max_restarts=hub_yaml.max_restarts,
            restart_window=hub_yaml.restart_window,
            stop_timeout=hub_yaml.stop_timeout,
        )

    def _log_startup(self, config: AgentServerConfig, hub: Hub) -> None:
        """Log server startup information."""
        agents = [a.id for a in hub.registry.list_agents()]
        self.lg.info(
            "agent server started",
            extra={
                "host": config.server.host,
                "port": config.server.port,
                "agents": agents,
                "bus_router_port": config.hub.router_port,
            },
        )

    def _run_server(
        self,
        config: AgentServerConfig,
        hub: Hub,
    ) -> None:
        """Run the server with signal handling."""

        shutdown_state = {"requested": False}

        def do_shutdown() -> None:
            if not shutdown_state["requested"]:
                shutdown_state["requested"] = True
                hub.stop()

        self._install_signal_handlers(do_shutdown)
        server = self._build_server(config)

        try:
            server.start_subprocess()

            def is_shutdown() -> bool:
                return shutdown_state["requested"] or not server.is_running

            assert server.inbox is not None  # as _build_server() gives it IPC
            self._ipc_loop(hub, server.inbox, config.server.response_timeout, is_shutdown)
        finally:
            server.stop()
            do_shutdown()

    def _install_signal_handlers(self, do_shutdown: Callable[[], None]) -> None:
        """Have SIGTERM and SIGINT call ``do_shutdown``, bounded as ``Hub.stop()`` is."""

        def shutdown_handler(signum: int, frame: Any) -> None:
            self.lg.info("shutdown signal received")
            do_shutdown()

        signal.signal(signal.SIGTERM, shutdown_handler)
        signal.signal(signal.SIGINT, shutdown_handler)

    def _build_server(self, config: AgentServerConfig) -> Server:
        """Build the FastAPI server with subprocess mode and IPC; its inbox takes the requests.

        The routes are built in the server's process (``Lazy``): a FastAPI router does not pickle.
        """
        bus = config.hub.model_dump(include={"router_port", "lost_after"})
        return (
            ServerBuilder(self.lg, "agent-gateway")
            .with_config(config.server)
            .subprocess.with_ipc()
            .with_response_timeout(config.server.response_timeout)
            .done()
            .routes.with_router(Lazy("llm_gent.runtime.server.management:create_management_routes"))
            .with_router(Lazy("llm_gent.runtime.server.management:create_bus_routes", bus))
            .done()
            .uvicorn.with_config(config.server.uvicorn)
            .done()
            .build()
        )

    def _ipc_loop(
        self,
        hub: Hub,
        inbox: Inbox,
        response_timeout: float,
        is_shutdown: Callable[[], bool],
        poll_timeout: float = 0.1,
    ) -> None:
        """Answer the FastAPI subprocess's requests until shutdown.

        One at a time: an agent has ``response_timeout`` seconds, as its caller waits no longer.
        """
        from ...runtime.server.protocol.base import Response

        while not is_shutdown():
            try:
                key, request = inbox.recv(poll_timeout)
            except TimeoutError:
                continue
            try:
                self._answer(hub, inbox, key, request, response_timeout)
            except Exception as e:
                self.lg.error("IPC request failed", extra={"exception": e})
                error = "Internal server error"
                inbox.reply(key, Response(id=request.id, success=False, error=error))

    def _answer(
        self, hub: Hub, inbox: Inbox, key: Hashable, request: Request, timeout: float
    ) -> None:
        """Answer one request: an ask with the agent's reply, chunk by chunk."""
        from ...runtime.server.protocol.management import AskAgentRequest

        if not isinstance(request, AskAgentRequest):
            inbox.reply(key, self._handle_request(hub, request, timeout))
            return
        with closing(_forward(hub, request, timeout)) as chunks:
            for chunk in chunks:
                if not inbox.reply(key, chunk, final=getattr(chunk, "is_final", True)):
                    return  # its caller has left

    def _get_ipc_handlers(self, timeout: float) -> dict[str, Callable[..., Response]]:
        """Get mapping of message types to handlers."""
        from ...runtime.server.protocol.management import (
            FeedbackAgentRequest,
            GetAgentRequest,
            GetInsightsRequest,
            ListAgentsRequest,
            MgmtHealthRequest,
            StartAgentRequest,
            StopAgentRequest,
        )

        return {
            MgmtHealthRequest.message_type: self._handle_health,
            ListAgentsRequest.message_type: self._handle_list_agents,
            GetAgentRequest.message_type: self._handle_get_agent,
            StartAgentRequest.message_type: self._handle_start_agent,
            StopAgentRequest.message_type: self._handle_stop_agent,
            FeedbackAgentRequest.message_type: partial(self._handle_feedback_agent, timeout),
            GetInsightsRequest.message_type: self._handle_get_insights,
        }

    def _handle_request(self, hub: Hub, request: Request, timeout: float) -> Response:
        """Dispatch IPC request to appropriate handler; an agent has ``timeout`` seconds."""
        from ...runtime.server.protocol.base import Response

        handler = self._get_ipc_handlers(timeout).get(request.message_type)
        if handler is None:
            return Response(
                id=request.id,
                success=False,
                error=f"Unknown message type: {request.message_type}",
            )

        return handler(hub, request)

    def _handle_health(self, hub: Hub, request: Request) -> Response:
        """Handle health check request."""
        from ...runtime.server.protocol.management import MgmtHealthResponse

        return MgmtHealthResponse(
            id=request.id,
            status="ok",
            agent_count=hub.registry.count,
        )

    def _handle_list_agents(self, hub: Hub, request: Request) -> Response:
        """Handle list agents request."""
        from ...runtime.server.protocol.management import ListAgentsResponse

        agents = hub.registry.list_agents()
        return ListAgentsResponse(
            id=request.id,
            agents=[self._agent_entry_to_dict(a) for a in agents],
        )

    def _handle_get_agent(self, hub: Hub, request: Request) -> Response:
        """Handle get agent request."""
        from ...runtime.server.protocol.management import (
            GetAgentRequest,
            GetAgentResponse,
        )

        req = (
            request
            if isinstance(request, GetAgentRequest)
            else GetAgentRequest(**request.model_dump())
        )
        entry = hub.registry.get(req.agent_name)
        if entry is None:
            return GetAgentResponse(
                id=req.id,
                success=False,
                error=f"Agent not found: {req.agent_name}",
            )

        return GetAgentResponse(
            id=req.id,
            name=entry.id,
            status=entry.health.value,
            cycle_count=entry.stats.ticks,
            last_run=entry.last_run.isoformat() if entry.last_run else None,
            error=entry.error,
            schedule_interval=int(entry.schedule_interval) if entry.schedule_interval else None,
        )

    def _handle_start_agent(self, hub: Hub, request: Request) -> Response:
        """Handle start agent request."""
        from ...runtime.server.protocol.management import StartAgentResponse

        # TODO: start_agent needs config -- this HTTP handler needs rework
        return StartAgentResponse(
            id=request.id, success=False, error="Dynamic start not yet supported via HTTP"
        )

    def _handle_stop_agent(self, hub: Hub, request: Request) -> Response:
        """Handle stop agent request."""
        from ...runtime.server.protocol.management import (
            StopAgentRequest,
            StopAgentResponse,
        )

        req = (
            request
            if isinstance(request, StopAgentRequest)
            else StopAgentRequest(**request.model_dump())
        )
        try:
            hub.stop_agent(req.agent_name)
            return StopAgentResponse(id=req.id, name=req.agent_name, status="stopped")
        except KeyError:
            return StopAgentResponse(
                id=req.id, success=False, error=f"Agent not found: {req.agent_name}"
            )

    def _handle_feedback_agent(self, timeout: float, hub: Hub, request: Request) -> Response:
        """Handle feedback request, which the agent has ``timeout`` seconds to take."""
        from ...runtime.server.protocol.management import (
            FeedbackAgentRequest,
            FeedbackAgentResponse,
        )

        req = (
            request
            if isinstance(request, FeedbackAgentRequest)
            else FeedbackAgentRequest(**request.model_dump())
        )
        try:
            hub.feedback(req.agent_name, req.message, timeout=timeout)
            return FeedbackAgentResponse(id=req.id)
        except Exception as e:
            return FeedbackAgentResponse(id=req.id, success=False, error=str(e))

    def _handle_get_insights(self, hub: Hub, request: Request) -> Response:
        """Handle get insights request."""
        from ...runtime.server.protocol.management import (
            GetInsightsRequest,
            GetInsightsResponse,
        )

        req = (
            request
            if isinstance(request, GetInsightsRequest)
            else GetInsightsRequest(**request.model_dump())
        )
        insights = hub.get_insights(req.agent_name, limit=req.limit)
        return GetInsightsResponse(id=req.id, insights=insights)

    def _agent_entry_to_dict(self, entry: Any) -> dict[str, Any]:
        """Convert AgentEntry to dict for response."""
        return {
            "name": entry.id,
            "status": entry.health.value,
            "cycle_count": entry.stats.ticks,
            "last_run": entry.last_run.isoformat() if entry.last_run else None,
            "error": entry.error,
            "schedule_interval": entry.schedule_interval,
        }

    def _start_agents(self, hub: Hub, config: AgentServerConfig) -> None:
        """Start agents from configuration."""
        for name, agent_config in config.agents.items():
            if not agent_config.enabled:
                self.lg.debug("skipping disabled agent", extra={"agent": name})
                continue

            config_dict = agent_config.factory_config(name)
            try:
                if agent_config.schedule is not None:
                    hub.start_agent(name, config_dict)
                else:
                    # Message-only agent: start with runner for ask/feedback
                    hub.start_agent(name, config_dict)
            except Exception as e:
                self.lg.error("failed to start agent", extra={"agent": name, "exception": e})

    def _apply_cli_overrides(self, config: Any) -> None:
        """Apply command-line overrides to config."""
        if self.args.host:
            config.server.host = self.args.host
        if self.args.port:
            config.server.port = self.args.port


def _forward(hub: Hub, req: AskAgentRequest, timeout: float) -> Generator[BusResponse]:
    """The agent's reply to the ask ``req`` carries, chunk by chunk, as the agent sends it.

    A failure to get the reply (no such agent, a timeout) is its last chunk.
    """
    from ...bus.protocol import AskResponse

    try:
        reply = hub.forward(req.agent_name, req.ask, timeout)
    except KeyError:
        yield AskResponse(id=req.id, success=False, error=f"Agent not found: {req.agent_name}")
        return
    try:
        yield from reply
    except Exception as e:
        yield AskResponse(id=req.id, success=False, error=str(e))
