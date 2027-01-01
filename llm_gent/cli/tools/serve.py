# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Serve tool - starts the agent gateway server."""

from __future__ import annotations

import argparse
import signal
from typing import TYPE_CHECKING, Any

from appinfra import DotDict
from appinfra.app.tools import Tool, ToolConfig


if TYPE_CHECKING:
    from ...core.traits.builtin.memory import MemoryConfig
    from ...hub import Hub
    from ...platform import PlatformServiceConfig, RunningPlatform
    from ...server.config import AgentServerConfig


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
        from ...server.config import AgentServerConfig

        raw_config = self.app.config or DotDict()
        config = AgentServerConfig.from_dict(raw_config)
        self._apply_cli_overrides(config)

        with self._create_platform(config) as platform:
            self._start_agents(platform.hub, config)
            self._log_startup(config, platform.hub)
            self._wait_for_the_end(platform)

        return 0

    def _create_platform(self, config: AgentServerConfig) -> RunningPlatform:
        """The platform that the agents run on and the web server under it, started."""
        from ...platform import Factory as PlatformFactory

        return PlatformFactory(self.lg).create(self._platform_config(config))

    def _platform_config(self, config: AgentServerConfig) -> PlatformServiceConfig:
        """The platform's settings, with the command line's variables for its agents' configs."""
        from ...platform import PlatformServiceConfig

        return PlatformServiceConfig(
            llm=config.llm,
            memory=self._create_learn_config(config),
            hub=config.hub,
            http=config.server,
            variables=self._parse_env_vars(),
        )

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
            schema=config.learn.schema_,
            adapters=config.learn.adapters,
            # Note: identity is set per-agent in factory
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

    def _wait_for_the_end(self, platform: RunningPlatform) -> None:
        """Wait until ``platform`` has ended: after a SIGTERM or SIGINT, or by itself."""
        asked = False

        def handle(signum: int, frame: Any) -> None:
            """Have the platform end, without waiting, as the handler of a signal."""
            nonlocal asked
            # Once, and set first: a second signal may come in the middle of the retire()
            if not asked:
                asked = True
                self.lg.info("shutdown signal received")
                platform.retire()

        signal.signal(signal.SIGTERM, handle)
        signal.signal(signal.SIGINT, handle)
        platform.wait()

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
