# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Typed configuration for agent server.

Parses raw YAML config into typed Pydantic models.
"""

from __future__ import annotations

from typing import Any, Literal

from appinfra import DotDict
from appinfra.app.fastapi.config import ApiConfig
from pydantic import BaseModel, Field

from ...core.traits.builtin.directive import Directive


class LearnBackendConfig(BaseModel):
    """Learn trait backend configuration.

    Note: profile_id is deprecated. Each agent now specifies its own
    identity configuration in agent YAML (name and optional context_key).
    """

    db: dict[str, Any]
    """Database configuration dict (url, extensions, etc.)."""
    profile_id: str | None = None
    """Legacy profile ID (deprecated, use per-agent identity config instead)."""
    embedder_url: str | None = None
    embedder_model: str = "default"
    embedder_timeout: float = 30.0
    """Embedder timeout in seconds."""
    training: dict[str, Any] | None = None
    """Training configuration (default profiles, etc.)."""
    adapters: dict[str, Any] | None = None
    """Adapter configuration (lora base_path, etc.)."""
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    """The memory's database schema, ``name`` and ``enforce``; ``schema`` is pydantic's own name."""


class TaskConfigYAML(BaseModel):
    """Task configuration from YAML."""

    description: str
    output_schema: dict[str, Any] | None = None
    max_iterations: int = 10
    """Maximum LLM round-trips before stopping. 0 means no limit."""
    timeout_secs: float = 0
    """Maximum seconds for task execution. 0 means no limit."""


class ScheduleConfigYAML(BaseModel):
    """Schedule configuration from YAML."""

    interval: int
    """Seconds between automatic executions."""


class EventHandlerConfig(BaseModel):
    """Event handler configuration for declarative behavior.

    Defines how the agent should behave for specific events (schedule, question).
    Maps to memory strategies and prompt composition.
    """

    recall_strategy: Literal["chronological", "semantic"] = "chronological"
    """Memory recall strategy: 'chronological' for recency, 'semantic' for relevance."""

    recall_limit: int = 5
    """Maximum number of past solutions to recall."""

    compose_layers: list[str] = ["identity", "context", "task"]
    """Prompt composition layers (identity, method, context, task/question)."""


class AgentConfigYAML(BaseModel):
    """Configuration for a single agent from YAML.

    Example:
        codebase-explorer:
          class: prompt
          enabled: true
          identity: |
            You are a codebase exploration agent.
            You value curiosity over speed, insight over coverage.
          method: |
            - Start with high-level structure
            - Read important files first
            - Follow interesting patterns deeper
          task:
            description: Explore the codebase
          tools:
            shell: {allowed_commands: [grep, find]}
          schedule:
            interval: 600
    """

    enabled: bool = True
    """Whether this agent is enabled. Disabled agents are not registered."""

    execution: Literal["process", "thread"] = "process"
    """Execution mode: 'process' for subprocess isolation, 'thread' for in-process."""

    type_: Literal["prompt", "programmatic"] = Field(alias="type", default="prompt")
    """Agent type: 'prompt' for YAML-only, 'programmatic' for custom Python."""

    module: str | None = None
    """Module path for programmatic agents (e.g., 'my_agents.my_agent')."""

    factory: str = "Factory"
    """Factory class name for programmatic agents (default: 'Factory')."""

    identity: dict[str, Any] = {}
    """Identity configuration for agent (name and optional context_key)."""

    config: dict[str, Any] = {}
    """Agent-specific configuration passed to __init__."""

    directive: Directive | str | None = None
    """Agent's directive - why it exists (string or Directive object)."""

    method: str | None = None
    """Agent's operational method - how it works."""

    task: TaskConfigYAML
    """Primary task configuration."""

    tools: dict[str, dict[str, Any]] = {}
    """Tool configurations keyed by tool type."""

    schedule: ScheduleConfigYAML | None = None
    """Optional automatic execution schedule."""

    chat: dict[str, Any] | None = None
    """The agent answers questions; its sessions' settings (max_tokens, compact_threshold, etc.).

    Without it the agent has no chat."""

    bus: dict[str, Any] | None = None
    """A prompt agent is on the bus: other agents can ask it by name.

    To ask them takes code of its own, with ``agent.require(BusTrait)``; its model has no tool
    for it. The section has no settings yet: ``bus: {}``. Any other agent, and one with a
    ``traits.required``, lists ``bus`` there. Without either only the hub can ask the agent."""

    events: dict[str, EventHandlerConfig] = {}
    """Event handlers keyed by event name (schedule, question)."""

    # Allow extra fields (rating, max_retries, etc.) to pass through from YAML
    model_config = {"populate_by_name": True, "extra": "allow"}

    def factory_config(self, name: str) -> DotDict:
        """The config an agent factory builds agent ``name`` from, as ``llm-gent serve`` passes it.

        Programmatic agents get module, factory and config; prompt agents
        get chat and events. Fields this schema does not declare
        (rating, max_retries, …) pass through unchanged.
        """
        config = DotDict()
        config["name"] = name
        config["type"] = self.type_
        config["execution"] = self.execution
        config["task"] = self.task.model_dump()
        config["identity"] = self.identity
        self._add_type_fields(config)
        self._add_optional_fields(config)
        if self.__pydantic_extra__:
            config.update(self.__pydantic_extra__)
        return config

    def _add_type_fields(self, config: DotDict) -> None:
        """Add the fields of a programmatic or a prompt agent."""
        if self.type_ == "programmatic":
            config["module"] = self.module
            config["factory"] = self.factory
            config["config"] = self.config
            return
        if self.chat is not None:
            config["chat"] = self.chat
        if self.events:
            config["events"] = {name: handler.model_dump() for name, handler in self.events.items()}

    def _add_optional_fields(self, config: DotDict) -> None:
        """Add bus, directive, method, tools and schedule when set."""
        if self.bus is not None:
            config["bus"] = self.bus
        if self.directive is not None:
            config["directive"] = (
                self.directive if isinstance(self.directive, str) else self.directive.model_dump()
            )
        if self.method is not None:
            config["method"] = self.method
        if self.tools:
            config["tools"] = self.tools
        if self.schedule is not None:
            config["schedule"] = self.schedule.model_dump()


class HubConfigYAML(BaseModel):
    """Hub/bus configuration from YAML.

    Controls the bus's port and health monitoring settings.
    The hub is always enabled — the ``enabled`` field is reserved for
    future use.

    Example::

        hub:
          router_port: 5555
          lost_after: 15
          dead_timeout: 90
          health_check_interval: 30
          max_restarts: 3
          restart_window: 300
          stop_timeout: 30
    """

    router_port: int = Field(default=5555, ge=1, le=65535)
    """The port the buses of other programs connect to."""

    lost_after: float = Field(default=15.0, gt=0)
    """Seconds without a word on a request to another program before that is taken for gone.

    Also how long a connection may be silent, or take for one message, before it is given up. A
    program that gets its bus config from ``GET /bus/config`` has the same.
    """

    dead_timeout: float = Field(default=90.0, gt=0)
    """Seconds without a heartbeat before another program's agent is unhealthy; dead after twice."""

    health_check_interval: float = Field(default=30.0, gt=0)
    """Seconds between health check sweeps."""

    max_restarts: int = Field(default=3, ge=0)
    """Restarts of a failed injected agent allowed within ``restart_window``; then it is given up."""

    restart_window: float = Field(default=300.0, gt=0)
    """Seconds in which ``max_restarts`` restarts are counted."""

    stop_timeout: float = Field(default=30.0, gt=0)
    """Seconds an agent has to end after its stop.

    Past them its process is killed; a thread is left running. A stop over REST is answered
    only once the agent has ended or its time is up: keep ``server.response_timeout`` higher.
    A service manager's stop limit for the server should be at least 10 seconds higher, too.
    """


class AgentServerConfig(BaseModel):
    """Complete server configuration.

    Loaded from llm_gent/etc/llm-gent.yaml:

        server:
          host: 0.0.0.0
          port: 8080
          uvicorn: !include './uvicorn.yaml'

        llm: !include './llm.yaml'

        learn:
          db: !include './infra.yaml#dbs.main'

        hub:
          router_port: 5555

        agents:
          codebase-explorer:
            class: prompt
            ...
    """

    model_config = {"arbitrary_types_allowed": True}

    server: ApiConfig
    """HTTP server settings (appinfra ApiConfig)."""

    llm: dict[str, Any]
    """LLM backend configuration (see llm-infer LLMClient.from_config)."""

    learn: LearnBackendConfig | None = None
    """Optional learn backend for memory/feedback."""

    hub: HubConfigYAML = Field(default_factory=HubConfigYAML)
    """Hub/bus configuration."""

    agents: dict[str, AgentConfigYAML] = {}
    """Agent definitions keyed by name."""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AgentServerConfig:
        """Create config from raw YAML dict.

        Args:
            raw: Raw configuration dictionary from YAML.

        Returns:
            Validated AgentServerConfig.

        Raises:
            ValidationError: If config is invalid.
        """
        from appinfra.app.fastapi.config import UvicornConfig

        # Parse server config into ApiConfig
        server_raw = raw.get("server", {})
        uvicorn_raw = server_raw.get("uvicorn", {})

        server = ApiConfig(
            host=server_raw.get("host", "0.0.0.0"),
            port=server_raw.get("port", 8080),
            response_timeout=server_raw.get("response_timeout", 60.0),
            uvicorn=UvicornConfig(**uvicorn_raw) if uvicorn_raw else UvicornConfig(),
        )

        return cls(
            server=server,
            llm=raw.get("llm", {}),
            learn=raw.get("learn"),
            hub=raw.get("hub", {}),
            agents=raw.get("agents", {}),
        )
