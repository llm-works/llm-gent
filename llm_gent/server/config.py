# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Typed configuration for agent server.

Parses raw YAML config into typed Pydantic models.
"""

from __future__ import annotations

from typing import Any, Literal

from appinfra import DotDict
from appinfra.app.fastapi.config import ApiConfig
from pydantic import BaseModel, Field, field_validator

from ..core.traits.builtin.directive import Directive
from ..hub import HubConfig


class LearnBackendConfig(BaseModel):
    """Learn trait backend configuration.

    Note: profile_id is deprecated. Each agent now specifies its own
    identity configuration in agent YAML (name and optional context_key).
    """

    model_config = {"populate_by_name": True}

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


class TaskConfig(BaseModel):
    """An agent's task: what it is to do, and its limits."""

    description: str
    output_schema: dict[str, Any] | None = None
    max_iterations: int = 10
    """Maximum LLM round-trips before stopping. 0 means no limit."""
    timeout_secs: float = 0
    """Maximum seconds for task execution. 0 means no limit."""


class ScheduleConfig(BaseModel):
    """When an agent runs by itself."""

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


class AgentConfig(BaseModel):
    """Configuration of a single agent: an entry of the server's ``agents`` section.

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

    task: TaskConfig
    """Primary task configuration."""

    tools: dict[str, dict[str, Any]] = {}
    """Tool configurations keyed by tool type."""

    schedule: ScheduleConfig | None = None
    """Optional automatic execution schedule."""

    chat: dict[str, Any] | None = None
    """The agent answers questions; its sessions' settings (max_tokens, compact_threshold, etc.).

    Without it the agent has no chat."""

    bus: dict[str, Any] | None = None
    """A prompt agent is on the bus: other agents can ask it by name.

    To ask them takes code of its own, with ``agent.require(BusTrait)``; its model has no tool
    for it. The section has no settings yet: ``bus: {}``. Any other agent, and one with a
    ``traits.required``, lists ``bus`` there. Without either only the hub can ask the agent."""

    http: dict[str, Any] | None = None
    """A prompt agent answers over HTTP, under ``/agents/{name}`` at the server's address.

    The section has no settings: ``http: {}``. Any other agent, and one with a
    ``traits.required``, lists ``http`` there. Without either it can only be listed and stopped
    there."""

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
        """Add bus, http, directive, method, tools and schedule when set."""
        if self.bus is not None:
            config["bus"] = self.bus
        if self.http is not None:
            config["http"] = self.http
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


class AgentServerConfig(BaseModel):
    """Complete server configuration.

    Loaded from llm_gent/etc/llm-gent.yaml:

        server:
          host: 0.0.0.0
          port: 8080
          response_timeout: 60.0
          ipc:
            max_pending: 100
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

    # extra holds for the keys of ApiConfig and what is in it too, as they are dataclasses
    model_config = {"arbitrary_types_allowed": True, "extra": "forbid"}

    server: ApiConfig
    """HTTP server settings (appinfra ApiConfig)."""

    llm: dict[str, Any]
    """LLM backend configuration (see llm-infer LLMClient.from_config)."""

    learn: LearnBackendConfig | None = None
    """Optional learn backend for memory/feedback."""

    hub: HubConfig = Field(default_factory=HubConfig)
    """Hub/bus configuration."""

    agents: dict[str, AgentConfig] = {}
    """Agent definitions keyed by name."""

    @field_validator("hub")
    @classmethod
    def _port_is_fixed(cls, hub: HubConfig) -> HubConfig:
        """Refuse any free port: ``GET /bus/config`` tells other programs the one that is set."""
        if hub.router_port == 0:
            raise ValueError("router_port must not be 0: the server tells other programs the port")
        return hub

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
        return cls.model_validate(
            {
                "server": _with_defaults(raw.get("server")),
                "llm": raw.get("llm", {}),
                "learn": raw.get("learn"),
                "hub": raw.get("hub", {}),
                "agents": raw.get("agents", {}),
            }
        )


def _with_defaults(server: Any) -> Any:
    """The ``server`` section with the defaults; what is no section stays, for the model to refuse."""
    # An empty section is None, as is an included file's with every setting commented out
    server = {} if server is None else server
    if not isinstance(server, dict):
        return server
    uvicorn = server.get("uvicorn")
    return {"port": 8080, **server, "uvicorn": {} if uvicorn is None else uvicorn}
