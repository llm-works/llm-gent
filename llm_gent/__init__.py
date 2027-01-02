# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors
#
# Maintained by LLM Works LLC (https://llm-works.ai) and contributors.

"""Agent framework with learning capabilities."""

from importlib.metadata import PackageNotFoundError, version

from llm_kelt.core.types import ScoredEntity
from llm_kelt.memory.atomic import Fact

from .agents.default import Factory as AgentFactory
from .core.agent import Agent, Identity
from .core.cost import CostCallback
from .core.cost import Tracker as CostTracker
from .core.errors import AgentError, ConfigError
from .core.llm import Caller as LLMCaller
from .core.llm import (
    CompletionResult,
    HTTPBackend,
    LLMBackend,
    LLMError,
    Message,
    StructuredOutputError,
)
from .core.task import Task, TaskCompletion, TaskResult, TaskStatus
from .core.tools import (
    BaseTool,
    CompleteTaskTool,
    FetchResult,
    FileReadTool,
    FileWriteTool,
    FunctionTool,
    HTTPFetchTool,
    RecallTool,
    Registry,
    RememberTool,
    ShellTool,
    Tool,
    ToolCall,
    ToolCallResult,
    ToolExecutionResult,
    ToolResult,
    WebFetchTool,
    WebSearchBackend,
    WebSearchBackendFactory,
    WebSearchTool,
)
from .core.tools.factory import Factory as ToolFactory
from .core.traits import (
    BaseTrait,
    BusBinding,
    BusTrait,
    Directive,
    DirectiveTrait,
    HTTPBinding,
    HTTPCall,
    HTTPError,
    HTTPTrait,
    ManifestNotFoundError,
    MemoryBinding,
    MemoryConfig,
    MemoryTrait,
    MethodTrait,
    RatingBinding,
    RatingConfig,
    RatingTrait,
    SAIAConfig,
    SAIATrait,
    ScopedTrait,
    ToolsTrait,
    TrainingConfig,
    TrainingTrait,
    Trait,
    TraitBinding,
)
from .core.traits.factory import Factory as TraitFactory
from .platform import Factory as PlatformFactory
from .platform import Platform, PlatformService, PlatformServiceConfig, RunningPlatform
from .schema import (
    SchemaManager,
    SchemaMode,
    SchemaState,
    SchemaStatus,
    SchemaVersionError,
    ensure_schema,
)


try:
    __version__ = version("llm-gent")
except PackageNotFoundError:
    __version__ = "0.0.0.dev0"

__all__ = [
    # Agents
    "Agent",
    "Identity",
    # Cost
    "CostCallback",
    "CostTracker",
    # Errors
    "AgentError",
    "ConfigError",
    # Platform
    "Platform",
    "PlatformService",
    "PlatformServiceConfig",
    "RunningPlatform",
    # Factories
    "AgentFactory",
    "PlatformFactory",
    "ToolFactory",
    "TraitFactory",
    # Tools
    "BaseTool",
    "CompleteTaskTool",  # cq: keep re-exports llm_gent.core.tools' list
    "FetchResult",
    "FileReadTool",
    "FileWriteTool",
    "FunctionTool",
    "HTTPFetchTool",
    "RecallTool",
    "RememberTool",
    "ShellTool",
    "WebFetchTool",
    "WebSearchBackend",
    "WebSearchBackendFactory",
    "WebSearchTool",
    "Tool",
    "ToolCall",
    "ToolCallResult",
    "ToolExecutionResult",
    "Registry",
    "ToolResult",
    # Traits
    "BaseTrait",
    "BusBinding",
    "BusTrait",
    "Directive",
    "DirectiveTrait",
    "ManifestNotFoundError",
    "MemoryBinding",
    "MemoryConfig",
    "MemoryTrait",
    "MethodTrait",
    "RatingBinding",
    "RatingConfig",
    "RatingTrait",
    "SAIAConfig",
    "SAIATrait",
    "ScopedTrait",
    "Trait",
    "TraitBinding",
    "TrainingConfig",
    "TrainingTrait",
    # HTTP
    "HTTPBinding",
    "HTTPCall",
    "HTTPError",
    "HTTPTrait",
    # LLM
    "CompletionResult",
    "HTTPBackend",
    "LLMBackend",
    "LLMCaller",
    "LLMError",
    "Message",
    "StructuredOutputError",
    # Memory
    "Fact",
    "ScoredEntity",
    # Tasks
    "Task",
    "TaskCompletion",
    "TaskResult",
    "TaskStatus",
    # Tools trait
    "ToolsTrait",
    # Schema management
    "SchemaManager",
    "SchemaMode",
    "SchemaState",
    "SchemaStatus",
    "SchemaVersionError",
    "ensure_schema",
]
