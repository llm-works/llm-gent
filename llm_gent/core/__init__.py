# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Core agent framework components.

This package contains the core abstractions for building agents:
- runnable: Runnable interface for executable agents
- agent: Base Agent class with trait composition
- config: Agent configuration
- conversation: Conversation management utilities
- errors: Core exceptions
- factory: Factory classes for creating traits and tools
- task: Task definitions and results
- role, run: what a step asks a SAIA instance for (Role), and what a run is (Run);
  what runs share, the platform, is in llm_gent.platform
- traits: Composable agent behaviors (SAIA, LLM, HTTP, Learn, etc.)
- tools: Tool definitions and registry
- llm: LLM backend abstractions
"""

from llm_kelt.conversation import (
    Compactor,
    Conversation,
    SlidingWindowCompactor,
    SummarizingCompactor,
)
from llm_kelt.conversation import (
    Config as ConversationConfig,
)

from .agent import Agent, ChatAnswer, ExecutionResult
from .errors import (
    AgentError,
    ConfigError,
    DuplicateTraitError,
    TraitError,
    TraitNotFoundError,
)
from .role import Role
from .run import Run
from .runnable import Runnable
from .task import Task, TaskResult
from .tools.factory import Factory as ToolFactory
from .traits.factory import Factory as TraitFactory


__all__ = [
    # Runnable
    "ChatAnswer",
    "ExecutionResult",
    "Runnable",
    # Agents
    "Agent",
    # Errors
    "AgentError",
    "ConfigError",
    "DuplicateTraitError",
    "TraitError",
    "TraitNotFoundError",
    # Factories
    "ToolFactory",
    "TraitFactory",
    # Conversation (from llm-kelt)
    "Compactor",
    "ConversationConfig",
    "Conversation",
    "SlidingWindowCompactor",
    "SummarizingCompactor",
    # Tasks
    "Task",
    "TaskResult",
    # Runs
    "Role",
    "Run",
]
