# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Factory for prompt agents: from a prompt in one call, or from a YAML/dict configuration."""

from __future__ import annotations

import asyncio
import functools
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, cast, overload

from appinfra import DotDict
from appinfra.log import Logger, create_lg
from llm_infer.client import ChatClient
from llm_infer.client import Factory as LLMClientFactory
from llm_kelt.conversation import DbSessionStorage, SessionStorage

from ...core._platform import Closeable, Platform, close_resources
from ...core._platform import Factory as PlatformFactory
from ...core.agent import Agent as CoreAgent
from ...core.agent import Factory as BaseFactory
from ...core.errors import ConfigError
from ...core.llm.caller import Caller
from ...core.tools import FunctionTool, Tool
from ...core.tools.names import ToolName
from ...core.traits import TraitName
from ...core.traits.builtin.memory import MemoryTrait
from ...core.traits.builtin.saia import SAIAConfig, SAIATrait
from ...core.traits.builtin.tools import ToolsTrait
from .agent import Agent, ChatAgent


if TYPE_CHECKING:
    from llm_saia import Backend


_SECTION_TRAITS = (("directive", TraitName.DIRECTIVE), ("method", TraitName.METHOD))
"""Config sections a prompt agent declares, and the trait each one attaches."""

_MEMORY_TOOLS = (ToolName.REMEMBER, ToolName.RECALL)
"""Tools that need a MemoryTrait."""


class Factory(BaseFactory):
    """Makes agents that answer with a model (:class:`llm_gent.AgentFactory`).

    :meth:`create` makes one that is ready to ask; :meth:`from_config` builds one from a config
    and leaves starting and stopping it to the caller. Closing the factory, or leaving its
    ``with`` block, stops the agents it created.

    Example:
        with AgentFactory(llm="http://localhost:8000/v1") as factory:
            agent = factory.create("You are a concise assistant.")
            print(agent.ask("Say hello world.").content)
    """

    agent_class = Agent  # Use default prompt-based agent

    # A prompt agent gets these traits plus the ones its config's sections declare
    # (see _determine_required_traits); traits.required in the config overrides both.
    required_traits = []
    default_tools = {}  # Tools specified in YAML config

    @overload
    def __init__(self, platform: Platform) -> None: ...

    @overload
    def __init__(self, *, llm: str | Mapping[str, Any]) -> None: ...

    def __init__(
        self, platform: Platform | None = None, *, llm: str | Mapping[str, Any] | None = None
    ) -> None:
        """A factory on ``platform``, or on one of its own that it closes.

        Args:
            platform: The platform the agents run on; it stays the caller's to close.
            llm: Where the model is: the address of an OpenAI-compatible server, or llm-infer's
                settings (``base_url``, ``model``, ``api_key``, ...). Without a ``model``, the
                first one the server lists.
        """
        self._opened: list[Closeable] = []
        if platform is None and llm is not None:
            platform, self._opened = _open_platform(llm)
        elif platform is None or llm is not None:
            raise TypeError("AgentFactory takes either a platform or llm=, where the model is")
        super().__init__(platform)
        self._backend: Backend | None = None
        self._session_storage = _session_storage(platform)
        self._agents: dict[ChatAgent, None] = {}  # those create() made that run, oldest first
        self._closed = False
        self._lock = threading.Lock()  # of a create() and a close() at once, one goes first

    def __enter__(self) -> Self:
        """The factory, closed at the end of the block."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the factory."""
        self.close()

    def close(self) -> None:
        """Stop the agents :meth:`create` made, last first, then close what the factory opened.

        It does not wait for an ask under way on another thread, which may fail at its next model
        call. On a thread with a running event loop, its last connections to the model stay open
        until the factory is garbage-collected: ``await asyncio.to_thread(factory.close)`` there.
        """
        with self._lock:
            self._closed = True
            agents = list(self._agents)[::-1]
        for agent in agents:
            try:
                agent.stop()
            except Exception as e:
                self._lg.warning("agent stop failed", extra={"agent": agent.name, "exception": e})
            self._agents.pop(agent, None)  # it is still there if its stop failed
        opened, self._opened = self._opened, []
        close_resources(self._lg, opened)

    def create(
        self,
        prompt: str = "",
        *,
        name: str = "",
        tools: Sequence[Tool | Callable[..., Any]] = (),
        max_iterations: int = 50,
    ) -> ChatAgent:
        """An agent ready to ask, which runs until it is stopped or the factory closes.

        One that is started again after a stop is its caller's to stop.

        Args:
            prompt: What the agent is and does: its system prompt.
            name: Its name; on a platform with memory, what its sessions are kept under. It has
                no memory of its own until ``agent.use(MemoryTrait)``.
            tools: What it can use, next to the factory's ``default_tools``: tools, or functions
                with a docstring and type hints (:class:`~llm_gent.FunctionTool`).
            max_iterations: The model calls one answer may take; 0 for no limit. One cut short by
                it has ``success`` False. Saving an answer to memory takes another call.

        Raises:
            ConfigError: No name on a platform with memory.
            RuntimeError: The factory is closed.
        """
        if not name and self._platform.traits.has(MemoryTrait):
            raise ConfigError(
                "an agent on a platform with memory needs a name: its sessions are kept under it"
            )
        config = {
            "identity": {"name": name or "agent"},
            "directive": prompt,
            "chat": {},
            "max_iterations": max_iterations,
        }
        agent = cast(ChatAgent, self.from_config(config))  # the chat section makes it one
        _add_tools(agent, tools)
        agent.start()
        self._keep(agent)
        return agent

    def _keep(self, agent: ChatAgent) -> None:
        """Hold ``agent`` until it stops, for :meth:`close` to stop; if closed already, stop it."""
        with self._lock:
            if not self._closed:
                self._agents[agent] = None
                agent.on_stop(functools.partial(self._agents.pop, agent, None))
                return
        agent.stop()
        raise RuntimeError("the agent factory is closed")

    def _new_agent(self, agent_class: type[CoreAgent], config: DotDict) -> CoreAgent:
        """A prompt agent; with a ``chat`` section, a :class:`ChatAgent` whose sessions
        persist where the platform's memory lives.

        The default ``Agent`` class becomes ``ChatAgent``; a factory's own class
        must be one. A factory's own ``ChatAgent`` class has chat without the section.

        Raises:
            ConfigError: A ``chat`` section for a factory's own class without chat.
        """
        if "chat" not in config and not issubclass(agent_class, ChatAgent):
            return super()._new_agent(agent_class, config)
        chat_class = ChatAgent if agent_class is Agent else agent_class
        if not issubclass(chat_class, ChatAgent):
            raise ConfigError(
                f"{agent_class.__name__} has no chat: create() and a config's chat section need an "
                "agent_class that is a ChatAgent"
            )
        return chat_class(self._lg, self._platform, config, session_storage=self._session_storage)

    def _get_backend(self) -> Backend:
        """The SAIA backend over the platform's shared router, made on first use."""
        if self._backend is None:
            from llm_infer.client import SAIAAdapter

            self._backend = SAIAAdapter(client=self._platform.llm)
        return self._backend

    def from_config(self, config: dict[str, Any], variables: dict[str, str] | None = None) -> Agent:
        """Build a prompt agent from a config; the caller starts and stops it.

        Its ``task.description`` is what ``run_once()`` runs. ``variables`` are what the
        config's ``{{VAR}}`` patterns stand for.
        """
        # Agent reads default_prompt from the top level of its config
        task_config = config.get("task", {})
        config["default_prompt"] = task_config.get("description", config.get("default_prompt", ""))

        # Convert to DotDict once for consistent usage
        dotdict_config = DotDict(config)

        # The base handles identity, traits, tools, and variable substitution
        agent = super().from_config(dotdict_config, variables)

        # Add SAIA trait and event handlers (prompt-agent specific)
        self._add_saia_trait(agent, dotdict_config)  # type: ignore[arg-type]
        self._configure_event_handlers(agent, dotdict_config)  # type: ignore[arg-type]

        # Add HTTP trait if configured (handled separately from base factory)
        self._add_http_trait(agent, dotdict_config)  # type: ignore[arg-type]

        return agent  # type: ignore[return-value]

    def _determine_required_traits(self, config: DotDict) -> list[TraitName]:
        """The factory's ``required_traits`` plus the traits the config's sections declare.

        ``directive`` and ``method`` sections attach their traits, a ``bus`` section,
        also an empty one, the BusTrait. Memory tools
        (``remember`` / ``recall``) attach a MemoryTrait when the platform has
        memory; without it those tools are skipped, as the tool factory reports.
        A config's ``traits.required`` replaces both.
        """
        if "required" in config.get("traits", {}):
            return super()._determine_required_traits(config)
        traits = [name for section, name in _SECTION_TRAITS if config.get(section)]
        if config.get("bus") is not None:
            traits.append(TraitName.BUS)
        tools = config.get("tools") or {}
        if self._platform.traits.has(MemoryTrait) and any(t in tools for t in _MEMORY_TOOLS):
            traits.append(TraitName.MEMORY)
        return list(dict.fromkeys([*self.required_traits, *traits]))

    def _add_saia_trait(self, agent: Agent, config: dict[str, Any]) -> None:
        """Add SAIATrait for LLM operations."""
        # Build system prompt from identity and method traits
        system_prompt = self._build_system_prompt(agent)

        saia_config = SAIAConfig(
            terminal_tool=config.get("terminal_tool", "complete_task"),
            max_iterations=_task_setting(config, "max_iterations"),
            timeout_secs=_task_setting(config, "timeout_secs"),
            system_prompt=system_prompt,
        )
        agent.add_trait(SAIATrait(agent, self._get_backend(), saia_config))

    def _add_http_trait(self, agent: Agent, config: dict[str, Any]) -> None:
        """Add HTTPTrait with HTTPHandler if HTTP is configured.

        Args:
            agent: Agent instance to add HTTP trait to.
            config: Configuration dictionary (may contain 'http' section).
        """
        http_config_dict = config.get("http")
        if not http_config_dict:
            return

        from ...core.traits.builtin.http import HTTPConfig, HTTPTrait
        from .http import HTTPHandler

        # Create HTTPHandler to handle protocol methods; its model calls use the platform's router
        handler = HTTPHandler(agent, Caller(self._lg, self._platform.llm))

        # Parse HTTP config (dict with host, port, title, description)
        http_config = HTTPConfig(**http_config_dict)

        # Create and attach HTTPTrait with handler
        agent.add_trait(HTTPTrait(agent, config=http_config, handler=handler))
        self._lg.debug("http trait added", extra={"agent": agent.name})

    def _build_system_prompt(self, agent: Agent) -> str | None:
        """Build system prompt from identity and method traits."""
        # Deferred import to avoid circular dependency
        from ...core.traits.builtin.directive import DirectiveTrait, MethodTrait

        parts: list[str] = []

        directive_trait = agent.get(DirectiveTrait)
        if directive_trait is not None:
            parts.append(directive_trait.directive.prompt)

        method_trait = agent.get(MethodTrait)
        if method_trait is not None:
            parts.append(f"## Method\n{method_trait.method}")

        if not parts:
            return None

        return "\n\n".join(parts)

    def _configure_event_handlers(self, agent: Agent, config: dict[str, Any]) -> None:
        """Configure event handlers from YAML config.

        Registers default handlers (chronological for schedule, semantic for question).
        If events are specified in config, use those settings instead.

        Args:
            agent: The agent to configure handlers for.
            config: Agent configuration dict (may contain 'events' section).
        """
        events_config = config.get("events", {})

        # Default event configurations
        defaults = {
            "schedule": {"recall_strategy": "chronological", "recall_limit": 5},
            "question": {"recall_strategy": "semantic", "recall_limit": 5},
        }

        # Merge defaults with user config (user overrides defaults)
        for event_name, default_config in defaults.items():
            user_config = events_config.get(event_name, {})
            event_config = {**default_config, **user_config}
            handler = self._create_event_handler(agent, event_name, event_config)
            agent._dispatcher.on(event_name, handler)

    def _create_event_handler(
        self, agent: Agent, event_name: str, event_config: dict[str, Any]
    ) -> Any:
        """Create an event handler from configuration.

        Args:
            agent: The agent this handler is for.
            event_name: Name of the event (schedule, question).
            event_config: Event configuration dict with recall_strategy, etc.

        Returns:
            Async handler function.
        """
        recall_strategy = event_config.get("recall_strategy", "chronological")
        recall_limit = event_config.get("recall_limit", 5)

        async def handler(**kwargs: Any) -> Any:
            """Custom event handler from YAML config."""
            task = kwargs.get("task") or kwargs.get("question", "")
            return await agent.handle_task(
                task=task,
                recall_strategy=recall_strategy,
                recall_limit=recall_limit,
            )

        return handler


def _open_platform(llm: str | Mapping[str, Any]) -> tuple[Platform, list[Closeable]]:
    """A platform on the model ``llm`` names, and what to close, in order, when done with it.

    The packaged ``etc/llm.yaml`` is left out: it would add backends and retries nobody asked for.
    """
    lg = _own_lg()
    settings = {"base_url": llm} if isinstance(llm, str) else llm
    client = LLMClientFactory(lg).from_config(
        DotDict({"type": "openai_compatible", "model": "auto", **settings})
    )
    platform = PlatformFactory(lg).with_llm(client).from_config({})
    return platform, [platform, _OwnClient(client)]


@dataclass(frozen=True)
class _OwnClient:
    """The model's client of a factory given no platform."""

    client: ChatClient

    def close(self) -> None:
        """Close the async side, which the asks use, with the sync one, once no call is running."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.client.aclose())
        else:  # it takes a loop of its own, and this thread has one running
            self.client.close()


_OWN_LG_LOCK = threading.Lock()


def _own_lg() -> Logger:
    """The logger of factories given no platform, for warnings."""
    with _OWN_LG_LOCK:  # the cache alone lets two threads both create it
        return _create_own_lg()


@functools.cache
def _create_own_lg() -> Logger:
    """The logger, made once: a process can create one of a name only once."""
    return create_lg("llm_gent.AgentFactory", "warning")


def _add_tools(agent: Agent, tools: Sequence[Tool | Callable[..., Any]]) -> None:
    """Give ``agent``, not started yet, ``tools`` next to those it has."""
    if not tools:
        return
    trait = agent.get(ToolsTrait)
    if trait is None:
        trait = ToolsTrait(agent)
        agent.add_trait(trait)
    for tool in tools:
        trait.register(tool if isinstance(tool, Tool) else FunctionTool(tool))


def _session_storage(platform: Platform) -> SessionStorage | None:
    """Session storage in the memory database and schema; ``None`` on a platform without memory."""
    memory = platform.traits.get(MemoryTrait)
    if memory is None:
        return None
    database = memory.database.scoped(memory.default_schema)
    return DbSessionStorage(platform.logger, database.session)


def _task_setting(config: dict[str, Any], key: str) -> Any:
    """``task.<key>`` (where the agent YAML sets it), else top-level ``<key>``, else 0 (no limit)."""
    task_config = config.get("task") or {}
    return task_config.get(key, config.get(key, 0))
