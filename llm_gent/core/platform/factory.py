# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Platform factory: builds a process's :class:`Platform` from config."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, TypeVar

from appinfra import DotDict
from appinfra.log import Logger
from appinfra.runtime import Runtime
from llm_infer.client import ChatClient, EmbeddingClient
from llm_infer.client import Factory as LLMClientFactory
from llm_kelt.core import Database

from ...bus.client import Link
from ..role import Role
from ..tools.factory import Factory as ToolFactory
from ..traits.builtin.bus import BusTrait
from ..traits.builtin.memory import MemoryTrait
from ..traits.builtin.rating import RatingTrait
from ..traits.builtin.training import TrainingConfig, TrainingTrait
from ..traits.factory import Factory as TraitFactory
from ..traits.registry import Registry as TraitRegistry
from ._platform import Closeable, Platform, SAIAFactory, close_resources, stop_traits
from .config import Config


if TYPE_CHECKING:  # it needs the hub, which needs this package
    from .service import PlatformServiceConfig, RunningPlatform

PlatformT = TypeVar("PlatformT", bound=Platform)


class Factory:
    """Builds a :class:`Platform`: the clients and factories a process's agents and runs share.

    The model router and, with memory configured, the memory database, chat
    client and embedder are built once here and injected; the platform owns
    and closes them. A client given through :meth:`with_llm` is used instead
    of building a router, and stays the caller's to close. The platform's
    SAIA factory is the one given through :meth:`with_saia_factory`; without
    one, the platform builds no SAIA and a step reading ``ctx.saia`` raises.
    The platform's trait registry holds the shared :class:`TrainingTrait`, on
    the memory section's ``schema`` and ``adapters`` (empty without one), and,
    with memory configured, the shared :class:`MemoryTrait`, whose memory
    schema is prepared here, and the :class:`RatingTrait` over it and the
    router. With :meth:`with_bus`, it holds the :class:`BusTrait` of the program's bus.
    Each agent binds the scoped ones it uses (memory, rating, bus) and holds
    its own binding of each; training it reaches directly.

    Example:
        async with PlatformFactory(lg).from_config({}) as platform:
            ...

        with PlatformFactory(lg).create({"llm": llm_settings}) as platform:
            platform.spawn(AgentFactory(platform).create("You are a writer.", name="writer"))
            print(platform.hub.ask("writer", "Hello").response)

        llm = LLMClientFactory(lg).openai(base_url="http://localhost:8000/v1")
        platform = PlatformFactory(lg).with_llm(llm).from_config({})
    """

    def __init__(self, lg: Logger) -> None:
        """Initialize the factory.

        Args:
            lg: Logger for the platform and the clients it builds.
        """
        self._lg = lg
        self._llm: ChatClient | None = None
        self._saia_factory: SAIAFactory = _NoSAIAFactory()
        self._bus: Link | None = None

    def with_bus(self, link: Link) -> Factory:
        """A copy of this factory whose platforms' agents can use the bus ``link`` leads to."""
        factory = copy.copy(self)
        factory._bus = link
        return factory

    def with_llm(self, client: ChatClient) -> Factory:
        """A copy of this factory whose platforms use ``client`` as their model router.

        The caller keeps ownership: the platform does not close ``client``.
        """
        factory = copy.copy(self)
        factory._llm = client
        return factory

    def with_saia_factory(self, saia_factory: SAIAFactory) -> Factory:
        """A copy of this factory whose platforms build their SAIAs with ``saia_factory``."""
        factory = copy.copy(self)
        factory._saia_factory = saia_factory
        return factory

    def from_config(self, config: Config | Mapping[str, Any]) -> Platform:
        """Build the platform described by ``config``.

        Args:
            config: A platform :class:`Config`, or a mapping validated into one.

        Returns:
            The platform, owning the clients built here.
        """
        settings = config if isinstance(config, Config) else Config.model_validate(config)
        return self._build(settings, Platform)

    def create(
        self, config: PlatformServiceConfig | Mapping[str, Any], runtime: Runtime | None = None
    ) -> RunningPlatform:
        """Start a platform with a hub, and agents under it, that runs until it is closed.

        Args:
            config: The settings, or a mapping validated into them: the sections of
                :meth:`from_config`, ``hub`` and ``variables``.
            runtime: The program's. Without it the platform makes one of its own: a program that
                has a runtime and does not pass it ends up with two.

        Raises:
            ValueError: The factory has a bus: the platform's is its hub's.
            RuntimeError: On an event loop's thread, which the start would block: there, call it
                through ``asyncio.to_thread()``.
            Exception: What the start failed with, such as a ``zmq.ZMQError`` for a port in use.
        """
        from .service import PlatformServiceConfig, start  # needs the hub, which needs this package

        if self._bus is not None:
            raise ValueError("a platform with a hub has the hub's bus: leave out with_bus()")
        settings = (
            config
            if isinstance(config, PlatformServiceConfig)
            else PlatformServiceConfig.model_validate(config)
        )
        return start(self._lg, settings, self, runtime)

    def _build(self, settings: Config, platform_class: Callable[..., PlatformT]) -> PlatformT:
        """A ``platform_class`` of the parts that ``settings`` describe."""
        router_config = settings.router_config()
        owned: list[Closeable] = []
        try:
            router = self._router(router_config, owned)
            memory = self._memory(settings.memory, owned)
            traits = self._traits(router, memory)
            traits.register(_training(self._lg, settings.memory))
            _start_traits(self._lg, traits)  # platform traits run from here until close()
        except Exception:
            close_resources(self._lg, owned)
            raise
        trait_factory = TraitFactory(self._lg)
        self._lg.debug(
            "platform built",
            extra={"default": router_config.get("default"), "memory": memory is not None},
        )
        return platform_class(
            self._lg,
            config=settings,
            llm=router,
            saia_factory=self._saia_factory,
            trait_factory=trait_factory,
            tool_factory=ToolFactory(self._lg),
            traits=traits,
            owned=owned,
        )

    def _router(self, router_config: dict[str, Any], owned: list[Closeable]) -> ChatClient:
        """The injected client, or a router built from ``router_config`` and owned."""
        if self._llm is not None:
            return self._llm
        router = LLMClientFactory(self._lg).from_config(DotDict(router_config))
        owned.append(router)
        return router

    def _traits(self, router: ChatClient, memory: MemoryTrait | None) -> TraitRegistry:
        """The traits a platform has only with memory, or with a bus."""
        traits = TraitRegistry(self._lg)
        if memory is not None:
            traits.register(memory)
            traits.register(RatingTrait(self._lg, router, memory))
        if self._bus is not None:
            traits.register(BusTrait(self._bus))
        return traits

    def _memory(
        self, memory_config: dict[str, Any] | None, owned: list[Closeable]
    ) -> MemoryTrait | None:
        """The shared memory trait and its clients, when the memory settings name a database.

        The trait prepares the memory schema here, once for the platform.
        """
        if not memory_config or "db" not in memory_config:
            return None
        from appinfra.db.pg import PG

        database = Database(self._lg, PG(self._lg, memory_config["db"]))
        owned.append(_DisposeOnClose(database))
        client_factory = LLMClientFactory(self._lg)
        chat_client = client_factory.from_config(DotDict(memory_config.get("llm") or {}))
        owned.append(chat_client)
        embedder = _embedder(client_factory, memory_config)
        if embedder is not None:
            owned.append(embedder)
        return MemoryTrait(
            self._lg,
            DotDict(memory_config),
            database=database,
            chat_client=chat_client,
            embedder=embedder,
        )


def _embedder(
    client_factory: LLMClientFactory, memory_config: Mapping[str, Any]
) -> EmbeddingClient | None:
    """The memory embedder, when the settings name an ``embedder_url``."""
    url = memory_config.get("embedder_url")
    if not url:
        return None
    embedder: EmbeddingClient = client_factory.embeddings(
        base_url=url,
        model=memory_config.get("embedder_model", "default"),
        timeout=memory_config.get("embedder_timeout", 30.0),
    )
    return embedder


def _training(lg: Logger, memory_config: Mapping[str, Any] | None) -> TrainingTrait:
    """The shared training trait, on the memory section's ``schema`` and ``adapters``.

    Without either, every adapter lookup falls back to the default schema.
    """
    source = memory_config or {}
    return TrainingTrait(
        lg, TrainingConfig(schema=source.get("schema"), adapters=source.get("adapters"))
    )


def _start_traits(lg: Logger, traits: TraitRegistry) -> None:
    """Start the platform's traits.

    When one fails to start, it is stopped (releasing what it acquired before
    failing), then the ones started before it in reverse.
    """
    started: list[Any] = []
    for trait in traits.all():
        try:
            trait.on_start()
        except Exception:
            stop_traits(lg, [trait, *started[::-1]])
            raise
        started.append(trait)


class _NoSAIAFactory:
    """The SAIA factory of a platform built without one: building a SAIA raises."""

    def build(self, role: Role) -> Any:
        """Raise: a platform built without a SAIA factory builds no SAIA."""
        raise RuntimeError(
            f"this platform builds no SAIA (role {role.name!r}): build it with "
            f"PlatformFactory(lg).with_saia_factory(...), or pass saia_factory= to Platform"
        )


class _DisposeOnClose:
    """Closes a kelt :class:`Database` by disposing its engine and pool."""

    def __init__(self, database: Database) -> None:
        """Wrap ``database``; nothing is disposed until :meth:`close`."""
        self._database = database

    def close(self) -> None:
        """Dispose the database's engine and connection pool."""
        self._database.dispose()
