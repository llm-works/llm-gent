# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Unified agent registry for the swarm hub.

Single source of truth for agent membership, configuration, health,
and lifecycle state. Replaces the separate bus and runtime registries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from appinfra import DotDict

from ..bus.health import AgentHealth as AgentHealth
from ..bus.health import AgentRecord, HeartbeatRegistry
from ..bus.health import AgentType as AgentType
from ..bus.protocol import AgentStats
from ..runtime.link import Run


@dataclass
class AgentEntry(AgentRecord):
    """Registry entry for a connected agent.

    Combines membership, configuration, health, and lifecycle state
    in one record.
    """

    id: str
    agent_type: AgentType
    config: DotDict = field(default_factory=DotDict)
    capabilities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # Health tracking
    registered_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_heartbeat: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_run: datetime | None = None
    stats: AgentStats = field(default_factory=lambda: AgentStats())

    # Lifecycle
    restart_count: int = 0
    error: str | None = None  # how an injected agent ended that is not restarted any more
    run: Run | None = None  # an injected agent's, while it can be asked

    # Timeout for health derivation (seconds without heartbeat before dead).
    dead_timeout: float = 90.0

    def is_alive(self, timeout_secs: float | None = None) -> bool:
        """An injected agent: if it can be asked now. An external one: by its heartbeats."""
        if self.agent_type is AgentType.INJECTED:
            return self.run is not None
        return super().is_alive(timeout_secs)

    @property
    def health(self) -> AgentHealth:
        """An injected agent is healthy while it can be asked; an external one by its heartbeats."""
        if self.agent_type is AgentType.INJECTED:
            return AgentHealth.HEALTHY if self.is_alive() else AgentHealth.UNHEALTHY
        return super().health

    @property
    def schedule_interval(self) -> float | None:
        """Extract schedule interval from config."""
        schedule = self.config.get("schedule")
        if schedule and isinstance(schedule, dict):
            interval = schedule.get("interval")
            if interval is not None:
                try:
                    return float(interval)
                except (ValueError, TypeError):
                    return None
        return None


class Registry(HeartbeatRegistry[AgentEntry]):
    """Unified thread-safe agent registry.

    Tracks all agents in the swarm -- injected and external -- with
    their configuration, health, and lifecycle state.
    """

    def register(
        self,
        agent_id: str,
        agent_type: AgentType = AgentType.EXTERNAL,
        config: DotDict | None = None,
        capabilities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentEntry:
        """Register an agent. Re-registering updates entry (preserves restart_count)."""
        now = datetime.now(UTC)
        with self._lock:
            existing = self._agents.get(agent_id)
            entry = AgentEntry(
                id=agent_id,
                agent_type=agent_type,
                config=config or DotDict(),
                capabilities=capabilities or [],
                metadata=metadata or {},
                registered_at=now,
                last_heartbeat=now,
                stats=existing.stats if existing else AgentStats(),
                restart_count=existing.restart_count if existing else 0,
                dead_timeout=self._dead_timeout,
            )
            self._put(entry)
            return entry

    def claim(
        self,
        agent_id: str,
        agent_type: AgentType,
        config: DotDict | None = None,
        capabilities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentEntry | None:
        """:meth:`register` an agent unless its name is taken; None if it is.

        An external agent's name is not taken for an external one: it registers again.
        """
        with self._lock:
            holder = self._agents.get(agent_id)
            if holder is not None and AgentType.INJECTED in (holder.agent_type, agent_type):
                return None
            return self.register(agent_id, agent_type, config, capabilities, metadata)

    def run_started(self, agent_id: str, run: Run) -> bool:
        """An injected agent can be asked through ``run``; False if it is not registered."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is None or entry.agent_type is not AgentType.INJECTED:
                return False
            entry.run = run
            entry.stats = AgentStats()  # it counts anew
            return True

    def run_reported(self, agent_id: str, run: Run, stats: AgentStats) -> None:
        """``run`` of an injected agent has sent its stats."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is not None and entry.run is run:
                self._keep_stats(entry, stats)

    def run_ended(self, agent_id: str, run: Run) -> None:
        """An injected agent can be asked through ``run`` no more."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is not None and entry.run is run:  # else its next run has started
                entry.run = None

    def get(self, agent_id: str) -> AgentEntry | None:
        """Get an agent's entry."""
        with self._lock:
            return self._agents.get(agent_id)

    def heartbeat(self, agent_id: str, stats: AgentStats | None = None) -> bool:
        """An external agent has sent a heartbeat; False if none of that name is registered."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is None or entry.agent_type is AgentType.INJECTED:
                return False
            entry.last_heartbeat = datetime.now(UTC)
            if stats is not None:
                self._keep_stats(entry, stats)
            return True

    def _keep_stats(self, entry: AgentEntry, stats: AgentStats) -> None:
        """Take over an agent's ``stats``; the caller holds the lock."""
        if stats.ticks > entry.stats.ticks:
            entry.last_run = datetime.now(UTC)
        entry.stats = stats

    def list_agents(self) -> list[AgentEntry]:
        """Get all registered agents."""
        with self._lock:
            return list(self._agents.values())

    def get_by_type(self, agent_type: AgentType) -> list[AgentEntry]:
        """Get agents of a specific type."""
        with self._lock:
            return [a for a in self._agents.values() if a.agent_type == agent_type]
