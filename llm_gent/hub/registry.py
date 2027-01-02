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
from appinfra.runtime import Chan, ChanClosedError, Latest, Task

from ..bus.health import AgentHealth as AgentHealth
from ..bus.health import AgentRecord, HeartbeatRegistry
from ..bus.health import AgentType as AgentType
from ..bus.protocol import AgentStats
from ..runtime.link import Activity, Run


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
    http: bool = False  # it can be asked over HTTP; for an injected agent, as its latest run said

    # Health tracking
    registered_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_heartbeat: datetime = field(default_factory=lambda: datetime.now(UTC))
    # What it has done; an injected agent's closes as its run ends
    activity: Latest[Activity] = field(default_factory=lambda: Latest(Activity()))

    # Lifecycle
    restart_count: int = 0
    task: Task | None = None  # an injected agent's latest run's
    _run: Run | None = field(default=None, init=False, repr=False)

    # Timeout for health derivation (seconds without heartbeat before dead).
    dead_timeout: float = 90.0

    @property
    def stats(self) -> AgentStats:
        """The agent's stats, as it last sent them."""
        return self.activity.get().stats

    @property
    def last_run(self) -> datetime | None:
        """When the agent completed its last cycle; None before its first."""
        return self.activity.get().last_run

    @property
    def run(self) -> Run | None:
        """What an injected agent is asked through, while it can be."""
        return None if self.activity.is_closed() else self._run

    @property
    def error(self) -> str | None:
        """How an injected agent's latest run has ended; None while it runs or if it was stopped."""
        if self.task is None:
            return None
        with self.task.ended() as end:
            done = end.wait(0) if end.is_settled() else None
        if done is None or done.cancelled:
            return None
        if done.error is None:
            return "the agent's run() has returned"
        return f"{type(done.error).__name__}: {done.error}"

    def run_started(self, run: Run, activity: Chan[Activity], http: bool) -> None:
        """An injected agent can be asked through ``run``, until ``activity`` closes."""
        self.http = http  # first, as what follows has it asked
        self._run = run  # then this: the last run's activity is closed, and hides it
        self.activity = Latest(Activity(last_run=self.last_run))  # its stats count anew
        try:
            self.activity.follow(activity)
        except ChanClosedError:  # its process has ended meanwhile
            self.activity.close()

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
        http: bool = False,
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
                http=http,
                registered_at=now,
                last_heartbeat=now,
                activity=Latest(existing.activity.get() if existing else Activity()),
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
        http: bool = False,
    ) -> AgentEntry | None:
        """:meth:`register` an agent unless its name is taken; None if it is.

        An external agent's name is not taken for an external one: it registers again.
        """
        with self._lock:
            holder = self._agents.get(agent_id)
            if holder is not None and AgentType.INJECTED in (holder.agent_type, agent_type):
                return None
            return self.register(agent_id, agent_type, config, capabilities, metadata, http)

    def run_spawned(self, agent_id: str, task: Task) -> None:
        """``task`` is a run of an injected agent, its first or a restart; ignored for any other."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is not None and entry.agent_type is AgentType.INJECTED:
                entry.task = task

    def run_started(self, agent_id: str, run: Run, activity: Chan[Activity], http: bool) -> bool:
        """As :meth:`AgentEntry.run_started`; False if no injected agent of that name is there."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is None or entry.agent_type is not AgentType.INJECTED:
                return False
            entry.run_started(run, activity, http)
            return True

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
                ran = stats.ticks > entry.stats.ticks
                entry.activity.set(Activity(stats, datetime.now(UTC) if ran else entry.last_run))
            return True

    def list_agents(self) -> list[AgentEntry]:
        """Get all registered agents."""
        with self._lock:
            return list(self._agents.values())

    def get_by_type(self, agent_type: AgentType) -> list[AgentEntry]:
        """Get agents of a specific type."""
        with self._lock:
            return [a for a in self._agents.values() if a.agent_type == agent_type]
