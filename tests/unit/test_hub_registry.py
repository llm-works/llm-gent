# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for the hub unified agent registry."""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from appinfra import DotDict

from llm_gent.bus.protocol import AgentStats
from llm_gent.hub.registry import AgentEntry, AgentHealth, AgentType, Registry


pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# AgentEntry
# ---------------------------------------------------------------------------


class TestAgentEntryIsAlive:
    """Tests for AgentEntry.is_alive()."""

    def test_alive_within_default_timeout(self):
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL)
        assert entry.is_alive() is True

    def test_dead_after_default_timeout(self):
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, dead_timeout=10.0)
        entry.last_heartbeat = datetime.now(UTC) - timedelta(seconds=15)
        assert entry.is_alive() is False

    def test_custom_timeout_overrides_default(self):
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, dead_timeout=10.0)
        entry.last_heartbeat = datetime.now(UTC) - timedelta(seconds=5)
        assert entry.is_alive(timeout_secs=3.0) is False

    def test_custom_timeout_keeps_alive(self):
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, dead_timeout=2.0)
        entry.last_heartbeat = datetime.now(UTC) - timedelta(seconds=3)
        assert entry.is_alive(timeout_secs=10.0) is True


class TestAgentEntryHealth:
    """Tests for AgentEntry.health property."""

    def test_healthy(self):
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, dead_timeout=60.0)
        assert entry.health == AgentHealth.HEALTHY

    def test_unhealthy(self):
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, dead_timeout=10.0)
        entry.last_heartbeat = datetime.now(UTC) - timedelta(seconds=15)
        assert entry.health == AgentHealth.UNHEALTHY

    def test_dead(self):
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, dead_timeout=10.0)
        entry.last_heartbeat = datetime.now(UTC) - timedelta(seconds=25)
        assert entry.health == AgentHealth.DEAD


class TestAgentEntryScheduleInterval:
    """Tests for AgentEntry.schedule_interval property."""

    def test_no_schedule_key(self):
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, config=DotDict())
        assert entry.schedule_interval is None

    def test_schedule_with_interval(self):
        cfg = DotDict({"schedule": {"interval": 300}})
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, config=cfg)
        assert entry.schedule_interval == 300.0

    def test_schedule_string_interval(self):
        cfg = DotDict({"schedule": {"interval": "120"}})
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, config=cfg)
        assert entry.schedule_interval == 120.0

    def test_schedule_non_numeric_interval(self):
        cfg = DotDict({"schedule": {"interval": "never"}})
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, config=cfg)
        assert entry.schedule_interval is None

    def test_schedule_none_interval(self):
        cfg = DotDict({"schedule": {"interval": None}})
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, config=cfg)
        assert entry.schedule_interval is None

    def test_schedule_not_dict(self):
        cfg = DotDict({"schedule": "daily"})
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, config=cfg)
        assert entry.schedule_interval is None

    def test_schedule_missing_interval_key(self):
        cfg = DotDict({"schedule": {"cron": "0 * * * *"}})
        entry = AgentEntry(id="a", agent_type=AgentType.EXTERNAL, config=cfg)
        assert entry.schedule_interval is None


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class TestRegistryClaim:
    """claim(): a name for one agent, unless another holds it."""

    @pytest.mark.parametrize("agent_type", [AgentType.INJECTED, AgentType.EXTERNAL])
    def test_a_free_name_is_registered(self, agent_type):
        reg = Registry()

        entry = reg.claim("bot", agent_type, DotDict({"key": "val"}), ["search"], {"v": 1})

        assert entry is reg.get("bot")
        assert (entry.agent_type, entry.capabilities) == (agent_type, ["search"])
        assert (entry.config.get("key"), entry.metadata) == ("val", {"v": 1})

    @pytest.mark.parametrize(
        ("holder", "claimant"),
        [
            (AgentType.INJECTED, AgentType.EXTERNAL),
            (AgentType.EXTERNAL, AgentType.INJECTED),
            (AgentType.INJECTED, AgentType.INJECTED),
        ],
    )
    def test_a_name_held_is_refused_and_its_entry_kept(self, holder, claimant):
        reg = Registry()
        entry = reg.register("bot", holder)

        assert reg.claim("bot", claimant) is None

        assert reg.get("bot") is entry

    def test_an_external_agent_registers_again(self):
        """As after a restart of its program."""
        reg = Registry()
        reg.claim("bot", AgentType.EXTERNAL, capabilities=["v1"])

        assert reg.claim("bot", AgentType.EXTERNAL, capabilities=["v2"]) is not None

        assert reg.get("bot").capabilities == ["v2"]


class TestRegistryRuns:
    """The runs of an injected agent: its health and stats are those of the one that is up."""

    @pytest.fixture
    def reg(self):
        """A registry with an injected agent "a"."""
        reg = Registry(dead_timeout=10.0)
        reg.register("a", AgentType.INJECTED)
        return reg

    def test_healthy_while_a_run_is_up(self, reg):
        entry, run = reg.get("a"), MagicMock()
        assert entry.health is AgentHealth.UNHEALTHY

        assert reg.run_started("a", run) is True
        assert (entry.health, entry.run) == (AgentHealth.HEALTHY, run)

        reg.run_ended("a", run)
        assert (entry.health, entry.run) == (AgentHealth.UNHEALTHY, None)

    def test_time_passing_changes_nothing(self, reg):
        """An agent without cycles has nothing to tell, for as long as it runs."""
        reg.run_started("a", MagicMock())
        reg.get("a").last_heartbeat = datetime.now(UTC) - timedelta(days=1)

        assert reg.get("a").health is AgentHealth.HEALTHY
        assert reg.healthy_count == 1

    def test_one_that_is_not_up_is_not_cleaned_up_as_dead(self, reg):
        """Its stop does that: its name is taken until then."""
        reg.get("a").last_heartbeat = datetime.now(UTC) - timedelta(days=1)

        assert reg.cleanup_dead() == []

    def test_a_run_of_an_agent_that_is_not_injected_is_refused(self, reg):
        reg.register("ext", AgentType.EXTERNAL)

        assert reg.run_started("ext", MagicMock()) is False
        assert reg.run_started("ghost", MagicMock()) is False

    def test_its_stats_are_kept(self, reg):
        run = MagicMock()
        reg.run_started("a", run)

        reg.run_reported("a", run, AgentStats(ticks=2))

        assert reg.get("a").stats.ticks == 2
        assert reg.get("a").last_run is not None

    def test_a_heartbeat_does_not_change_its_stats(self, reg):
        """It is another program's, whose agent had the name before and still answers the hub."""
        run = MagicMock()
        reg.run_started("a", run)
        reg.run_reported("a", run, AgentStats(ticks=7))

        assert reg.heartbeat("a", AgentStats(ticks=0)) is False

        assert reg.get("a").stats.ticks == 7

    def test_the_next_run_counts_anew(self, reg):
        first = MagicMock()
        reg.run_started("a", first)
        reg.run_reported("a", first, AgentStats(ticks=2))
        last_run = reg.get("a").last_run

        reg.run_started("a", MagicMock())

        assert (reg.get("a").stats.ticks, reg.get("a").last_run) == (0, last_run)

    def test_the_last_words_of_a_run_that_was_replaced_are_ignored(self, reg):
        """A thread that ran past its stop limit ends after the next run has started."""
        old, new = MagicMock(), MagicMock()
        reg.run_started("a", old)
        reg.run_started("a", new)

        reg.run_reported("a", old, AgentStats(ticks=9))
        reg.run_ended("a", old)

        assert (reg.get("a").run, reg.get("a").stats.ticks) == (new, 0)


class TestRegistryHeartbeat:
    """Tests for heartbeat() with stats updates."""

    def test_heartbeat_unknown_agent(self):
        reg = Registry()
        assert reg.heartbeat("ghost") is False

    def test_heartbeat_updates_timestamp(self):
        reg = Registry()
        reg.register("bot", AgentType.EXTERNAL)
        entry = reg.get("bot")
        entry.last_heartbeat = datetime.now(UTC) - timedelta(seconds=10)

        assert reg.heartbeat("bot") is True
        assert (datetime.now(UTC) - reg.get("bot").last_heartbeat).total_seconds() < 2

    def test_heartbeat_with_increased_ticks_sets_last_run(self):
        reg = Registry()
        reg.register("bot", AgentType.EXTERNAL)
        assert reg.get("bot").last_run is None

        stats = AgentStats(ticks=1)
        reg.heartbeat("bot", stats=stats)

        entry = reg.get("bot")
        assert entry.last_run is not None
        assert entry.stats.ticks == 1

    def test_heartbeat_with_same_ticks_no_last_run(self):
        reg = Registry()
        reg.register("bot", AgentType.EXTERNAL)

        stats = AgentStats(ticks=0)
        reg.heartbeat("bot", stats=stats)

        assert reg.get("bot").last_run is None

    def test_heartbeat_replaces_stats(self):
        reg = Registry()
        reg.register("bot", AgentType.EXTERNAL)

        stats = AgentStats(ticks=0, errors=5)
        reg.heartbeat("bot", stats=stats)

        assert reg.get("bot").stats.errors == 5


class TestRegistryListAndFilter:
    """Tests for list_agents, get_by_type, get_healthy, get_unhealthy, get_dead."""

    @pytest.fixture
    def populated_registry(self):
        reg = Registry(dead_timeout=10.0)
        reg.register("healthy", AgentType.EXTERNAL)
        reg.register("sick", AgentType.INJECTED)
        reg.register("gone", AgentType.EXTERNAL)

        reg.get("sick").last_heartbeat = datetime.now(UTC) - timedelta(seconds=15)
        reg.get("gone").last_heartbeat = datetime.now(UTC) - timedelta(seconds=25)
        return reg

    def test_list_agents(self, populated_registry):
        agents = populated_registry.list_agents()
        assert len(agents) == 3
        ids = {a.id for a in agents}
        assert ids == {"healthy", "sick", "gone"}

    def test_get_by_type(self, populated_registry):
        externals = populated_registry.get_by_type(AgentType.EXTERNAL)
        assert {a.id for a in externals} == {"healthy", "gone"}

        injected = populated_registry.get_by_type(AgentType.INJECTED)
        assert [a.id for a in injected] == ["sick"]

    def test_get_healthy(self, populated_registry):
        healthy = populated_registry.get_healthy()
        assert [a.id for a in healthy] == ["healthy"]

    def test_get_unhealthy(self, populated_registry):
        unhealthy = populated_registry.get_unhealthy()
        assert [a.id for a in unhealthy] == ["sick"]

    def test_get_dead(self, populated_registry):
        dead = populated_registry.get_dead()
        assert [a.id for a in dead] == ["gone"]


class TestRegistryIncrementRestart:
    """Tests for increment_restart()."""

    def test_increment_existing(self):
        reg = Registry()
        reg.register("bot", AgentType.EXTERNAL)

        assert reg.increment_restart("bot") == 1
        assert reg.increment_restart("bot") == 2
        assert reg.get("bot").restart_count == 2

    def test_increment_unknown(self):
        reg = Registry()
        assert reg.increment_restart("ghost") == 0


class TestRegistryHealthyCount:
    """Tests for healthy_count property."""

    def test_healthy_count(self):
        reg = Registry(dead_timeout=10.0)
        reg.register("a", AgentType.EXTERNAL)
        reg.register("b", AgentType.EXTERNAL)
        reg.register("c", AgentType.EXTERNAL)

        reg.get("c").last_heartbeat = datetime.now(UTC) - timedelta(seconds=15)

        assert reg.count == 3
        assert reg.healthy_count == 2


class TestRegistryWaitEmpty:
    """Tests for Registry.wait_empty()."""

    def test_true_at_once_when_no_agent_is_registered(self):
        assert Registry().wait_empty(timeout=0) is True

    def test_false_when_an_agent_is_still_registered(self):
        reg = Registry()
        reg.register("a")
        assert reg.wait_empty(timeout=0) is False

    def test_true_once_the_last_agent_unregisters(self):
        reg = Registry()
        reg.register("a")
        reg.claim("b", AgentType.EXTERNAL)
        reg.unregister("a")
        assert reg.wait_empty(timeout=0) is False
        reg.unregister("b")
        assert reg.wait_empty(timeout=0) is True

    def test_true_once_the_dead_are_cleaned_up(self):
        reg = Registry(dead_timeout=10.0)
        reg.register("a")
        reg.get("a").last_heartbeat = datetime.now(UTC) - timedelta(seconds=30)
        reg.cleanup_dead()
        assert reg.wait_empty(timeout=0) is True
