# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for how the hub learns of the runs of its own agents."""

from unittest.mock import MagicMock

import pytest
from appinfra.runtime import Runtime, Target

from llm_gent.hub.registry import AgentType, Registry
from llm_gent.hub.runs import RunSpawner


pytestmark = pytest.mark.unit


class TestRunSpawner:
    """What spawns the hub's services: the registry gets the task of each run of an agent."""

    @pytest.fixture
    def registry(self):
        """A registry with an injected agent "a"."""
        registry = Registry()
        registry.register("a", AgentType.INJECTED)
        return registry

    @pytest.fixture
    def runtime(self):
        """A runtime that spawns two tasks."""
        runtime = MagicMock(spec=Runtime)
        runtime.spawn.side_effect = [MagicMock(), MagicMock()]
        return runtime

    def test_the_runtime_spawns_it_as_asked(self, runtime, registry):
        fn, done, scope = MagicMock(), MagicMock(), MagicMock()
        how = {"name": "a", "done": done, "target": Target.LOCAL, "derive_lg": "x", "scope": scope}

        RunSpawner(runtime, registry).spawn(fn, 1, 2, **how)

        runtime.spawn.assert_called_once_with(fn, 1, 2, **how)

    def test_the_entry_has_the_task_of_the_latest_run(self, runtime, registry):
        spawner = RunSpawner(runtime, registry)

        first, restarted = (spawner.spawn(MagicMock(), name="a") for _ in range(2))

        assert first is not restarted
        assert registry.get("a").task is restarted
