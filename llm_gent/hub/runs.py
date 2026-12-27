# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The hub's side of the runs of its own agents."""

from __future__ import annotations

from appinfra.runtime import Chan, Scope, Target, this_task
from appinfra.service import AsyncService

from ..runtime.link import Run, Up
from .registry import Registry


class RunsService(AsyncService):
    """Keeps in the registry which run of each of the hub's agents can be asked, and its stats.

    A run tells it on ``chan`` once it can be asked.
    """

    name = "hub-agents"
    default_target = Target.LOCAL  # where the registry is

    def __init__(self, registry: Registry) -> None:
        self._registry = registry
        self.chan: Chan[Up] = Chan(None)

    async def run(self) -> None:
        """Take each run as it comes up, and follow it to its end."""
        async with Scope(this_task()) as scope:
            async for up in self.chan:
                run = Run(up.name, up.client)
                if not self._registry.run_started(up.name, run):
                    up.taken.fail(RuntimeError(f"agent {up.name} is not one of the hub's"))
                    continue
                scope.spawn(self._follow, up, run, name=f"run-{up.name}", target=Target.LOCAL)
                up.taken.answer(None)

    async def _follow(self, up: Up, run: Run) -> None:
        """Keep the run's stats until it ends, then fail what still waits for its answer."""
        try:
            async for stats in up.stats:
                self._registry.run_reported(up.name, run, stats)
        finally:
            self._registry.run_ended(up.name, run)
            run.end()

    async def finalize(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Refuse any run from now on."""
        self.chan.close()
