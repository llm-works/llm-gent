# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The hub's side of the runs of its own agents."""

from __future__ import annotations

import asyncio

from appinfra.runtime import Chan, Runtime, Scope, Target, TaskDone, this_task
from appinfra.service import AsyncService, Services, ServiceTask

from ..runtime.link import Run, RunStarted
from .registry import AgentEntry, Registry


async def follow(
    task: ServiceTask, entry: AgentEntry, registry: Registry, services: Services
) -> None:
    """Follow the agent of ``entry`` from run to run, ``task`` the first, until none comes.

    ``entry.error`` then says how the last one ended, unless a stop ended it.
    """
    while True:
        with task.ended() as end:
            done = await end
        # On a thread: it blocks for as long as a restart is due
        restarted = await asyncio.to_thread(services.current, entry.id, after=task)
        if restarted is None:
            break
        if registry.get(entry.id) is not entry:
            return  # the agent was stopped, and this is another one of its name
        task = restarted
    if not done.cancelled:
        entry.error = _how(done)


def _how(done: TaskDone) -> str:
    """How a run that nobody stopped has ended."""
    if done.error is None:
        return "the agent's run() has returned"
    return f"{type(done.error).__name__}: {done.error}"


class RunsService(AsyncService):
    """Keeps in the registry which run of each of the hub's agents can be asked, and its stats.

    A run tells it on ``chan`` once it can be asked.
    """

    name = "hub-agents"
    default_target = Target.LOCAL  # where the registry is

    def __init__(self, registry: Registry, runtime: Runtime) -> None:
        """Keeps them in ``registry``; the runs are asked on ``runtime``."""
        self._registry = registry
        self._runtime = runtime
        self.chan: Chan[RunStarted] = Chan(None)

    async def run(self) -> None:
        """Accept each run as it starts, and follow it to its end."""
        async with Scope(this_task()) as scope:
            async for msg in self.chan:
                run = Run(msg.name, msg.client, self._runtime)
                if not self._registry.run_started(msg.name, run):
                    msg.accepted.fail(RuntimeError(f"agent {msg.name} is not one of the hub's"))
                    continue
                scope.spawn(self._follow, msg, run, name=f"run-{msg.name}", target=Target.LOCAL)
                msg.accepted.answer(None)

    async def _follow(self, started: RunStarted, run: Run) -> None:
        """Keep the run's stats until it ends."""
        try:
            async for stats in started.stats:
                self._registry.run_reported(started.name, run, stats)
        finally:
            self._registry.run_ended(started.name, run)

    async def finalize(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Refuse any run from now on."""
        self.chan.close()
