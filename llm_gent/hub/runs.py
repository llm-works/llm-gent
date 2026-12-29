# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The hub's side of the runs of its own agents.

Nothing runs on the hub for one of them: the registry has its task, and follows its activity.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from appinfra.runtime import Chan, Runtime, Scope, Target, Task, TaskDone
from appinfra.service import AsyncService

from ..runtime.link import Run, RunStarted
from .registry import Registry


T = TypeVar("T", bound=Task)


class RunSpawner:
    """Spawns the hub's services on a runtime, and gives the registry the task of each agent's run.

    A ``Services`` returns the task of a service's first run only; its restarts come by here too.
    """

    def __init__(self, runtime: Runtime, registry: Registry) -> None:
        """Spawns on ``runtime``, for ``registry``."""
        self._runtime = runtime
        self._registry = registry

    def spawn(
        self,
        fn: Callable[..., Any],
        *args: Any,
        name: str | None = None,
        done: Chan[TaskDone] | None = None,
        target: Target | None = None,
        derive_lg: str | None = None,
        scope: Scope[T] | None = None,
    ) -> T:
        """As ``Runtime.spawn()``; a service's task has the name of the service, an agent's."""
        task = self._runtime.spawn(
            fn, *args, name=name, done=done, target=target, derive_lg=derive_lg, scope=scope
        )
        if name is not None:
            self._registry.run_spawned(name, task)
        return task


class RunsService(AsyncService):
    """Keeps in the registry which run of each of the hub's agents can be asked.

    A run tells it on ``chan`` once it can be.
    """

    name = "hub-agents"
    default_target = Target.LOCAL  # where the registry is

    def __init__(self, registry: Registry, runtime: Runtime) -> None:
        """Keeps them in ``registry``; the runs are asked on ``runtime``."""
        self._registry = registry
        self._runtime = runtime
        self.chan: Chan[RunStarted] = Chan(None)

    async def run(self) -> None:
        """Accept each run as it starts."""
        async for msg in self.chan:
            run = Run(msg.name, msg.client, self._runtime)
            if self._registry.run_started(msg.name, run, msg.activity):
                msg.accepted.answer(None)
            else:
                msg.accepted.fail(RuntimeError(f"agent {msg.name} is not one of the hub's"))

    async def finalize(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Refuse any run from now on."""
        self.chan.close()
