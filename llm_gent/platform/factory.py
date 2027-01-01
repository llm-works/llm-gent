# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The platform factory of a program: also starts a platform that runs agents."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from appinfra.runtime import Runtime

from ..core import _platform
from .service import PlatformServiceConfig, RunningPlatform, start


class Factory(_platform.Factory):
    """Builds a platform with :meth:`from_config`; :meth:`create` starts one that runs agents.

    Example:
        with PlatformFactory(lg).create({"llm": llm_settings}) as platform:
            platform.spawn(AgentFactory(platform).create("You are a writer.", name="writer"))
            print(platform.hub.ask("writer", "Hello").response)
    """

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
        settings = (
            config
            if isinstance(config, PlatformServiceConfig)
            else PlatformServiceConfig.model_validate(config)
        )
        return start(self._lg, settings, self, runtime)
