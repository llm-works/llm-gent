# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The platform: what a program's agents and runs share, built once and passed to them.

- :class:`Config` — the model and memory settings.
- :class:`Factory` — builds a platform from a config; with ``create()``, one that runs agents.
- :class:`Platform` — holds the factories, the trait registry and one SAIA per
  role, and closes what it owns.
- :class:`SAIAFactory` — how a role becomes a SAIA instance.
- :class:`RunningPlatform` — what ``create()`` gives: a platform with a hub and agents.
- :class:`PlatformService` — runs it, with the bus, the hub and the agents.

``llm_gent`` exports the factory as ``PlatformFactory``.
"""

from ..core._platform import Closeable, Config, Platform, SAIAFactory, close_resources
from .factory import Factory
from .service import PlatformService, PlatformServiceConfig, RunningPlatform


__all__ = [
    "Closeable",
    "Config",
    "Factory",
    "Platform",
    "PlatformService",
    "PlatformServiceConfig",
    "RunningPlatform",
    "SAIAFactory",
    "close_resources",
]
