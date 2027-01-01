# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The settings of the hub and of its bus."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ..bus.transport import CoordinatorBusConfig
from ..mailbox import Config as MailboxConfig


class Config(BaseModel):
    """The settings of the hub and of its bus; an unknown one is refused.

    They are the ``hub`` section of a program's ``PlatformServiceConfig`` and of the config file of
    ``llm-gent serve``::

        hub:
          router_port: 5555
          max_restarts: 3
          stop_timeout: 30
    """

    model_config = ConfigDict(extra="forbid")

    router_port: int = Field(default=5555, ge=0, le=65535)
    """The port the buses of other programs connect to; 0 for any free one, if none is to."""

    bind_host: str = "*"
    """The address the bus listens on; ``*`` for all of the machine's."""

    lost_after: float = Field(default=15.0, gt=0)
    """Seconds without a word on a request to another program before that is taken for gone.

    Also how long a connection may be silent, or take for one message, before it is given up. A
    program that gets its bus config from ``GET /bus/config`` has the same.
    """

    mailbox: MailboxConfig = Field(default_factory=MailboxConfig)
    """Limits of an injected agent's mailbox, unless its config has a ``mailbox`` section.

    With ``capacity`` requests waiting, by default 100, it is busy, and who asks tries again later.
    """

    dead_timeout: float = Field(default=90.0, gt=0)
    """Seconds without a heartbeat before another program's agent is unhealthy; dead after twice."""

    health_check_interval: float = Field(default=30.0, gt=0)
    """Seconds between health check sweeps."""

    max_restarts: int = Field(default=3, ge=0)
    """Restarts of a failed injected agent allowed within ``restart_window``; then it is given up."""

    restart_window: float = Field(default=300.0, gt=0)
    """Seconds in which ``max_restarts`` restarts are counted."""

    shutdown_grace_secs: float = Field(default=5.0, ge=0)
    """Seconds the agents of other programs have to leave once the hub stops."""

    stop_timeout: float = Field(default=30.0, gt=0)
    """Seconds an agent has to end after its stop.

    Past them its process is killed; a thread is left running. A stop over REST is answered
    only once the agent has ended or its time is up: keep ``server.response_timeout`` higher.

    The requests under way over REST have as long to finish, before the agents are stopped. So a
    service manager's stop limit for the server should be at least 10 seconds more than twice this
    and ``shutdown_grace_secs`` together.
    """

    def bus_config(self) -> CoordinatorBusConfig:
        """The settings of the hub's bus."""
        return CoordinatorBusConfig(self.router_port, self.bind_host, self.lost_after)
