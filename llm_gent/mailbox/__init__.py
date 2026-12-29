# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Mailboxes: how tasks give each other work, directly, over Chans.

A mailbox takes requests, which are answered, and announcements, which each
receiver judges for itself. It knows no agent, no model and no bus.
"""

from .client import Client, announce
from .letter import (
    Announcement,
    Config,
    FailedError,
    FullError,
    GoneError,
    Handler,
    Request,
)
from .mailbox import Helper, Mailbox, spawn


__all__ = [
    "Announcement",
    "Client",
    "Config",
    "FailedError",
    "FullError",
    "GoneError",
    "Handler",
    "Helper",
    "Mailbox",
    "Request",
    "announce",
    "spawn",
]
