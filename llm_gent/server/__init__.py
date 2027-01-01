# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""HTTP server components for the agent API.

Provides:
- HTTPServer: FastAPI server with subprocess IPC
- Management routes for agent lifecycle

The server's settings are in :mod:`.config`, which cannot be imported here: it needs the hub,
whose agents may have an HTTP trait, which needs this package.
"""

from .http import HTTPServer, HTTPServerConfig


__all__ = [
    "HTTPServer",
    "HTTPServerConfig",
]
