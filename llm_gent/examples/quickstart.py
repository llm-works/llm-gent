#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

# ci-run: --smoke

"""Quickstart for llm-gent: Hello World.

Without the flags, the whole program is::

    with AgentFactory(llm="http://localhost:8000/v1") as factory:
        agent = factory.create()
        print(agent.ask("Say hello world.").content)

Pass ``--smoke`` to run on llm-infer's scripted client instead of a model server.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Iterator

from appinfra.log import create_lg
from llm_infer.client import ChatResponse
from llm_infer.client import Factory as LLMInferFactory

from llm_gent import AgentFactory, PlatformFactory


def _parse_args() -> argparse.Namespace:
    """The command line."""
    parser = argparse.ArgumentParser(description="llm-gent Hello World")
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="OpenAI-compatible server (default: %(default)s)",
    )
    parser.add_argument(
        "--model", default="auto", help="model name (default: the first one the server lists)"
    )
    parser.add_argument("--smoke", action="store_true", help="scripted model, no server contacted")
    return parser.parse_args()


@contextlib.contextmanager
def _scripted_factory() -> Iterator[AgentFactory]:
    """A factory on a platform whose model is llm-infer's scripted client."""
    lg = create_lg("quickstart", "warning")
    client = LLMInferFactory(lg).scripted(lambda _request: ChatResponse(content="Hello, world!"))
    platforms = PlatformFactory(lg).with_llm(client)
    with platforms.from_config({}) as platform, AgentFactory(platform) as factory:
        yield factory


def main() -> int:
    """Make an agent and print its answer."""
    args = _parse_args()
    llm = {"base_url": args.base_url, "model": args.model}
    with _scripted_factory() if args.smoke else AgentFactory(llm=llm) as factory:
        agent = factory.create()
        print(agent.ask("Say hello world.").content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
