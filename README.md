# llm-gent

[![Python](https://img.shields.io/pypi/pyversions/llm-gent)](https://pypi.org/project/llm-gent/)
![Coverage](https://img.shields.io/badge/coverage-%E2%89%A593%25-brightgreen.svg)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-brightgreen.svg)](https://mypy-lang.org/)
[![Typed](https://img.shields.io/badge/typed-PEP%20561-brightgreen.svg)](https://peps.python.org/pep-0561/)
[![Ruff](https://img.shields.io/badge/linting-ruff-brightgreen)](https://github.com/astral-sh/ruff)
[![CI](https://github.com/llm-works/llm-gent/actions/workflows/ci.yml/badge.svg)](https://github.com/llm-works/llm-gent/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/llm-gent)](https://pypi.org/project/llm-gent/)
![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)

Agent framework with trait-based architecture and learning capabilities.

## Overview

llm-gent provides a composable framework for building LLM-powered agents. Agents are composed of
**traits** that provide specific capabilities (LLM access, storage, learning, etc.) and can be
run standalone or as services via the included HTTP runtime.

Key features:

- **Trait-based composition** - Mix and match capabilities via traits (LLM, Storage, Rating, Learn)
- **Multi-backend LLM support** - OpenAI-compatible, Anthropic, and custom backends via llm-infer
- **Built-in learning** - Collect training data (SFT/DPO) and fine-tune via llm-kelt
- **Structured output** - Pydantic schema validation with automatic JSON cleanup for small models
- **Production ready** - HTTP server, PostgreSQL storage, schema migrations

## Installation

```bash
pip install llm-gent
```

For HTTP server support:

```bash
pip install llm-gent[http]
```

## Supported Python versions

CI tests against Python **3.11**, **3.12**, **3.13**, and **3.14** on every
push. `requires-python = ">=3.11"`.

## Quick Start

```python
from llm_gent import AgentFactory

with AgentFactory(llm="http://localhost:8000/v1") as factory:
    agent = factory.create()
    print(agent.ask("Say hello world.").content)
```

`llm` is the address of a server with an OpenAI-compatible API. The agent uses the first model the
server lists; `llm={"base_url": ..., "model": ..., "api_key": ...}` names another. At the end of
the `with` block the factory stops its agents and closes its model client: they answer only inside
it.

Give the agent a job and tools, and go on in the same conversation:

```python
import os

from llm_gent import AgentFactory, FileReadTool


def list_files(folder: str) -> list[str]:
    """List the files in a folder."""
    return sorted(os.listdir(folder))


with AgentFactory(llm="http://localhost:8000/v1") as factory:
    agent = factory.create(
        "You explain this project to newcomers.", tools=[list_files, FileReadTool()]
    )
    answer = agent.ask("What is in the docs folder?")
    print(answer.content)
    print(answer.session.ask("Which file should I read first?").content)
```

A function becomes a tool by its docstring and type hints. A runnable Hello World lives at
`llm_gent/examples/quickstart.py`. Pass `--smoke` to run it on llm-infer's scripted model (no
server contacted).

## Core Concepts

### Agents

An `Agent` is a container for traits with lifecycle management. Agents have an identity
(`name` plus optional `context_key`) and can be started, stopped, and — via
`RunnableAgent` — run in cycles.

### Traits

Traits provide specific capabilities to agents:

| Trait | Purpose |
|-------|---------|
| `DirectiveTrait` | System prompts and agent instructions |
| `MemoryTrait` | Facts, feedback and the agent's own tables (`.storage`), on PostgreSQL |
| `RatingTrait` | Automated LLM-based content evaluation |
| `TrainingTrait` | Adapter manifest lookup: which memory schema an adapter's data is in |
| `ToolsTrait` | Tool/function calling support |
| `BusTrait` | Asking other agents by name, and being asked by them |
| `HTTPTrait` | Answering over HTTP, also at routes of the agent's own |

### Tools

Built-in tools for agentic workflows:

- `ShellTool` - Execute shell commands
- `FileReadTool` / `FileWriteTool` - File operations
- `HTTPFetchTool` - HTTP requests
- `RecallTool` / `RememberTool` - Memory operations

## Running as a Service

```bash
# Start agent server (uses packaged default config)
llm-gent serve

# With custom config
llm-gent --config path/to/config.yaml serve
```

The packaged config keeps the agents' memory in PostgreSQL, on `127.0.0.1:25432`, and the server
does not start without it. A config without a `learn` section needs no database:

```yaml
server:
  host: 127.0.0.1
  port: 8081
llm:
  backends:
    local: {base_url: http://localhost:8000/v1}
agents:
  writer:
    identity: {name: writer}
    directive: You are a writer.
    task: {description: Write what you are asked for.}
    chat: {}  # it answers questions
    http: {}  # also over HTTP
```

All agents answer at the server's one address, by name:

```bash
curl http://127.0.0.1:8081/agents/writer/ask \
    -H "Content-Type: application/json" -d '{"question": "Hello!"}'
```

See [Agents over HTTP](docs/index.md#agents-over-http) for the other routes, and for an agent's own.

## Related Projects

- [llm-infer](https://github.com/llm-works/llm-infer) - LLM inference server and client
- [llm-kelt](https://github.com/llm-works/llm-kelt) - Training infrastructure (SFT/DPO)
- [appinfra](https://github.com/llm-works/appinfra) - Application infrastructure utilities

## License

Apache License 2.0 - see [LICENSE](LICENSE) for details.

Maintained by [LLM Works LLC](https://llm-works.ai) and contributors.
