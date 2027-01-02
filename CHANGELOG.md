# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Flow hooks (`llm_gent.flow.hooks`, `Flow.with_hooks`): called before and after each run and
  step, and after each Loop model call and checkpoint; a `before_*` hook can deny or pause.
- `llm_gent.provenance.VersionControl` commits a record of each step, model call, checkpoint and
  run to an appinfra CAS repository, as a Flow hook or explicitly (`commit`, `activity`,
  `llm_call`) without Flow.
- `llm_gent.core.llm.testing.DelayedScriptedBackend`: llm-infer's scripted backend with an awaited
  per-call delay and optional request recording, so concurrent runs overlap in experiments.
- `llm_gent.core.Run`, a handle on one execution (await it, `halt()` it, check `done`).
- Streamed asks: `ask(..., on_step=)` reports each model call answering the question as an
  `AskStep`; `Hub.ask_stream` yields the steps, then the answer, and
  `POST /agents/{name}/ask/stream` sends them as server-sent events. Asked by its own hub, an
  agent waits while 100 steps are unread; over the bus, more are buffered.
- `BusTrait`: a prompt agent with a `bus: {}` section, or any after `agent.use(BusTrait)`, asks
  other agents by name (`agent.require(BusTrait).ask(...)`, `ask_stream`) and can be asked by them,
  also in other programs. A platform has the trait from `PlatformFactory.with_bus(bus.link())`, a
  hub's always.
- `llm_gent.runtime.AgentHandler`: with it, an `AgentRunner` serves an `Agent` in a program outside
  the hub.
- `llm_gent.mailbox`: a task spawns helpers, on its event loop or in processes of their own, and
  gives them work through their mailboxes, without a hub or a bus. Requests are queued and answered
  one by one; `announce()` writes to many.
- `AgentFactory(llm="http://localhost:8000/v1")` needs no platform: it opens its own, and closes it
  with its agents at the end of a `with` block. `create(prompt, name=, tools=[...])` returns an
  agent that is ready to ask, for at most `max_iterations` (50) model calls per answer.
- `Agent.on_stop()` has a function called each time the agent has stopped.
- `FunctionTool`: a function with a docstring and type hints as a tool; `create(tools=)` takes
  functions as they are. For a coroutine function its `execute()` returns an awaitable, which
  `Tool.execute()` now allows: code that calls tools itself has to await it.
- `agent.session()` opens a conversation to ask in, `agent.session(id)` reopens a saved one.
- `PlatformFactory.create(config)` starts a platform with a hub, and agents under it, and stops them
  in order at the end of its `with` block. `platform.spawn(agent)`, also on the `Hub`, starts an
  agent built on it. `PlatformService` is the same as an appinfra service. See "Many agents in one
  program" in the docs.
- `PlatformFactory.create({"http": {"port": 8080}, ...})` serves the REST API of `llm-gent serve`,
  at one address for all agents of the platform. See "Agents over HTTP" in the docs.
- An agent has HTTP routes of its own under `/agents/{name}/`, defined by its class
  (`define_routes(http)`) or added with `agent.require(HTTPTrait).route("GET", "/notes/{day}", fn)`.
- `server.ipc.max_pending` (100) limits the requests under way at once in each process of the web
  server. One more gets a 503, while health, listing and stop still get through.

### Changed

- Building from source requires setuptools `>= 77.0.3`; the package declares its license as the
  SPDX expression `Apache-2.0`.
- pydantic `>= 2.12` is required: it finds the type hints of a function given as a tool in the
  function's own module.
- A paused turn's messages are stored as an appinfra CAS `Vector`, one blob per message, so a turn
  paused again stores only the messages it added. Earlier gent versions cannot read such snapshots.
- `PgStore` writes a batch of objects in one transaction and looks up object types in one query;
  a checkpoint stores its snapshot as one batch.
- `retention="gc_on_success"` deletes only the checkpoint history (`HEAD` and its tags) when the
  repository holds other refs, such as version-control records; otherwise the whole repository.
- Breaking: `core.cost.CostTracker` is `core.cost.Tracker` and `core.llm.LLMCaller` is
  `core.llm.Caller`; the `llm_gent` package exports them as `CostTracker` and `LLMCaller`.
- Breaking: a `Platform` built once per process (`PlatformFactory(lg).from_config(...)`) holds the
  model router, the trait and tool factories, the trait registry and one SAIA per role; agents
  (`AgentFactory(platform)`) and runs (`FlowRunner(lg, platform=)`) share it. Removed:
  `AgentFactory(lg)` and `PlatformContext`. Agent, trait and tool factories are `Factory` in
  their subpackages; `llm_gent` exports them with the prefix.
- Breaking: a Flow is a structure that runs many times at once. State, halt, signals, history and
  retention are `FlowRunner.start()` arguments, and a run given no state gets a fresh one
  (`StateFactory.new()`, else `{}`). Removed: `Flow(state=)` / `Flow.state` / `with_halt` /
  `with_signal` / `with_checkpoint_store`, `Factory(state=, halt=)`, `Factory.with_halt`, and
  `Factory.create()`'s `state=`, `halt=`, `checkpointer=` and `client_flow_id=`.
- Breaking: a flow never runs itself. `FlowRunner.start(flow, ...)` starts a run and returns
  it to await or `halt()`; `start=Fresh() | Resume(at) | Restart(at)` replaces `resume=` /
  `restart=`. A started flow and the flows under it refuse further changes. Removed: `Flow.run()`
  and `ResumeMode`.
- Breaking: a run runs on its runner's platform, `FlowRunner(lg, platform=...)`, read as
  `ctx.platform`; `PlatformFactory.with_saia_factory()` sets how roles become SAIAs. Removed:
  `saia_factory=` / `traits=` on `Flow` and `Factory`, `Factory.with_saia_factory` /
  `with_traits` and `Flow.traits`; `Flow.dispatch` requires `platform=`.
- Breaking: `Role` moves to `llm_gent.core` and `SAIAFactory` to `llm_gent.platform`;
  `llm_gent.flow` no longer exports them.
- Breaking: runs keep their histories in the runner's store, `FlowRunner(lg, platform=, store=)`.
  Removed: `checkpoint_store=` on `Flow` and `Factory`, `Factory.with_checkpoint_store`.
  `build_canonical_flow` takes `checkpointed=` for `store=`; `resume_in_subprocess` flow builders
  take `(lg, **kwargs)`; `assert_resume_determinism` takes a platform.
- Breaking: a run's cost tracker is the run's: `FlowRunner.start(flow, cost=tracker)` runs it on
  a child of `tracker`, and a resumed run restores its spend into its own child, never into
  `tracker`. `CostTracker.exceeded`, `urgent_wrapup` and `remaining` count ancestors' caps.
  Removed: `Flow.with_cost_tracker`, `Factory(cost_tracker=)` / `with_cost_tracker`.
- Breaking: model access is the platform's, not a trait. `LLMTrait`, `LLMConfig` and
  `TraitName.LLM` are removed; a plain call is `Caller(lg, platform.llm).chat(...)`, which takes
  `output_schema=` for structured output. An agent config with an `llm` key raises `ConfigError`.
- Breaking: with memory configured, `PlatformFactory.from_config()` builds one `MemoryTrait`
  (`platform.traits`) and migrates the memory schema then; an agent's memory is its binding of
  it, `agent.require(MemoryTrait)`. Removed: `MemoryTrait(agent, ...)`, its `owns_*` flags and
  `with_*` swaps, `TraitFactory.create_memory_trait`, `MemoryResources`. `AgentStorage` takes
  `(lg, database, context)`.
- Breaking: an agent's asks run in sessions. `ask(question, session=None)` returns a `ChatAnswer`,
  an `ExecutionResult` whose `session` continues the conversation (`answer.session.ask(...)`); ids
  are issued by the agent, and an unknown one raises `SessionNotFoundError`. The serve API and
  `Hub.ask` carry `session.id`. `ConversationTrait` is removed.
- Breaking: `llm_gent.AgentFactory` is the factory of agents that answer with a model
  (`llm_gent.agents.default.Factory`); the one of plain agents is `llm_gent.core.agent.Factory`.
  Both build from a config with `from_config(config, variables)`; a factory that overrode
  `create()` for that overrides `from_config()` instead.
- An ask of an agent without the `complete_task` tool returns the model's first reply that has text
  and calls no tool; before, a second model call judged whether that reply completed the task. An
  agent without any tools can be asked and can `run_once()`, which both raised `ValueError` before.
- Breaking: chat is opt-in. `ask` moves from `Runnable` to the `Chat` mixin; a prompt agent with a
  `chat` section (the sessions' settings, replacing `conversation`) is a `ChatAgent`, and the
  runtime refuses an ask to an agent without chat. `kwargs` on the bus, REST and `Hub` ask pass the
  agent's own `ask` keywords.
- Breaking: `Handler.on_ask(question, session, kwargs, on_step)` returns an `Answer`
  (`llm_gent.core.agent`); before, it took the question and returned a text.
- Breaking: injected agents run as services of an appinfra `Services`, `execution: process` in a
  process of their own (`Target.ISOLATED`); `ManagedAgentRunner` requires the `service` it runs in.
- Breaking: `Hub` alone starts and manages agents. Removed from `llm_gent.runtime`: `Core`,
  `AgentRegistry`, `AgentHandle`, `AgentInfo`, `State` (and its alias `AgentState`) and
  `server.create_app`.
- Breaking: the hub asks an injected agent through a mailbox of its own. Without a `BusTrait` it is
  not on the bus: other programs cannot ask it or see it join or leave. `ManagedAgentRunner` and
  `AgentService` take `runs` and `mailbox_config`; the runner has no `relay()`.
- Breaking: `Hub(lg, config, bus, platform)` is an appinfra service, spawned on the `Services` of
  its bus, and ends neither of the two. `Hub.start()` and the `llm_config` and `learn_config` of
  `start_agent()` are removed; `AgentService` takes `platform`.
- Breaking: `Hub.stop()` is removed: `hub.retire()`, or the end of its `Services`, stops its agents
  and then the hub. While it stops it starts no agent and refuses those of other programs.
- Breaking: `HubConfig` has its bus's settings as its own, `HubConfig(router_port=5556)` in place of
  `bus=`, and the `hub:` section of `llm-gent serve` has all of its settings (`HubConfigYAML` is
  removed). Both refuse an unknown setting, such as the former `pub_port`, `sub_port` and `enabled`.
- Breaking: `llm_gent.runtime.server` is now `llm_gent.server`, and `AgentServerConfig` is imported
  from `llm_gent.server.config`. In that module, `AgentConfigYAML`, `TaskConfigYAML` and
  `ScheduleConfigYAML` are `AgentConfig`, `TaskConfig` and `ScheduleConfig`.
- Agents with `execution: thread` share the hub's platform. A model's `rate_limit`, 60 calls a
  minute unless set, and the memory database's connections are for all of them together; before,
  each agent had its own.
- `llm-gent serve` does not start if its memory database cannot be reached; before, it started and
  each of its agents failed.
- Breaking: an injected agent's `identity.name` must be the name the hub starts it under; otherwise
  its start fails.
- Breaking: `Hub.broadcast()` reaches the agents of other programs only, not the hub's own.
- An injected agent is healthy while it can be asked, not by heartbeats (`Hub.get_insights()` has
  None as its `last_heartbeat`); one whose run has ended stays listed, unhealthy, until it is
  restarted or stopped, and its `error` says how it ended.
- Breaking: `AgentEntry.stats`, `last_run` and `error` cannot be set any more, nor given to its
  constructor: they are what the agent has reported, and how its run has ended.
- Breaking: an agent with its own `run_once()` calls `_count_cycle()` for each cycle it completes,
  in place of raising `_cycle_count`; `Agent.cycles` is the count as a `Latest`, to wait on, and
  `Agent.on_cycle()` has a function called with it at each, and returns one that ends this.
- A failed injected agent is restarted at most `max_restarts` times within the new hub setting
  `restart_window` (default 300 s), each run on a fresh service.
- A stopped agent has the new hub setting `stop_timeout` (default 30 s) to end; then its process is
  killed, a thread left running. An agent's start has no time limit.
- The hub's stop ends its grace period as soon as every agent has unregistered; the hub's heartbeat
  runs as a service on its `Services`.
- Breaking: an agent runs as a coroutine, with a thread only while it works on a request or a
  cycle: one at a time, each perhaps on another thread, so nothing an agent or a `Handler` keeps
  may be bound to one. Its own `run()` has one until it returns, which it must once
  `this_task().stop` is set.
- Whoever waits for an agent's answer is told at once that the agent was stopped, also if the agent
  is at work on that request.
- An agent's `schedule.interval` must be between 0 and `threading.TIMEOUT_MAX` seconds: a
  negative, NaN or infinite interval fails the agent's start with `ValueError`.
- Breaking: `AgentRunner` is an appinfra `AsyncService`: `services.spawn(runner).wait_ready()`
  returns once it is registered, and `task.join()` replaces the blocking `run()`, now the service's
  run. `start()` and `stop()` are removed: `request_shutdown()` or `remove()` ends the service.
- Breaking: a platform `Trait` is shared by every agent and run; a `ScopedTrait` `bind(agent)`s a
  `TraitBinding` (the old `Trait` protocol) the agent holds, for memory a `MemoryBinding` with
  memory's operations. `Agent(lg, platform, config)`; `get` / `has` / `require` replace `*_trait`;
  an agent `kelt.schema` raises; memory tools take `ToolFactory.create(..., memory=)`.
- Breaking: with memory configured, the platform builds one `RatingTrait`;
  `agent.require(RatingTrait)` is the agent's `RatingBinding` (its context key and `rating`
  config), with the rating operations. Removed: `RatingTrait(agent, router, config)` and
  `TraitFactory`'s router argument.
- Breaking: every platform holds one shared `TrainingTrait(lg, config)` on its memory section's
  `schema` and `adapters`; `agent.require(TrainingTrait)` is that instance. Removed: the agent
  argument, `with_train_factory`, `owns_train_factory` and `TraitFactory`'s `memory_config`.
- Breaking: an agent's own tables are on its memory binding: `agent.require(MemoryTrait).storage`.
  `StorageTrait` and the `storage` trait name are removed; a config requiring `storage` raises,
  naming the move.
- Breaking: a process has one bus, an appinfra service that alone uses the ZMQ sockets; the hub and
  external agents talk to it over its `Inbox`, `bus.client(name)`. `Hub` and `ManagedAgentRunner`
  take no `bus_config`. `llm_gent.bus.channel`, with the ZMQ transports, is removed.
- Breaking: handlers given to a bus's `on_request()` and `subscribe()` run on the runtime's event
  loop: one that blocks holds up the bus, and one that calls `submit()` gets a `RuntimeError`.
  `subscribe()` adds a handler to a topic; before, it replaced the one there.
- Breaking: an ask raises `KeyError` for an unknown agent, `RuntimeError` for a failed response (at
  once if the agent is not running, or stops, restarts or is killed before it answers),
  `TimeoutError` when none comes within its `timeout`, and `ChanClosedError` if the bus an external
  agent is on has stopped.
- Breaking: `Hub.stop_agent` raises `KeyError` for an unknown agent, also for one already stopped;
  `POST /agents/{name}/stop` answers 404 for it, before 200.
- Breaking: an agent's name is its own until it unregisters or its program has gone: another
  program's registration under it fails, as does one under the name `hub`. `Registry.claim()`
  replaces `register_or_merge()`: it returns None if the name is taken.
- Breaking: a bus is spawned on a `Services`, the hub's after `bind()`, and runs once; `start()` and
  `stop()` are removed. `ZMQCoordinatorBus` also loses `create_agent_transport()`,
  `remove_agent_transport()` (now `forget(bus.holder(name))`), `set_route_validator()` and
  `register_async_request()`. An `on_request` handler gets the sender's ZMQ identity or None.
- Breaking: a program outside the hub spawns one `ZMQWorkerBus`, made from a config or by
  `ZMQWorkerBus.discover(lg, hub_url)`, and gives it to each `AgentRunner`; one in the hub's program
  needs it too, as `hub.bus` takes only the agents the hub has started. Removed:
  `AgentRunner.connect()` and the bus configs' `recv_timeout_ms`.
- Breaking: an agent joins with its client's `join()`, giving the bus a client of its mailbox and a
  Chan for the broadcasts, and sends with `submit()`, `stream()`, `publish()`. Removed from
  `ZMQWorkerBus`: `agent_id`, `transport`, `publish()`, `send_to_agent()`, `publish_heartbeat()`.
- An agent is busy while 100 requests wait for it, the hub's and those over the bus together; one
  more is sent again later. `HubConfig.mailbox`, an agent's own `mailbox` section and, for an
  `AgentRunner`, its `mailbox_config` set the limit.
- Breaking: `ask()`, `ask_stream()`, `forward()`, `feedback()` and `relay()` wait without a limit
  unless given a `timeout`; before, 60 or 30 s. An ask of an agent in another program fails once
  nothing was heard of it for `lost_after` seconds (15; new in the bus configs and `hub:`).
- An agent does not start on a request whose caller has given up, also one in another program. If it
  is at work on it, `this_task().stop` is set.
- Breaking: `AgentRunner.relay()` returns the other agent's own response; `RelayRequest` and
  `RelayResponse` are removed.
- Breaking: join and leave notices go out on the topic `membership`, for other programs, no longer
  to every agent.
- Breaking: the bus takes one port, `router_port`; `pub_port` and `sub_port` are removed from the
  bus configs, `hub:` and `/bus/config`. The hub's topics go only to programs with an agent on the
  bus.
- Breaking: an agent cannot join a hub with another version of the bus's protocol, and
  `to_envelope()` takes no `version`.
- Breaking: `BusError`, `BusTimeoutError` and `BusConnectionError` are removed; nothing raised them.
- Breaking: `HTTPTrait` has an agent answer at its platform's address, in place of a web server and
  a port of its own; an `http` section with settings raises `ConfigError`. Removed: `HTTPConfig`,
  `HTTPServer`, `HTTPServerConfig` and an agent's `create_routes`.
- Breaking: over HTTP only an agent with an `HTTPTrait` can be asked and given feedback; others
  answer 404. A prompt agent gets it from `http: {}` in its config, any other from
  `traits.required`, one outside the hub from `AgentRunner(..., http=)`.
- Breaking: a prompt agent's own routes move from `/v1/` to `/agents/{name}/v1/`. Bodies need no
  `id`, replies have only the result, and `/v1/health` is removed. A call waits while the agent is
  at work on an ask or a cycle.
- Breaking: `GET /agents/{name}/insights` is a prompt agent's own route, so it needs the
  `HTTPTrait`. Its results have no `parsed`.
- `llm-gent serve` answers requests side by side; before, an agent at work on an ask held up all
  others. An agent that does not answer within `server.response_timeout` is a 504, before a 500.
- A stop of `llm-gent serve` lets the requests under way finish, for at most `hub.stop_timeout`, and
  then stops the agents. A service manager has to allow it 75 s with the default settings.
- Breaking: `llm-gent serve` ends with an error once its web server is down for good, before with
  exit code 0, and refuses `server.port: 0`.
- Breaking: `llm-gent serve` applies every setting of its `server` section and refuses unknown ones.
  Before, all but `host`, `port`, `response_timeout` and `uvicorn` were ignored. It also refuses
  `uvicorn.limit_max_requests` with a single worker or without `auto_restart`, as the server would
  end for good at the limit.
- Breaking: `llm-gent serve` opens its API first and then starts its agents, before the other way
  round. So `/health` does not tell that they are up, but the `status` in `GET /agents/{name}` does.

### Fixed

- A task whose last reply was cut off at the model's output limit is no success; before, a second
  model call could take the partial text for finished.
- Several threads asking over the bus at once could lose replies or crash the process in libzmq
  ("Assertion failed").
- `Hub.ask`, `ask_stream` and `feedback` reach agents of programs outside the hub; before, they
  raised `KeyError`.
- `Hub.stop_agent` and `cleanup_dead_agents` end the runner of an agent in another program; before,
  only the hub's shutdown did.
- `llm-gent serve` answers `GET /bus/config`, which a program outside the hub asks for how to join;
  a bus it discovers connects to the host of the hub's URL, not to `localhost`.
- `llm-gent serve` no longer logs a failed shutdown notice when it stops, and ends with an error if
  its bus or hub has ended; before, it ran on without.
- `AtomicFactsBackend.get_unrated_count`, and so `llm-gent rate`, failed on Postgres with a
  `GROUP BY` error: the count kept the listing's `ORDER BY`.
- Structured output keeps a reply that already matches the schema; a schema with defaulted fields
  no longer has a valid reply unwrapped into an invalid one.
- Structured output (`output_schema=`) sends the schema as a `json_schema` response format instead
  of asking for any JSON object, so it works on Anthropic backends and is enforced where supported.
  Anthropic refuses a schema with a `dict` field.
- The serve API's routes failed every request with "Request must have an 'id' attribute": they
  passed the IPC channel the request id where it takes the request.
- `Hub.start_agent()` returns once the agent can be asked, and refuses a name already running
  instead of taking down the agent that holds it.
- `llm-gent serve` uses the `schema` of its `learn` section (`name`, `enforce`); before, it was
  ignored, and with a `learn` section opening the memory failed.
- `llm-gent stop` waits for the gateway's reply instead of reporting a failed connection after 30 s.
- `llm-gent serve` applies `server.response_timeout` to a route's wait for the hub, before always
  60 s, and gives an agent as long to answer an ask or take feedback.
- An agent's error that contains "not found", such as that of a missing model, is a 400 with its
  text in the serve API; before, it was reported as "404 Agent not found".

## [0.4.1] - 2026-11-01

### Changed

- Requires appinfra `>= 0.14.0`, llm-infer `>= 0.8.1` and llm-kelt `>= 0.5.1`; SQLAlchemy 2.1,
  psycopg 3 and pydantic now come through appinfra's `sql` and `validation` extras. `PgStore`
  works with psycopg 3.
- Development: `make check` and CI fail on duplicated code blocks, unused private definitions,
  and the ruff rule groups C90, SIM, RET, PIE, PERF and FURB.

### Fixed

- `llm-gent ask`, `start`, `stop`, `feedback` and `list` print the gateway's error detail when a
  request fails; before, only `ask` and `start` did, and only on a 400.

## [0.4.0] - 2026-10-26

### Added

- `llm_gent.flow`: compose verbs into flows with `Factory` — `call`, `then`, `conclude`,
  `branch`, `iterate` and `map` steps with `guard`, `rescue`, `on_error`, `after` and
  `on_item_complete` hooks. See "Flow composition" in `docs/index.md`.
- Durable runs: checkpoints are full snapshots of a run, kept as a history in an
  `appinfra.cas` store (`PgStore` for Postgres). `run(resume=...)` continues a halted or
  crashed run where it stopped; `run(restart=...)` starts over from a commit's data.
- One halt per run (`with_halt`; `run()` returns `HALTED`), shortcuts that fast-forward a
  region on a run signal (`with_shortcut`, `drain=`), checkpoint policy and named
  checkpoints, and `History` for reading a run's commits.
- `Loop` / `LoopFactory`: a SAIA turn as a step, with lifecycle hooks. A paused turn is
  saved in the checkpoint and resumes within what is left of its iteration and token caps.
- Resources: app-defined run-scoped objects saved and restored with the run
  (`with_resource`, `Resource`, `resource_method`).
- Cost tracking: `CostTracker` with pluggable `PricingProvider` (`LLMPricingProvider`
  included) and `CostTrait`. In a flow the tracker is a resource under `COST`;
  `with_budget` sets a per-run limit the agent reads through `ctx.cost`.
- `ensure_schema` / `SchemaManager` migrate gent's own `gent_`-prefixed tables.
- `AgentFactory(lg)` and `AgentFactory.from_config(dict)` build an agent without a
  `PlatformContext`.
- `RunnableAgent` carries the runtime methods; `Agent` is a plain container and an async
  context manager.
- Fetch tools follow redirects (`max_redirects`, default 5) and return a `FetchResult`
  with the final URL.
- Flow examples under `llm_gent.examples.flow`, and `prompt_agent`; examples run in CI.

### Changed

- **Breaking:** `LearnTrait` / `LearnConfig` split into `MemoryTrait` / `MemoryConfig` and
  `TrainingTrait` / `TrainingConfig`; `TraitName.LEARN` becomes `MEMORY` and `TRAINING`,
  so manifests declaring `required_traits: [learn]` use `memory`.
- **Breaking:** traits receive their clients by injection, built by `TraitFactory`
  (renamed from `core.traits.factory.Factory`). `AgentFactory` is renamed from
  `core.agent.factory.Factory`.
- **Breaking:** `LLMTrait` raises `ValueError` on a system message anywhere but first.
- Requires appinfra `>= 0.13.0`, llm-kelt `>= 0.5.0` (its `kelt_`-prefixed tables),
  llm-saia `>= 0.6.3` and llm-infer `>= 0.8.0`; adds alembic, cattrs and SQLAlchemy 2.0.

### Fixed

- `Identity("name")` works with the name alone; `context_key` defaults to the name.
- An attached `DirectiveTrait` now reaches the model: `LLMTrait.complete()` prepends it
  as the system message.
- A bus coordinator whose start fails releases the ports it bound.
- Bus channels and migrations work with appinfra's logger name ownership and channel
  send timeout.
- The `codebase-qna` example loads and runs its scheduled task.

### Removed

- **Breaking:** `llm_gent.Config`; use `AgentFactory.from_config`.

## [0.3.3] - 2026-09-08

### Fixed

- Base config `etc/llm-gent.yaml` now ships inside the wheel under
  `llm_gent/etc/`; `llm-gent serve` on an installed package no longer
  raises `FileNotFoundError`.

### Changed

- CLI adopts appinfra 0.11.0 faceted `AppBuilder`: `.config.with_spec`,
  `.cli.with_all_flags`, `.tools.with_tools`. Full standard flag set
  exposed (`--etc-dir`, `--config`, log flags, `-v/--version`).
  Requires appinfra `>= 0.11.0`.
- Removed the `.env.yaml`-alongside-etc convention; user overrides go
  under `$XDG_CONFIG_HOME/llm-works/llm-gent.yaml` per config protocol.
- `llm_gent/etc/pg.yaml` adopts canonical `pgserver.name: llm-works-pg`
  and `port: 25432` (shared llm-works local container); main DB renamed
  `gent_main` (was mis-pointing at `kelt`). Existing local data requires
  env override (`INFRA_PGSERVER_PORT=7632`) or manual migration.

## [0.3.2] - 2026-08-31

### Fixed

- `examples/` scripts now ship inside the wheel as the `llm_gent.examples`
  subpackage. Prior releases excluded them from the sdist/wheel, so
  `python -m llm_gent.examples.quickstart` raised `ModuleNotFoundError`
  against an installed package. Wheel-smoke CI now runs the packaged path
  to guard against regressions of this class.

## [0.3.1] - 2026-08-30

### Added

- `CONTRIBUTING.md` with DCO sign-off requirements for external contributions.
- `LLMTrait.complete()` and `complete_async()` accept OpenAI-style message
  dicts (`{"role": ..., "content": ...}`) in addition to `Message` instances.
- `examples/quickstart.py` — runnable end-to-end example.
- Python 3.14 declared in package metadata.

### Fixed

- README and docs quick start now match the shipped API surface.
- `LearnTrait` no longer passes the removed `ensure_schema` kwarg to
  `llm_kelt.Client` — relies on the default `schema_mode=SchemaMode.ENSURE`,
  which preserves the prior behavior. Restores compatibility with
  `llm-kelt>=0.4`.

## [0.3.0] - 2026-06-19

### Added

- `WebFetchTool` — fetches web pages and extracts main content as readable text using trafilatura
  (boilerplate removal, nav/footer stripping); non-HTML content passes through as-is
- `WebSearchTool` — web search tool with pluggable `WebSearchBackend` protocol; returns structured
  `{title, url, snippet}` results with automatic retry, pagination, and configurable rate limiting
- `WebSearchBackend` — protocol for search provider implementations
- `WebSearchBackendFactory` ABC — factory pattern for creating search backends from YAML config;
  supports `factory:` (dynamic import) resolution for external backend implementations
- `examples/web_search.py` — demo showing `WebSearchBackend` protocol with stub implementation
- `trafilatura>=2.0` dependency for web content extraction
- `llm_gent.bus` and `llm_gent.hub` packages — swarm orchestration: Hub coordinator with ZMQ
  three-socket transport (ROUTER/DEALER + PUB/SUB), envelope-wrapped v1 protocol, heartbeat
  health tracking, membership broadcasts, and message tier classification
- `Handler` protocol and `AgentRunner` external-gateway class so external processes can join the
  swarm without inheriting from `Agent`; internal runner accessible as `ManagedAgentRunner`
- `GET /bus/config` HTTP endpoint for external-agent bus discovery

### Fixed

- `LearnTrait` now uses `LLMClientFactory.embeddings()` to create embedding clients, compatible
  with the new backend-based `EmbeddingClient` API in llm-infer
- `LearnTrait` embedding calls updated to use `model` parameter (renamed from `model_name` in
  llm-kelt)
- `_PinnedIPTransport` now reads the httpcore response stream before accessing `.content`,
  fixing a crash on real HTTP calls (only surfaced with IP pinning enabled)

### Changed

- **Breaking:** `ToolFactory` now requires a `Logger` argument: `ToolFactory(lg)` instead of
  `ToolFactory()`
- **Breaking (config):** `llm.yaml` `backoff` key moved from under `rate_limit` to under `retry`
- Unit test coverage from 59% to 75%; coverage threshold raised from 50% to 70%
- Refactored runtime to use `appinfra.service` for IPC and state management, removing ~780 lines
  of custom transport and state code
- Replaced local conversation layer with `llm-kelt` conversation module, delegating compaction to
  kelt's built-in auto-compaction
- Agent config now supports `enabled: false` to disable agents without removing them from config
- Agent config now supports `execution: "thread"` for in-process execution (default: "process")

### Removed

- Extracted `jokester-p` agent (~4,500 LOC) to standalone `agents` repo; prompt-based jokester
  remains as example agent
- Removed `core/conv` package and `ConversationRunner` (replaced by `llm-kelt` conversation)

## [0.2.0] - 2026-03-16

### Added

- Length-balanced DPO pairing with `--length-balance` and `--length-epsilons` to prevent length
  reward hacking via multi-pass pairing with progressively looser constraints
- rsLoRA scaling with `--rslora` flag (recommended for 32B+ models)
- NEFTune noise injection with `--neftune-alpha` for better generalization on small datasets
- DPO summary statistics showing pair distribution (e.g., 5★-2★: 100) and length metrics

## [0.1.0] - 2026-02-26

### Added

- Agent framework with trait-based architecture (LLM, Storage, Rating, Learn, Directive traits)
- Jokester-P agent: joke generation with novelty checking and quality rating
- LLM trait with multi-backend support via llm-infer
- Storage trait with PostgreSQL backend and schema migrations
- Rating trait for automated LLM-based content evaluation
- Learn trait for training data collection (SFT/DPO)
- Training infrastructure with SFT and DPO support via llm-kelt
- CLI tools for agent management, training, and statistics
- HTTP server for running agents as services
- JSON cleaner for robust LLM output parsing

### Changed

- Renamed package from llm-agent to llm-gent
- Migrated from llm-learn to llm-kelt for training
- Refactored training infrastructure to core modules

[Unreleased]: https://github.com/llm-works/llm-gent/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/llm-works/llm-gent/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/llm-works/llm-gent/compare/v0.3.3...v0.4.0
[0.3.3]: https://github.com/llm-works/llm-gent/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/llm-works/llm-gent/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/llm-works/llm-gent/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/llm-works/llm-gent/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/llm-works/llm-gent/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/llm-works/llm-gent/releases/tag/v0.1.0
