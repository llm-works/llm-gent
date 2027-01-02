# llm-gent Documentation

Agent framework with trait-based architecture and learning capabilities.

## Quick Links

- [README](../README.md) - Overview, installation, quick start
- [Flow composition](#flow-composition) - Nodes-are-verbs contract
- [CHANGELOG](../CHANGELOG.md) - Release history

## Core Concepts

### Agents

An `Agent` is the central unit - a container for traits with lifecycle management. Each agent has:

- **Identity** - `name` plus optional `context_key` for namespacing
- **Config** - agent-config dict passed to `AgentFactory.from_config`
- **Traits** - pluggable capabilities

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

### Lifecycle

```python
from llm_gent import AgentFactory

with AgentFactory(llm="http://localhost:8000/v1") as factory:
    agent = factory.create("You are a helpful assistant.", tools=[look_up])  # ready to ask
    first = agent.ask("Hello!")  # opens a session
    again = first.session.ask("And once more?")  # continues it
```

The factory owns what its agents run on. At the end of the `with` block, or on `close()`, it stops
the agents `create()` made and closes its model client. Let asks on other threads finish first:
closing waits only for a model call under way, and an ask that needs another one fails. An agent no
longer needed can be stopped before, with `agent.stop()`; the factory then lets go of it, and does
not stop it if it is started again. `llm` is the address of an OpenAI-compatible server or
llm-infer's settings for one (`base_url`, `model`, `api_key`, ...).
`tools` takes tools and plain functions, whose docstring and type hints tell the model how to use
them. An answer may take 50 model calls, or `max_iterations`; one that is cut short, there or at the
model's output limit, has `success` False. Saving an answer to memory takes another call.

`ask()` and `close()` run an event loop of their own. An async program calls them on a thread,
`await asyncio.to_thread(agent.ask, question)`: on the event loop's thread `ask()` raises a
`RuntimeError`, and `close()`, also at the end of a `with` block, leaves the last connections to the
model open until the factory is garbage-collected.

Agents that need more than a model share a platform, which holds the model router, memory and the
bus, and stays with the program that made it. There an agent can also be built from a config, as
`llm-gent serve` does; the caller then starts and stops it:

```python
with PlatformFactory(lg).from_config({"llm": llm_config, "memory": memory_config}) as platform:
    agent = AgentFactory(platform).from_config(
        {
            "identity": {"name": "my-agent"},
            "directive": "You are a helpful assistant.",
            "tools": {"complete_task": {}},
            "chat": {},  # the agent answers questions
        }
    )
    agent.start()  # Initialize all traits
    print(agent.ask("Hello!").content)
    agent.stop()  # Cleanup all traits
```

On a platform with memory, `create()` needs a `name`: the agent's sessions are kept under it. Memory
is opt-in: after `agent.use(MemoryTrait)`, the agent saves a summary of each successful answer
there, and a new session that opens with the same question starts with it.

Asked something, an agent with the `complete_task` tool works until it calls it, and says there
whether it succeeded; one without answers with its first reply that has text and calls no tool.
`run_once()` works on the agent's task until it is done, with `complete_task` or not; an agent
without any tools just replies.

Chat is opt-in in a config: the `chat` section (the sessions' settings, possibly empty) makes the
agent a `Chat`; without it the agent has no `ask`, and the runtime refuses asks to it. An agent
that takes more than a question adds keyword-only parameters to its `ask`; over the wire
(`Hub.ask`, the serve API) they travel as a `kwargs` dict.

`ask(question, session, on_step=...)` reports the ask's steps while it runs (an `AskStep` per
model call answering the question). `Hub.ask_stream` yields them, then the answer; the serve API
streams them as server-sent events from `POST /agents/{name}/ask/stream`. Asked by its own hub, an
agent waits while 100 steps are unread; over the bus, more are buffered.

Every ask runs in a session: one conversation, under an id the agent issues. `agent.ask()` opens a
new one, and the answer's `session` continues it. `agent.session()` gives one to ask in from the
start, as a loop does; an agent can have any number side by side. `session.id` is what to save or
send to another program: `agent.session(id)` reopens it, and the serve API and `Hub.ask` take and
return it. An id the agent did not issue raises `SessionNotFoundError` with the first ask. Sessions
persist in the platform's memory database when it has one, and in memory otherwise.

The platform holds what agents share (the model router, memory clients) and
closes it at the end of the `with` block. Every agent built on it reaches models
through that router: SAIA for agents, `llm_gent.core.llm.Caller` for a plain
call. An agent config has no `llm` section; backends are configured on the
platform.

For cycle-driven agents (`agent.run_once()`), use `RunnableAgent` — set
`agent_class = RunnableAgent` on a subclass of `llm_gent.core.agent.Factory`,
the factory of agents without a model of their own, or subclass
`RunnableAgent` directly.

See the [README quick start](../README.md#quick-start) or
`llm_gent/examples/quickstart.py` for a runnable end-to-end example.

### Many agents in one program

`PlatformFactory.create()` starts a platform that runs agents. It has a hub, which asks them by
name, and a bus to other programs:

```python
from llm_gent import AgentFactory, PlatformFactory

with PlatformFactory(lg).create({"llm": llm_config}) as platform:
    platform.spawn(AgentFactory(platform).create("You are a writer.", name="writer"))
    print(platform.hub.ask("writer", "Hello!").response)
```

The agents share all that the platform has, and its limits hold for all of them together. The
packaged `rate_limit` is 60 model calls a minute, for any number of agents and for a model server
of your own, too: `"rate_limit": {"per_minute": 600}` in `llm_config` sets another.

`spawn()` takes an agent built on the platform, which stops it from then on. An agent that fails is
started again, at most `max_restarts` times within `restart_window`. Given a function that builds
the agent, `spawn()` calls it for each run; otherwise the same agent runs again, once an ask or a
cycle that it is still at has ended.

`platform.hub.start_agent(name, config)` starts an agent from its config. Without
`"execution": "thread"` it runs in a process of its own and opens a platform there, from the same
settings. It shares no client with the others, nor a limit, and what the factory was given in code,
such as the client of `with_llm()`, does not reach it.

The end of the block stops the agents first, then the hub, the bus and the platform. An agent has
`stop_timeout` seconds (30) to end what it is at: a wait for its model, or for the rate limit, is
not cut short before. Ctrl-C in the block begins this stop; once more, and the agents still at work
are given up and the rest is closed. A signal handler calls `platform.retire()`, which begins the
same stop and does not wait for it. If the bus, the hub or the web server (see
[Agents over HTTP](#agents-over-http)) ends by itself, everything stops, `platform.running` is
false, and the end of the block raises the error.

The `hub` section of the settings is the same as in the config file of `llm-gent serve`; a setting
that does not exist is refused. The bus listens on port 5555 for the agents of other programs; two
such programs on one machine need a port each, `{"hub": {"router_port": 5556}}`. With 0 it takes any
free port, for a platform that no other program is to join; `llm-gent serve` refuses that.

The platform runs on an appinfra `Runtime` of its own. A program that has one passes it,
`create(config, runtime)`, or it ends up with two. The start blocks, so a coroutine leaves it to
another thread:

```python
async with await asyncio.to_thread(PlatformFactory(lg).create, {"llm": llm_config}) as platform:
    ...
```

A program that runs appinfra services of its own can have the platform as one of them.
`PlatformService` is the service behind `create()`, with the same `hub` and `spawn()`:

```python
service = PlatformService(lg, PlatformServiceConfig(llm=llm_config), PlatformFactory(lg))
services.spawn(service).wait_ready()
service.spawn(AgentFactory(service.platform).create("You are a writer.", name="writer"))
```

`service.stop()` ends it as the end of the block does. The end of its runtime keeps the same order,
but leaves the agents less time.

### Agents that ask each other

An agent of a hub is on the bus if it has a `BusTrait`: it asks other agents by name, and they can
ask it. It makes no difference whether they run on the same hub, in another program or on another
machine. A prompt agent gets the trait from a `bus: {}` section in its config, any other agent from
`traits: {required: [bus]}` or, in code, `agent.use(BusTrait)`. An agent asks from code of its own;
its model has no tool for it:

```python
class Editor(ChatAgent):
    def ask(self, question, session=None, *, on_step=None):
        facts = self.require(BusTrait).ask("researcher", question).response
        return super().ask(f"{question}\n\nKnown facts:\n{facts}", session, on_step=on_step)
```

`ask` and `ask_stream` are those of the `Hub`. Asking an agent that is not on the bus raises
`RuntimeError` at once; the `Hub` raises `KeyError` for one it does not know. An agent that is
stopped while it waits for an answer gets a `StoppedError`. Without the trait, only its hub can ask
an agent.

An agent answers one request at a time, in the order they came. The others wait in its mailbox,
which has room for 100: `HubConfig.mailbox` sets another number for all of a hub's agents, a
`mailbox: {capacity: N}` section in an agent's config for that one, and `mailbox_config` for an
`AgentRunner`. While it is full, the request is sent again later.

An answer is waited for as long as it takes, unless the ask has a `timeout`, which includes the wait
in the mailbox. Two agents that ask each other at the same time wait for each other, and without a
`timeout` for good. The wait ends with a `RuntimeError` once the agent has stopped or its program is
gone. An agent that hangs is neither: who waits for it is told once it is stopped.

A program shows that it is there by saying again and again that it has the request. After
`lost_after` seconds without a word, who asked takes it for gone, or the hub between them. The hub
drops the request of a program that it cannot reach for as long. A connection that is silent for as
long is given up, and the program connects again; a message that takes longer to transfer is lost.
Each program may have its own limit, 15 unless its bus config, or `hub.lost_after` for
`llm-gent serve`, sets another.

A program outside the hub has a bus of its own, which its platform is given. There the `AgentRunner`
puts an agent on the bus, so others can ask it, with a `BusTrait` or without; the trait is what lets
it ask them:

```python
services.spawn(bus := ZMQWorkerBus.discover(lg, "http://hub:8080")).wait_ready()
with PlatformFactory(lg).with_bus(bus.link()).from_config({"llm": llm_config}) as platform:
    agent = AgentFactory(platform).from_config(config)  # with "chat" and "bus" sections
    agent.start()
    runner = AgentRunner(lg, AgentHandler(agent), agent.name, bus)
    services.spawn(runner).join()  # until the hub stops it, or runner.request_shutdown()
    agent.stop()
```

The runner ends when the hub stops, stops its agent or cleans that up as dead
(`Hub.cleanup_dead_agents`). It is not told if its program is not connected at that moment, nor of a
crash of the hub: it runs until it is stopped, and its agent is on the bus again once its runner is
started again.

### Agents over HTTP

A platform with `http` in its settings serves a REST API, at one address for any number of agents.
`llm-gent serve` runs such a platform, with the settings from the `server` section of its config
file. It needs the `http` extra, `pip install llm-gent[http]`:

```python
settings = {"llm": llm_config, "http": {"host": "127.0.0.1", "port": 8080}}
with PlatformFactory(lg).create(settings) as platform:
    agent = AgentFactory(platform).create("You are a writer.", name="writer")
    agent.use(HTTPTrait)  # it answers over HTTP
    platform.spawn(agent)
    platform.wait()  # until Ctrl-C
```

```bash
curl http://127.0.0.1:8080/agents/writer/ask \
    -H "Content-Type: application/json" -d '{"question": "Hello!"}'
```

The web server runs in a process of its own, which imports the program's main module: start the
platform under `if __name__ == "__main__":`.

| Route | What it does |
|-------|--------------|
| `GET /health` | Says that the server is up, and how many agents it has |
| `GET /agents`, `GET /agents/{name}` | How all agents, or one, are doing |
| `POST /agents/{name}/stop` | Stops the agent, and answers once it has ended |
| `POST /agents/{name}/ask` | Asks `question`, in `session` if given; returns `response` and `session` |
| `POST /agents/{name}/ask/stream` | The same as server-sent events: each `step`, then `answer` or `error` |
| `POST /agents/{name}/feedback` | Gives the agent feedback, `message` |
| anything else under `/agents/{name}/` | The agent's own routes |
| `GET /bus/config` | How a program outside the hub joins its bus; not there if `hub.router_port` is 0 |

The API is up before the agents, and `/health` does not tell whether they are: `llm-gent serve`
starts those of its config one after another, and one whose start is yet to come is a 404. A client
that needs an agent waits until `GET /agents/{name}` has the `status` `healthy`.

All agents are listed and can be stopped there. Only one with an `HTTPTrait` can be asked, be given
feedback and have routes of its own; for any other these answer 404. A prompt agent gets the trait
from an `http: {}` section in its config, any other agent from `traits: {required: [http]}` or, in
code, `agent.use(HTTPTrait)` before it is started. Where a prompt agent's config has
`traits.required`, that list counts in place of the sections, so it has to name `http`. For an agent
outside the hub, its runner is told: `AgentRunner(..., http=agent.require(HTTPTrait))`.

An agent's class defines its own routes in `define_routes()`. Other code adds them with
`agent.require(HTTPTrait).route(...)`:

```python
class Text(BaseModel):
    text: str


class Editor(ChatAgent):
    def define_routes(self, http):
        super().define_routes(http)  # those that every prompt agent has
        http.route("POST", "/reviews/{kind}", self.review)

    def review(self, call):
        kind, text = call.args["kind"], call.body_as(Text).text
        if kind not in ("letter", "report"):
            raise HTTPError(404, f"no reviews of a {kind}")
        return {"review": self.ask(f"Review this {kind}:\n\n{text}").content}
```

This one is at `POST /agents/editor/reviews/letter`. `call.args` has the parameters of the path and
the query, as strings, and `call.body` the JSON value that was sent, as `application/json`;
`args_as()` and `body_as()` check them against a pydantic model, and answer 422 if they do not fit.
What the function returns is sent as JSON with a 200. A call takes its turn with the agent's asks
and cycles, so it may wait for one. An agent that needs more, such as files or a socket, runs a web
server of its own.

A prompt agent has these routes:

| Route | What it does |
|-------|--------------|
| `POST /v1/complete` | One model call for `query`, without tools or a session; `system_prompt` follows the directive. Returns `response_id`, `content`, `model` and `tokens_used` |
| `POST /v1/feedback` | Keeps in memory what a completion was worth: `response_id`, `signal` (`positive` or `negative`), `correction` |
| `POST /v1/remember` | Keeps `fact` in memory, under `category`; returns `fact_id` |
| `POST /v1/recall` | Returns the `facts` in memory most like `query`; `top_k`, `min_similarity` and `categories` narrow them |
| `DELETE /v1/facts/{fact_id}` | Takes a fact out of memory |
| `GET /insights?limit=10` | The results of the agent's last cycles and asks, newest last |

Those that use memory need an agent that has one: its platform has memory, and the agent a memory
tool or, in code, `agent.use(MemoryTrait)`. Without it they answer 400.

A failed request has a `detail` that says why:

| Status | Meaning |
|--------|---------|
| 400 | The agent could not do it, or has stopped before it answered; `detail` is the error |
| 404 | No such agent, or it does not answer over HTTP, or has no such route |
| 422 | The request does not fit the route |
| 500 | The server, or one of the agent's own routes, has failed; the log has the cause |
| 503 | The agent is not running, such as one that still starts, or its program is not connected; `ipc.max_pending` requests (100) are under way; or the server is stopping |
| 504 | The agent has said nothing for `response_timeout` seconds (60), or its process does not respond, which shows sooner |

The API has no authentication: whoever reaches the address can ask the agents, and stop them. The
default `host` is all of the machine's addresses.

At a stop of the platform, the web server goes first. It refuses new requests, and those under way
have `stop_timeout` seconds to finish; then the agents have as long to end. A service manager that
runs `llm-gent serve` has to allow for both: twice `hub.stop_timeout` and
`hub.shutdown_grace_secs`, and 10 seconds more, which is 75 seconds unless they are set.

### A lead and its helpers

A task can start helpers of its own and give them work directly, without a hub or a bus. Each helper
has a mailbox (`llm_gent.mailbox`), and a handler that works on one letter at a time:

```python
async def research(letter: Request | Announcement) -> str | None:
    if isinstance(letter, Announcement):
        return None  # each receiver decides what an announcement means to it
    return await look_up(letter.content)


async def lead(topics: list[str]) -> list[str]:
    async with Scope(this_task()) as scope:  # the helpers stop with it
        helpers = [
            await spawn(scope, f"helper-{i}", research, Config(), Target.ISOLATED) for i in range(4)
        ]
        clients = [helper.client for helper in helpers]
        await announce(clients, "sources from this year only")
        asks = [client.ask(topic) for client, topic in zip(cycle(clients), topics)]
        return await asyncio.gather(*asks)
```

- A helper runs where `target` says: on the lead's event loop (`LOCAL`) or in a process of its own
  (`ISOLATED`), to which its handler is pickled. A client can be handed to any task of the runtime,
  so helpers can write to each other too.
- A letter is accepted at once, also while the helper works, and waits its turn. With
  `Config.capacity` letters waiting the mailbox is full: `ask()` backs off and tries again,
  `try_ask()` and `tell()` raise `FullError`, and an announcement passes that helper by. Askers that
  back off get in in no order.
- `ask()` waits without a limit; `asyncio.timeout()` around it sets one. It raises `GoneError` if
  the helper stops or its process ends. If the asker leaves instead, the work on its request is
  cancelled. One that still waits is dropped when its turn comes, and counts as waiting until then.
  If the asker was in another process, the work on it may start before that is known, and is then
  cancelled.
- A handler can be a plain function too, which works on a thread. It should watch
  `this_task().stop` and return once that is set: after its asker has left, the helper waits for it
  before it takes the next letter.
- Two helpers that ask each other at the same time wait for each other.
- A mailbox is for content. How a helper is doing is its task's to say: `helper.task.state`.

## Flow composition

**Nodes are verbs; state flows via `ctx.state.data`.** A Flow is an ordered
chain of verb calls: each verb receives one input (the previous step's return),
produces one output, and reads or writes shared state through `ctx.state.data`.
There is no implicit multi-input handoff and no per-call verb context — those
are the composition contract, not omissions.

Two consequences follow directly:

- **Multi-input handoff is state-mediated.** A verb that needs data from two
  earlier steps reads both from `ctx.state.data`; earlier steps write there.
  The single-input chain shape stays intact.
- **Per-call verb configuration is state-mediated.** A verb parameterized per
  call reads its parameters from `ctx.state.data` (or from its input). The
  verb's `@verb` decoration stays configuration-free.

### Worked example

Two verbs handing off through state — `plan` writes a target; `execute` reads
it back and returns the count of steps it produced.

```python
from typing import Any
from llm_gent.core import Role
from llm_gent.flow import Context, Factory, FlowRunner, verb

planner = Role(name="planner", backend="anthropic", model="claude-sonnet-4-20250514")
worker = Role(name="worker", backend="anthropic", model="claude-sonnet-4-20250514")


@verb(role=planner)
async def plan(ctx: Context, goal: str) -> str:
    """Compute a plan and stash the target on state for downstream verbs."""
    ctx.state.data["target"] = 3  # e.g. derived from goal
    return goal


@verb(role=worker)
async def execute(ctx: Context, _prev: Any) -> int:
    """Read the target from state, do the work, return step count."""
    target = ctx.state.data["target"]
    return target  # pretend we ran `target` steps


ff = Factory(lg)  # lg: Logger — elided for brevity
flow = ff.create("run").call(plan).call(execute)
runner = FlowRunner(lg, platform=platform)  # platform: see below
assert await runner.start(flow, "ship it") == 3  # the run gets a fresh {} as its state
```

A flow is structure: it never runs itself. `runner.start(flow, ...)` starts
a run and returns it at once; awaiting the run gives its result. The same
flow can run many times, at once too, so from its first start on it no
longer changes: a builder method on a started flow, or on a flow under it,
raises.

`execute` did not need a two-argument signature; it read what it needed from
`ctx.state.data`. Adding a third downstream verb that also needs `target` is
free — the state is already there.

A run runs on its runner's platform, not on anything of the flow's:
`FlowRunner(lg, platform=platform)`, with `platform` built once per process by
`PlatformFactory(lg).with_saia_factory(saia_factory).from_config({})`; steps read it
as `ctx.platform`. `PlatformFactory` is in `llm_gent`, `SAIAFactory` in
`llm_gent.platform`. A verb's `ctx.saia` is the SAIA
its role's `SAIAFactory.build(role)` returned, built once per role and shared by
every run on the platform. Sharing is safe because the factory keeps run data
out of it: a SAIA holds configuration only (backend, tools, system prompt), and a
role carries configuration only, so a run's own values reach a step through
`ctx.cost` and `ctx.state`. `ctx.traits` is the platform's trait registry. Every flow of a run,
nested ones included, sees the same platform. On a platform built without a
SAIA factory, a verb that reads `ctx.saia` raises; the others run.

A `Role` can also be just a name, `Role(name="planner")`, when the app's
`SAIAFactory` resolves the backend, model, temperature and max tokens itself
(from its config, by name). Gent reads none of those fields; any left unset
is `None`, for the factory to fill in.

### Return values vs state

A verb has two output channels — its return value and `ctx.state.data`.
Each feeds a different consumer, and the framework never treats them as
alternatives; a verb may use either or both.

**Return values** thread single-hop to the next node:

- `.call(a).call(b)` — `b` receives `a`'s return as its sole positional,
  bound by signature-aware dispatch. A `b` declared as `async def b(ctx)`
  drops the value; `async def b(ctx, prev)` (or `*args`) consumes it. The
  verb signature is the opt-in — there is no separate builder-level marker.
- `.map(body)` — each per-item result is collected into the result list
  (order preserved). `aggregate=` folds the list; omitted, the list is the
  map node's own return.
- `.branch(when=...)` — the predicate receives the previous node's return
  as `prev_result`; the chosen arm's return is the branch node's own return.
- `.iterate(body, until=...)` — each body return becomes the next
  iteration's input; the last iteration's return is the iterate node's
  own return. `until=(result, ctx) -> bool` sees that return as
  `result`.

**State** persists for the whole run and is the channel for anything
other than a single-hop hand-off:

- Multi-hop handoffs. Two verbs that both need a value produced three
  steps earlier read it from `ctx.data.<field>`; the intermediate steps
  don't need to know it exists.
- Loop and branch predicates. `until=` and `when=` receive `ctx` and
  read `ctx.data.<field>` when the deciding signal isn't in the just-
  returned value.
- Checkpoint / resume. A checkpoint holds `ctx.state.data` and the
  values in flight between steps: the input of the step a chain is at,
  the value an iterate carries into its pass. Those values must be plain
  JSON, pydantic models, or objects with `to_dict()` and a classmethod
  `from_dict()`. The state type is declared via `state_factory=` on the
  factory (`TypeStateFactory(MyState)`); a run's state is
  `start(flow, state=...)`, and a run given none gets `state_factory.new()`
  (else an empty `dict`). A resumed run takes its state from the
  checkpoint.
- Aggregation across concurrent items. Under `.map(state=proj, merge=fn)`
  each item projects an isolated child payload and folds back through
  `merge` — cross-item accumulation lives in state, not in the returned
  list. Items run concurrently; `merge` fires in completion order, not
  input order. For input-ordered folding, use `aggregate=` instead.

**"Return AND mutate" is idiomatic when a value has two consumers.**
Verifier's `judge` returns the verdict (so the chain can carry it) and
also writes `ctx.data.reviews_agree` because the enclosing
`.iterate(until=lambda _r, ctx: ctx.data.reviews_agree, ...)` reads state,
not the return. Structured-agent's `triage` returns the `TriageResponse`
(so the awaited run yields it as the flow's final value) and also writes
`ctx.data.final_triage` because the state slot is what the checkpoint
carries across resume. Neither pattern is redundant — each channel has a
different consumer.

Rubric for picking a channel when only one consumer needs the value:

- Next verb is the only consumer → return; skip the state slot.
- The consumer is >1 step downstream or is a loop/branch predicate →
  state.
- Two consumers of different kinds → both.

### Map: over items, or over members

`.map(body)` runs one body on each item of its input. Given a list,
`.map([a, b, c])` runs each member once on the step's input — an
ensemble — and `aggregate` reduces their results; `majority`,
`unanimous`, `mean` and `weighted` (`llm_gent.flow`) cover common votes:

```python
flow.call(load).map([grade_strict, grade_lenient, grade_holistic], aggregate=majority)
```

Both are the same primitive: every map option applies to members too —
`strict=False`, `.guard`, `.on_error`, `.on_item_complete`,
`max_concurrency`, a per-member `state=` / `merge`, shortcut skips, halt
and resume.

### Halt, interruption and resume

A checkpoint is a snapshot of the whole run, as a git commit is of a
repository: every live scope, and the cursor of every running
structure — the step a chain is at and that step's input, the pass an
iterate is in and the value it carries, the arm a branch took, a Loop
call's paused SAIA turn. Resume checks the snapshot out and continues
every structure at its cursor, so **only the step that was running when
the checkpoint was taken runs again**; completed steps and passes do not.

The halt is cooperative. Under it, **a step either completes or is
interrupted**:

- A step that returns has completed; its work is kept.
- A step that stops before finishing its work raises
  `llm_gent.flow.Interrupted` (a `BaseException`, so rescue policies and
  non-strict maps don't treat it as a failure). A Loop call that leaves
  a paused SAIA turn makes its step interrupted without raising. The
  turn continues on resume within what is left of its SAIA caps
  (`max_iterations`, `max_total_tokens`), counted over every call that
  ran it; `timeout_secs` applies per call.
  `Interrupted` raised while no halt is set is a `RuntimeError`.

When the halt is set, every part of the run stops at the next place the
framework looks — a chain after its step, an iterate before its next
pass, a map item before it starts — however deeply nested and however
many map items run at once; an LLM call in flight finishes (or its SAIA
turn pauses) first. A chain's cursor stays on an interrupted step and
moves past a completed one; a completed last step does not stop the
chain. Chains, iterates and maps that stop before their end raise
`Interrupted` to the step running them, and each part stays registered
where it stopped. Once everything has stopped, the run writes one
`halted` commit holding every position and returns `HALTED`: the halted
run's state is in that commit. A halted history is never marked
complete. A run whose last step completed returns that step's result —
`None` included — even when the halt was set during it: it finished.

A run has one halt, passed as `start(flow, halt=event)`; every flow of the
run observes it as `ctx.halt`. The halt belongs to the run, not the flow:
one flow run several times at once takes one event per run, and setting
it pauses that run alone. `run.halt()` on the run `start()` returned does
the same, also for a run started without an event.

A map's cursor is its item list — resolved once, never evaluated again
on resume — and its done items with their results. On resume a
completed item does not run again and its merge is not applied again, a
running item continues where it was (the guard, which admitted it, is
not asked again), and items that had not started run. A failed item of
a `strict=False` map and an item the guard skipped are done too: they
do not run again, the guard is not asked again, and
the map's result holds their `Failure` / `Skipped` as before — a
restored `Failure` carries a `RestoredError` with the original
exception's type name and message (an exception is not storable). A
`strict=True` failure raises out of the run, so its item runs again from
the last save. Items and their results must be plain JSON, pydantic
models, or objects with `to_dict()` and a classmethod `from_dict()`. The
map's result list, `Failure` and `Skipped` included, is stored the same way
wherever it goes next — a step's input, an iterate's carried value — and
a `Failure` there too comes back with a `RestoredError`.

A map's `max_concurrency` can be computed when the map starts:
`(items, ctx) -> int` with the resolved items, e.g. from the budget left
in `ctx.cost`. Items over it wait for a free slot, and every item counts
against the same tracker. It is not saved: a resumed map computes it
again from the restored spend.

A step that runs again gets the input it had. Consequence: **verbs must
be idempotent-in-effects** at the step level. Reading state, mutating
state, and returning a value are safe to repeat only when the repeated
work is idempotent. Checkpoints preserve mutations already made. Side
effects that are not idempotent — outbound HTTP writes, message sends,
ledger appends — must be
guarded by the verb itself (idempotency keys, "did I already do this"
checks against state or an external record), or split into their own
step so a rerun of a later step does not repeat them.

A map over members — `.map([judge_a, judge_b, judge_c],
aggregate=majority)`, each member run once on the step's input — follows
the same rule: a halted ensemble keeps its finished members and their
results, and resume continues the rest — a paused Loop turn in a member
resumes mid-turn. Members are matched to their results by what they run
and their order among members running the same thing, not by position:
a reordered list keeps them, an added member runs, a removed one is
dropped.

Positions are recorded by node id: a step's kind, its target and its
order among the chain's steps with the same kind and target — not its
position in the chain. A named step (`name=` on `.call`, `.then`,
`.iterate`, `.map`, `.branch`) is identified by its name alone, so
moving or renaming the verb it calls keeps its id; an unnamed `.call`
step is identified by its verb's module and qualname. Name the steps
whose positions should survive refactors.

Every commit holds the structure of the flow that wrote it (steps by
these identities), and records its hash as `flow_root_hash`:
`History.structure(commit)` reads it back, and
`Structure.diff(Structure.of(flow))` says which steps a flow
today kept, added (and where) and removed.

`start=Restart(at)` starts over from a commit's data instead of
continuing it. `"latest"`, a commit hash or a checkpoint name selects
the commit as `Resume(at)` does, and the run's commits are parented on it.
The run takes the commit's root state and the accounting of the
resources the top-level flow declares (its cost tracker's spend), and
nothing else: every chain starts at its first step, no scope, paused
turn or set signal comes back, and per-run resources start fresh. A flow
whose structure changed since the commit was written runs normally, so
an app can compare `History.structure(head)` with `Structure.of(flow)`
and restart when they differ. The steps ahead of the work
left to do run again, and decide from state whether they have anything
to do. A commit older than the head brings its resources back as they
were then: spend recorded after it is not counted.

`Resume` continues the run where it stopped: the same code picks up
after a halt or a crash, and only the interrupted step runs again.
`Restart` runs it again from the top on the data it had: after a deploy
changed the flow, or to take a finished run further.

| From the commit | `Resume(at)` | `Restart(at)` |
|---|---|---|
| Root state | restored | restored |
| Declared resources (a cost tracker's spend) | restored | restored |
| Positions: chain step, iterate pass, map items, branch arm | continued | dropped: every chain starts at its first step |
| Child scopes, paused Loop turns | restored | dropped |
| Set signals | set again | not set |
| Per-run resources (`with_budget` children) | restored | fresh |
| Completed steps | not run again | run again, deciding from state what is left |
| A step the flow no longer has | raises | not looked for |

Current limits:

- A deploy that inserts steps keeps positions valid; resuming into a
  flow that no longer has the saved step raises, naming its path
  (`Restart` starts such a history over from its data).
  Reordering steps can make a step run again.
- Adding `name=` to a step changes its node id (and its descendants').
  A checkpoint at that step fails to resume until the run completes.

### Shortcuts

A halt pauses the run. A shortcut moves it forward: on a signal, a part
of the flow is cut short — it skips what it can — and the run goes on
after it, still ending with a result.

Signals are named events the app sets, passed per run as
`start(flow, signals={name: event})`. `with_shortcut(name)` makes a flow a
region the signal cuts short; `start()` raises when a region names a
signal the run was not given:

```python
loop = ff.create().iterate(body, max_iters=20).with_shortcut("cut")
flow = (
    ff.create(...)
    .call(prepare)
    .then(loop)  # the region: the cut ends it
    .then(finish)  # runs as usual after it
)
await runner.start(flow, halt=pause, signals={"cut": cut})
```

While the signal is set, the region and every flow under it
fast-forward:

- A chain starts no new step and ends with its last result; one that
  has not started passes its input through. Steps appended with
  `.conclude` are the exception (below).
- An iterate starts no new pass and returns its carried value; a map
  starts no new item (those are `Skipped`, `on_item_complete` fires).
- A Loop turn in flight is aborted, and its call returns the result
  SAIA paused it with (SAIA's `TaskResult`, `paused=True`).

What is already running is neither stopped nor run again: it finishes
with what it has. A step can check `ctx.fast_forward` and return early;
it has completed. The step after the region then runs as usual.

`.conclude(step)` appends a step like `.then` that a cut does not skip:
while its chain fast-forwards, the other steps are skipped and the
`.conclude` steps still run, in order, each with the last completed
result (the chain's input when none completed). Without a cut it is
`.then`. It is not a `finally`: a step that raises, or the halt, stops
the chain as usual.

```python
item = (
    ff.create()
    .call(acquire)  # opens what the item holds
    .then(work)  # a cut aborts its turn; it returns what it has
    .then(record)  # skipped on a cut
    .conclude(release)  # runs either way
)
loop = ff.create().map(item, items=...).with_shortcut("cut")
```

A cut while items are in `work` ends each of them with `release`; items
that had not started are `Skipped` and run nothing.

A signal set outside the region waits for it: a cut during `prepare`
does not touch `prepare`, and `loop` then ends as soon as it starts.
A signal set after the region ended does nothing. A region may not hold
another region on the same signal (run start raises); regions on
different signals may nest. A signal set inside a step, without
awaiting, is seen at that step's boundary.

A cut is not a halt: it writes no checkpoint, and `ctx.halt`, the run's
halt (`start(flow, halt=...)`, or the one `run.halt()` sets), stays unset. A step that
stops for the halt raises `Interrupted` and runs again on resume; a
step that ends early on a cut returns. Setting `ctx.halt` from a step
pauses the whole run (a stop flag stored outside the process, say).

Pausing works while a region fast-forwards: which signals are set is in
every checkpoint, and resume sets them again, so the region goes on
fast-forwarding. A finished run records no signal: the next session
starts with none set.

#### Draining

`with_shortcut(name, drain=True)` makes a region that drains instead:
on the signal it starts nothing new, but work already started runs to
its end. The unit of work is the map item.

- Admission stops as above: no new map item (those are `Skipped`), no
  new iterate pass, no new chain step outside started items;
  `.conclude` steps still run.
- A map item that had started runs as if the region were not cut: its
  chain, the flows under it and their maps, which may start their own
  items.
- In such an item `ctx.draining` is true and `ctx.fast_forward` false: a
  long step (an LLM turn, a search) can wrap up what it has and let the
  item's remaining steps run. A Loop turn in it is not aborted by the
  signal; the run's halt still pauses it.
- A chain step or an iterate pass in flight outside started items is
  not a unit and is cut short, so a region without a map drains like it
  fast-forwards. A region on another signal around a started item still
  cuts it short.

```python
item = ff.create().call(fetch).then(parse).then(store)
work = ff.create().map(item, items=...).with_shortcut("cut", drain=True)
```

A cut while items are in `fetch` lets each of them finish `fetch`,
`parse` and `store`; items that had not started are `Skipped`. A halt
during the drain pauses the started items; resume sets the signal again,
continues them, and still skips the rest.

### Resources

A resource is a run-scoped object with behaviour — a counter, a stats
collector, a rate limiter — whose accounting must survive pause, resume
and shortcut. It implements the `Resource` protocol: `snapshot()` returns
its accounting as JSON-serializable data, `restore(data)` sets it back.
One that gives each run a child of its own also has the optional
`child(...)`, returning a resource that reports to it. Subclassing
`Resource` states the contract and lets type checkers check the methods
against it (a class with the methods and no base works too).

The app declares a typed key once — its name is what the resource is
stored under, so it stays stable — and attaches resources with
`with_resource`. Verbs read them with `ctx.resource(key)`, typed by the
key (`ctx.resource(key, default)` when one may be missing). Type checkers
reject a key for a class that is not a `Resource`, and a value that is
not of its key's type.

```python
class Stats(Resource):
    def snapshot(self) -> dict[str, Any]: ...
    def restore(self, data: dict[str, Any]) -> None: ...
    def child(self, per_item: bool = True) -> Stats: ...  # optional


STATS = ResourceKey[Stats]("stats")

flow = (
    ff.create(...)
    .with_resource(STATS, Stats())  # this flow and every flow below it
    .map(lambda b: b.with_resource(STATS, per_item=True).call(score), items=docs)
)


@verb
async def score(ctx, doc):
    ctx.resource(STATS).record("scored")  # the item's own child Stats
```

- `with_resource(key, value)` — every run of the flow, and every flow
  below it, runs with `value`.
- `with_resource(key, **args)` — each run of the flow (a map item, an
  iterate pass, a `.call`) runs with `child(**args)` of the enclosing
  `key` resource; `start()` raises when there is none.
- `with_resource(key, value, **args)` — each run runs with a child of
  `value`.

Each resource's `snapshot()` is in the checkpoints taken while it is in
use, and resume hands it back to its `restore()` before the run's first
step. The top-level flow's resources are in every commit, the completion
commit included, so a later run continues from them; one every flow
inherits (`Factory.with_resource`) is kept once, at the top; a
per-run child is kept while its run is in progress; a cut runs nothing
again, so nothing is counted twice. What resume means for the accounting —
continue, rebase, ignore — is the resource's own decision, made in
`restore()`. Two keys with the same name in one flow's tree raise at
`start()`: they would share one place in a checkpoint.

A fluent name of the app's own — `flow.with_stats(...)` for
`with_resource(STATS, ...)` — is `resource_method(STATS)`:

- On a `Flow` subclass, built by `Factory(lg, flow_class=MyFlow)`, it
  is typed: the value is checked against the key's type and the chain
  keeps the subclass. Every fluent method returns `Self`, and the
  subflows a `lambda b: ...` body builds are of the enclosing flow's
  class. Type checkers see a body's parameter as typed when the body is a
  `def body(b: MyFlow)`; a lambda's is `Any`.
- `Factory.with_resource_method("with_stats", STATS)` adds it to
  every flow that factory builds, and to their bodies, without a
  subclass of the app's own; `Flow` itself and other factories' flows
  are unchanged. Type checkers do not see it.

`examples/flow/resources.py` runs one through a halt and a resume.

### Cost and budgets

Cost is what calls and operations cost; a cost tracker
(`llm_gent.CostTracker`) records it, and a budget is the limit
it is checked against. Verbs reach the run's tracker as `ctx.cost`:
`ctx.cost.spent` is the cost so far, `ctx.cost.remaining` what can still
be spent before a budget on the chain is reached.

A tracker is the run's, never the flow's: a tracker on the structure would
be shared by every run of it.

- `runner.start(flow, cost=tracker)` — the run tracks its cost on a
  tracker of its own, a child of `tracker`: spend rolls up to `tracker`,
  the run's accounting is the run's. Without `cost=`, the run tracks no
  cost and `ctx.cost` is `None`.
- `with_budget(limit)` — each run of the flow runs on a child of the
  enclosing tracker with that budget; spend rolls up, and every budget on
  the chain is tracked. A map body runs once per item, an iterate body
  once per pass, a subflow once per `.call`, so a budget on the body is a
  per-item, per-pass or per-call budget. A budget needs a run started with
  `cost=`; `start()` raises otherwise.
- Neither — the flow shares the enclosing tracker: map items compete for
  it.

The cost tracker is a resource (see Resources) under the key `COST`:
`with_budget(limit)` is `with_resource(COST, budget=limit)`, `ctx.cost` is
`ctx.resource(COST, None)`, and `with_resource(COST, tracker)` raises.

```python
flow = (
    ff.create(...)
    .map(lambda b: b.with_budget(0.5).call(work), items=topics)  # each item: 0.5
    .call(ff.create().with_budget(3.0).map(...))  # this map: 3.0 in total
)
await runner.start(flow, cost=session_tracker)  # the run's spend rolls up here
```

Gent tracks cost; the agent decides how to keep to its budget. Crossing
a budget latches `exceeded` and `urgent_wrapup` on that tracker and every
tracker below it, which the agent reads through `ctx.cost` (to wrap up,
say); gent stops nothing. A run under an exhausted session tracker sees
`ctx.cost.exceeded`, whatever its own budget. A hard stop is the app's
choice: a tracker built with `halt=` the run's halt event pauses the run
when its budget is crossed.

The running cost is reconstructed across pause, resume and shortcut, the
way every resource's accounting is. Every tracker's spend (and spend by
op) is in the checkpoints, and resume restores it before the run's first
step:

- The run's own tracker is in every commit, the completion commit
  included, so its spend is the total over the whole history: a later run
  of the history continues it. A resumed run restores it into a new
  tracker of its own, never into the one it was started with: the
  caller's tracker sees only what the runs it is given to spend.
- A budgeted run's child is kept while the run is in progress: a run
  halted at 9.0 of a 10.0 budget resumes with 1.0 left. A cut runs no
  step again, so nothing is counted twice.
- After a crash the run resumes from its last save: spend recorded after
  that save is in no checkpoint, so the step that runs again records it
  again. Cost tracking is best effort.

A per-session budget is the session tracker's own: build it with
`budget=` the session's allowance and start each run with `cost=` it. The
history's total is the run's `ctx.cost.spent`, also readable from the
history's head
(`History.snapshot(head).cursors[""]["resources"]["cost"]["spent"]`).

What resume does to the run's spend is its tracker's: gent saves what its
`snapshot()` returns and hands that dict to its `restore()`. The run's
tracker and budgeted runs' children come from `tracker.child()`, so a
`CostTracker` subclass overriding `child()` puts them on its own class,
with keys of its own in the snapshot to decide on in `restore()`.

### One history per run

The checkpoint store is the runner's: `FlowRunner(lg, platform=platform, store=store)`. The
history is the run's: `start(flow, history="session-42")` names it, so one flow
runs many histories, one per run, at once. Every commit the run writes
holds the whole run and goes to that history, wherever in the flow tree
it was taken — committing in a subdirectory commits the repo.

The store is an `appinfra.cas.Store`, and the history is its repository
named by `history=`:

| Store | For |
|---|---|
| `appinfra.cas.MemoryStore(lg)` | tests and short-lived local runs |
| `appinfra.cas.FileStore(lg, root)` | a directory on local disk |
| `llm_gent.flow.stores.PgStore(lg, pg)` | Postgres; run `llm_gent.ensure_schema(lg, pg)` once at process start |

Store calls are synchronous: a checkpoint writes from the event loop's
thread.

Saves are declared with `with_checkpointer()`, on any flow: the top
level, a subflow, a map or iterate body. Inside a flow with a
checkpointer on it or above it, `ctx.checkpoint()` and the checkpoint
policy write commits; elsewhere they write nothing. A save belongs to the
innermost checkpointer enclosing the step; `with_checkpointer("items")`
also moves the tag `tags/items` to each of its saves, so
`start=Resume("items")` goes back to that part's latest checkpoint. Tag
names are repo-global, shared with `ctx.checkpoint(name)`. `start()`
raises on a checkpointer in a run without `history=`, on `history=`
without a store, and on a `Resume` / `Restart` without `history=`.

```python
runner = FlowRunner(lg, platform=platform, store=store)
flow = (
    Factory(lg)
    .create()
    .call(prepare)
    .map(lambda b: b.with_checkpointer("items").call(item), items=...)
)
await runner.start(flow, state=..., history="session-42")  # the run's state and repo
```

### Checkpoint cadence

Three save triggers govern when the framework writes commits:

- **Halt observation** — always on with a store. Setting the ambient
  halt event causes the run to save a `halted` commit before returning.
  This is the durability guarantee for pause/resume across process
  restart. A run whose halt is set is never marked complete and never
  deleted under `gc_on_success`.
- **Explicit `ctx.checkpoint()`** — under a `with_checkpointer()`. Verbs
  invoke the async method to force a save; the chain running the verb is
  at its step, so resuming from that save runs the step again.
  `ctx.checkpoint(name)` also tags the save as a named checkpoint (see
  below).
- **Implicit multi-execution boundary saves** — off by default, and
  under a `with_checkpointer()`. Governed by `CheckpointPolicy`:
    - `on_iterate: bool` — save after every iterate body iteration.
    - `on_map_item: bool` — save after every successful map item
      (body-plus-merge). Failed / skipped / cancelled items never
      save regardless of this flag.

Rationale: writes are cheap in aggregate but not free. Long chain
flows with expensive state don't want a commit after every step, and
iterate / map bodies with cheap per-item work shouldn't pay for a
save every pass. The default (halt-only + explicit) minimizes writes
while preserving the pause/resume promise. Single-execution
primitives (`.call`, `.branch`) have no natural per-item
cadence; verbs at those spots use `ctx.checkpoint()` if a save is
wanted.

```python
flow = (
    ff.create()
    .with_checkpointer()
    .with_checkpoint_policy(on_iterate=True, on_map_item=True)
    .iterate(body, max_iters=10)
)
await runner.start(flow, state=..., history="history-42")
```

Halt-save and `ctx.checkpoint()` are unaffected by the policy — the
policy governs only implicit auto-saves.

On a clean exit under the default `retain` retention, the framework also
commits the run's final state and moves the `complete` tag to it
(`start(flow, ..., retention="gc_on_success")` deletes the history instead). A
history whose head is that commit is complete; the tag stays on the last
finished run's final state when a later run halts past it. A final state
that cannot be serialized is committed without state (and a warning is
logged) rather than failing the finished run.

A run that raises — or is cancelled — writes no commit: the state at a
failure may be half-updated, so the history's head stays at its last
save, which is where `Resume("latest")` continues. The steps that were
running then run again.

### Resume

`start(flow, history=..., start=...)` selects how a run starts from the history:

- `Fresh()` (default) — start from `state=` as given; commits still append
  to the history.
- `Resume("latest")` — check out the newest commit with state and continue every
  structure at its cursor (see above). Commits without state (a final
  state that could not be serialized) are skipped; walking past them is
  logged at warning level. On a
  finished history the run starts from its first step with the final
  state — the same call starts the next session of a long-lived agent.
  Iteration bounds count across runs.
- `Resume("<name>")` — check out the named checkpoint `ctx.checkpoint("<name>")`
  took, the same way: the run's commits continue from there. Once the run
  commits, the commits written after the checkpoint leave the history's
  line (`"latest"` no longer sees them); a run that fails before its first
  commit leaves `HEAD` where it was. `"off"`,
  `"latest"` and `"complete"` cannot name a checkpoint, nor can a string
  of a commit hash's form; an unknown name raises `ValueError` listing
  the names the history has.
- `Resume("<commit hash>")` — the same for any commit of the history.
  `ctx.checkpoint()` returns the hash of the commit it wrote, named or
  not. A commit off the history's line after a reset stays resumable by
  hash until a prune of the repository deletes it.

A corrupt history (a commit, tree or blob missing from the store) raises
`HistoryCorrupt` rather than starting over.

Per-session adjustments to the restored state belong in the flow's first
step.

### Reading a history

A history is the chain of commits one `history=` name accumulates across
runs: each commit's parent is the previous head, in time order. A run
ends in a `halted` commit (halt), the `$end` final-state commit (clean
exit), or at its last save when it raised; the next run's commits pick
up there. `History` reads it:

```python
from llm_gent.flow import History, TypeStateFactory

history = History(store, "history-42")
head = await history.head()  # latest commit, or None
if await history.is_complete():  # last run finished
    state = await history.root_state(head, TypeStateFactory(MyState))
done = await history.last_complete()  # final state of the last finished run
mark = await history.checkpoint("before-review")  # a named checkpoint, or None
names = await history.checkpoint_names()  # every checkpoint name, sorted
commit = await history.commit(head.id)  # any commit by hash, or None
snapshot = await history.snapshot(head)  # root scope, child scopes, cursors
async for commit in history.commits():  # newest first, via parent links
    print(commit.meta.node_path, commit.meta.outcome, commit.meta.timestamp_iso)
```

Each commit is a `FlowCommit`: its `id`, snapshot `tree`, `parents`, and
`meta` — the `CommitMeta` the commit stores as its payload. The meta
carries the `node_path` of its save point and `flow_root_hash` — the
structure hash of the flow that wrote it (`Flow.root_hash()`). Equal root
hashes mean identical node ids, so a history written by one flow can be
resumed by the other.

`llm_gent/examples/flow/durable_resume.md` walks through a halted and
resumed run and the store it leaves on disk: refs, commits, and the
snapshot tree with its cursors.

### Cleaning up a history

Objects stay in the store when nothing reaches them any more: the commits
written after a checkpoint once a run resumed from it with `Resume(<name>)`
or `Resume(<hash>)` commits (resumable by hash until collected), and the objects of
a commit whose process died before moving `HEAD` to it. The framework never deletes them on its own;
a prune of the history's repository does, keeping every ref and
everything a ref reaches:

```python
removed = store.repo("history-42").prune(expire=3600)  # objects deleted
```

Objects written within the last `expire` seconds are kept with everything
they reach, so a prune is safe while a run writes the history: a run puts
a commit's objects before `HEAD` moves to it. A history with a missing
object raises `appinfra.cas.ObjectNotFoundError` and nothing is deleted.
`store.delete_repo("history-42")` removes a whole history, as
`retention="gc_on_success"` does on success.

## Related Projects

- [llm-infer](https://github.com/llm-works/llm-infer) - LLM inference server and client
- [llm-kelt](https://github.com/llm-works/llm-kelt) - Training infrastructure (SFT/DPO)
- [appinfra](https://github.com/llm-works/appinfra) - Application infrastructure utilities

---

Maintained by [LLM Works LLC](https://llm-works.ai) and contributors.
