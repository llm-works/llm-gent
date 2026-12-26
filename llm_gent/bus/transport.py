# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The bus of a process: one coroutine that agents and the hub talk to over Chans.

ZMQ is only between programs, and only the bus uses its sockets:
    ROUTER/DEALER: requests and replies between the hub's program and another
    PUB/SUB:       the hub's broadcasts and topics to other programs
    SUB/PUB:       what agents in other programs publish (heartbeats, topics)
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import urllib.request
from abc import abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import zmq
import zmq.asyncio
from appinfra.log import Logger
from appinfra.runtime import Chan, ChanClosedError, Target
from appinfra.service import AsyncService

from .client import HUB, Call, Client, Finished, Mailbox, Publication, Reply
from .protocol import (
    MESSAGE_REGISTRY,
    AgentJoined,
    AgentLeft,
    Envelope,
    Message,
    RegisterRequest,
    Request,
    Response,
    UnregisterRequest,
)


#: The topic every agent gets.
BROADCAST = "broadcast"
#: The topic agents answer the hub's heartbeats on.
HEARTBEAT = "heartbeat"

#: Milliseconds a closing socket has to send what it still holds.
_LINGER_MS = 100


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class CoordinatorBusConfig:
    """Configuration for the coordinator (hub) side of the bus."""

    router_port: int = 5555
    pub_port: int = 5556
    sub_port: int = 5557
    bind_host: str = "*"


@dataclass
class WorkerBusConfig:
    """Configuration for the bus of a program outside the hub."""

    coordinator_host: str = "localhost"
    router_port: int = 5555
    pub_port: int = 5556
    sub_port: int = 5557

    @property
    def router_addr(self) -> str:
        return f"tcp://{self.coordinator_host}:{self.router_port}"

    @property
    def pub_addr(self) -> str:
        return f"tcp://{self.coordinator_host}:{self.pub_port}"

    @property
    def sub_addr(self) -> str:
        return f"tcp://{self.coordinator_host}:{self.sub_port}"


# =============================================================================
# Exceptions
# =============================================================================


class BusError(Exception):
    """Base exception for bus operations."""


class BusTimeoutError(BusError):
    """Request timed out waiting for response."""


class BusConnectionError(BusError):
    """Failed to connect or bind."""


# =============================================================================
# Both sides
# =============================================================================

#: Answers a request, also given the ZMQ identity of the program it comes from: None for this one.
RequestHandler = Callable[[Request, bytes | None], Response]
MessageHandler = Callable[[Message], None]


@dataclass
class _Sockets:
    """A bus's ZMQ sockets: requests and replies, topics out, topics in."""

    context: zmq.asyncio.Context
    rpc: zmq.asyncio.Socket
    pub: zmq.asyncio.Socket
    sub: zmq.asyncio.Socket


@dataclass
class _Local:
    """An agent of this process: the id of the Client that registered it, and its Chans."""

    client: str
    mailbox: Mailbox


@dataclass
class _Forget:
    """Agent ``name`` is to be dropped, whoever holds the name."""

    name: str


class _Bus(AsyncService):
    """The bus of one process, an appinfra service on the runtime's event loop.

    It hands each request to the agent it is for, in this process or in
    another program, and never waits for the answer. It fails the ones an
    agent leaves unanswered. Handlers run on the event loop: they must not
    block.
    """

    default_target = Target.LOCAL
    #: The ZMQ peer to ask for an agent that is not known here.
    _upstream: bytes | None = None

    def __init__(self, lg: Logger) -> None:
        self._lg = lg
        self._chan: Chan[Any] = Chan(None)
        self._agents: dict[str, _Local | bytes] = {}  # bytes: its program's ZMQ identity
        self._calls: dict[str, Call] = {}  # by id, until answered or given up
        self._handlers: dict[str, list[MessageHandler]] = {}
        self._sockets: _Sockets | None = None

    def client(self, name: str) -> Client:
        """The bus as agent ``name`` uses it."""
        return Client(name, self._chan)

    def subscribe(self, topic: str, handler: MessageHandler) -> None:
        """Call ``handler`` with what another program publishes on ``topic``; "" takes the rest."""
        self._handlers.setdefault(topic, []).append(handler)

    async def run(self) -> None:
        """Pass messages on until stopped."""
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self._read(self._open.rpc, self._from_peer))
            tasks.create_task(self._read(self._open.sub, self._from_topic))
            async for item in self._chan:
                await self._guarded(self._take(item))
                await asyncio.sleep(0)  # nor does the Chan yield while items wait

    async def finalize(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Fail the requests still unanswered, send the rest, then close the sockets."""
        self._chan.close()
        async for item in self._chan:
            if isinstance(item, Call):
                self._calls[item.id] = item
            else:
                await self._guarded(self._take(item))
        await self._fail(list(self._calls.values()), "the bus has stopped")
        if self._sockets is not None:
            for sock in (self._sockets.rpc, self._sockets.pub, self._sockets.sub):
                sock.close(linger=_LINGER_MS)
            await asyncio.to_thread(self._sockets.context.term)
            self._sockets = None

    @property
    def _open(self) -> _Sockets:
        """The open sockets."""
        if self._sockets is None:
            raise RuntimeError("bus not started")
        return self._sockets

    async def _guarded(self, work: Awaitable[None]) -> None:
        """Await ``work`` on one message; its failure is logged and does not end the bus."""
        try:
            await work
        except Exception as e:
            self._lg.warning("bus message failed", extra={"exception": e})

    async def _take(self, item: Any) -> None:
        """Handle what an agent, the hub or the bus itself posted."""
        if isinstance(item, Call):
            await self._start(item)
        elif isinstance(item, Reply):
            await self._pass_back(item.call, item.response)
        elif isinstance(item, Publication):
            await self._publish(item)
        elif isinstance(item, Finished):
            self._calls.pop(item.call, None)
        elif isinstance(item, _Forget):
            await self._drop(item.name, f"agent {item.name} was removed from the bus")

    # -------------------------------------------------------------------------
    # Requests
    # -------------------------------------------------------------------------

    async def _start(self, call: Call) -> None:
        """Pass a new request on; one that cannot be fails at once."""
        self._calls[call.id] = call
        try:
            passed_on = await self._passed_on(call)
        except Exception as e:
            self._lg.warning("request not passed on", extra={"to": call.to, "exception": e})
            await self._fail([call], f"request to {call.to} failed: {e}")
            return
        if not passed_on:
            await self._fail([call], f"agent {call.to} is not on the bus")

    async def _passed_on(self, call: Call) -> bool:
        """Hand a request to the agent it is for, or to the program that knows it, if any does."""
        where = self._agents.get(call.to)
        if where is None and call.peer is None:
            where = self._upstream
        if isinstance(where, _Local):
            return _posted(where.mailbox.requests, call)
        return where is not None and await self._sent(where, call)

    async def _pass_back(self, call_id: str, response: Response) -> None:
        """Take a response, or a chunk of one, to a call; dropped if that waits no more."""
        call = self._calls.get(call_id)
        if call is None:
            return
        response.id = call.request.id  # another program answers to the call's id
        if getattr(response, "is_final", True):
            await self._settle(call, response)
        else:
            await self._deliver(call, response)

    async def _settle(self, call: Call, response: Response) -> None:
        """Give a call its last response, once the bus is as the hub's response says."""
        del self._calls[call.id]
        if call.to == HUB and response.success:
            await self._note_membership(call)
        await self._deliver(call, response)

    async def _deliver(self, call: Call, response: Response) -> None:
        """Send a response, or a chunk of one, to the program its call came from."""
        if call.peer is None:
            call.answer(response)
        else:
            await self._send(call.peer, response.to_envelope())

    async def _fail(self, calls: Iterable[Call], error: str) -> None:
        """Answer each call with a failure."""
        for call in calls:
            self._calls.pop(call.id, None)
            await self._guarded(self._deliver(call, call.failure(error)))

    # -------------------------------------------------------------------------
    # Agents
    # -------------------------------------------------------------------------

    async def _note_membership(self, call: Call) -> None:
        """Keep where the agent that has registered is; drop one that has unregistered."""
        request = call.request
        if isinstance(request, UnregisterRequest) and self._holds(call, request.agent_id):
            await self._drop(request.agent_id, f"agent {request.agent_id} has left the bus")
        elif isinstance(request, RegisterRequest):
            await self._drop(request.agent_id, f"agent {request.agent_id} has registered anew")
            if isinstance(call.caller, bytes):
                self._agents[request.agent_id] = call.caller
            elif call.mailbox is not None:
                self._agents[request.agent_id] = _Local(call.caller, call.mailbox)

    def _holds(self, call: Call, name: str) -> bool:
        """True if agent ``name`` was registered by the caller, or by the caller's program."""
        agent = self._agents.get(name)
        return (agent.client if isinstance(agent, _Local) else agent) == call.caller

    async def _drop(self, name: str, error: str) -> None:
        """Forget an agent, and fail the calls it leaves: those to it, and its own."""
        agent = self._agents.pop(name, None)
        if agent is None:
            return
        client = agent.client if isinstance(agent, _Local) else None
        left = [c for c in self._calls.values() if c.to == name or c.caller == client]
        await self._fail(left, error)

    @abstractmethod
    async def _publish(self, publication: Publication) -> None:
        """Send on what an agent here, or the hub, published."""

    def _tell_agents(self, message: Message) -> None:
        """Post a broadcast to every agent here."""
        if isinstance(message, AgentJoined | AgentLeft):
            return  # nothing an agent acts on, and there is one for each agent that starts
        for agent in self._agents.values():
            if isinstance(agent, _Local):
                _posted(agent.mailbox.broadcasts, message)

    def _dispatch(self, topic: str, message: Message) -> None:
        """Call the topic's handlers."""
        for handler in self._handlers.get(topic) or self._handlers.get("") or ():
            handler(message)

    # -------------------------------------------------------------------------
    # Between programs
    # -------------------------------------------------------------------------

    async def _send(self, peer: bytes, envelope: Envelope) -> None:
        """Send to another program; ZMQError at once if it is not there or takes no more."""
        frames = [b"", envelope.to_bytes()]
        await self._open.rpc.send_multipart([peer, *frames] if peer else frames, zmq.NOBLOCK)

    async def _sent(self, peer: bytes, call: Call) -> bool:
        """Send a request to the program its agent is in; False if that is not connected."""
        envelope = call.request.to_envelope()
        envelope.source, envelope.target = call.source, call.to
        envelope.payload["id"] = call.id
        try:
            await self._send(peer, envelope)
        except zmq.ZMQError as e:
            if e.errno != zmq.EHOSTUNREACH:
                raise
            return False  # the agent stays known: its program may connect again
        return True

    async def _send_topic(self, publication: Publication) -> None:
        """Publish to the other programs."""
        envelope = publication.message.to_envelope()
        envelope.source = publication.source
        await self._open.pub.send_multipart([publication.topic.encode(), envelope.to_bytes()])

    async def _read(
        self, sock: zmq.asyncio.Socket, handle: Callable[[list[bytes]], Awaitable[None]]
    ) -> None:
        """Handle every message ``sock`` receives."""
        while True:
            await self._guarded(handle(await sock.recv_multipart()))
            await asyncio.sleep(0)  # receiving does not yield while messages wait

    async def _from_peer(self, frames: list[bytes]) -> None:
        """Take another program's request, or its reply, or a chunk of one, to a call sent there."""
        envelope = Envelope.from_bytes(frames[-1])
        message = envelope.unwrap(MESSAGE_REGISTRY)
        if isinstance(message, Request):
            source, to = envelope.source or "", envelope.target or HUB
            await self._start(Call(source, to, message, self._chan, caller=frames[0]))
        elif isinstance(message, Response):
            await self._pass_back(message.id, message)

    async def _from_topic(self, frames: list[bytes]) -> None:
        """Take what another program published."""
        topic, data = frames
        self._dispatch(topic.decode(), Envelope.from_bytes(data).unwrap(MESSAGE_REGISTRY))


def _not_yours(name: str) -> str:
    """The error for unregistering an agent that another client, or program, registered."""
    return f"agent {name} was not registered by its sender"


def _posted(chan: Chan[Any], item: Any) -> bool:
    """Post to an agent of this process; False if it has gone."""
    try:
        chan.post(item)
    except ChanClosedError:
        return False
    return True


# =============================================================================
# The hub's side
# =============================================================================


class ZMQCoordinatorBus(_Bus):
    """The bus of the hub's process: ``bind()`` it, then spawn it on a ``Services``."""

    name = "hub-bus"

    def __init__(self, lg: Logger, config: CoordinatorBusConfig | None = None) -> None:
        super().__init__(lg)
        self._config = config or CoordinatorBusConfig()
        self._hub = self.client(HUB)
        self._request_handler: RequestHandler | None = None

    def bind(self) -> None:
        """Bind the ports other programs connect to.

        Raises:
            zmq.ZMQError: A port is in use; none is left bound.
        """
        cfg = self._config
        ctx = zmq.asyncio.Context()
        try:
            sockets = _Sockets(ctx, *(ctx.socket(k) for k in (zmq.ROUTER, zmq.PUB, zmq.SUB)))
            sockets.rpc.setsockopt(zmq.ROUTER_MANDATORY, 1)  # an agent's lost program is an error
            sockets.rpc.bind(f"tcp://{cfg.bind_host}:{cfg.router_port}")
            sockets.pub.bind(f"tcp://{cfg.bind_host}:{cfg.pub_port}")
            sockets.sub.bind(f"tcp://{cfg.bind_host}:{cfg.sub_port}")
            sockets.sub.setsockopt(zmq.SUBSCRIBE, b"")
        except zmq.ZMQError:
            ctx.destroy(linger=0)
            raise
        self._sockets = sockets

    def on_request(self, handler: RequestHandler) -> None:
        """Have ``handler`` answer the requests agents send to the hub."""
        self._request_handler = handler

    def forget(self, name: str) -> None:
        """Drop agent ``name``, wherever it is: requests to it fail, also those it has not answered.

        For an agent that has ended, or is taken for dead, without
        unregistering; its name is free again.
        """
        with contextlib.suppress(ChanClosedError):  # stopped: it knows no agent any more
            self._chan.post(_Forget(name))

    def broadcast(self, message: Message) -> None:
        """Send ``message`` to every agent."""
        self.publish(BROADCAST, message)

    def publish(self, topic: str, message: Message) -> None:
        """Publish ``message`` on ``topic`` to the other programs."""
        self._hub.publish(topic, message)

    async def _passed_on(self, call: Call) -> bool:
        """As the base; a request to the hub goes to its handler, and is answered."""
        if call.to != HUB:
            return await super()._passed_on(call)
        await self._settle(call, await self._hub_response(call))
        return True

    async def _hub_response(self, call: Call) -> Response:
        """The handler's response, unless the caller may not have the name it asks for."""
        request = call.request
        if isinstance(request, UnregisterRequest) and not self._holds(call, request.agent_id):
            return call.failure(_not_yours(request.agent_id))
        if isinstance(request, RegisterRequest) and await self._taken(call, request.agent_id):
            return call.failure(f"agent name {request.agent_id} is taken")
        if self._request_handler is None:
            return call.failure("the hub takes no requests")
        return self._request_handler(request, call.peer)

    async def _taken(self, call: Call, name: str) -> bool:
        """True if ``name`` is the hub's, or that of an agent which is not the caller's own."""
        if name == HUB:
            return True
        agent = self._agents.get(name)
        if agent is None or self._holds(call, name):
            return False
        if isinstance(agent, _Local):
            return call.peer is not None  # of two clients here, the newer is the agent's next run
        return await self._connected(agent)

    async def _connected(self, peer: bytes) -> bool:
        """True if another program is there: it is sent an answer to no call, which it drops."""
        try:
            await self._send(peer, Response(id="").to_envelope())
        except zmq.ZMQError as e:
            return e.errno != zmq.EHOSTUNREACH
        return True

    async def _publish(self, publication: Publication) -> None:
        """The hub's goes to the agents, an agent's to the hub."""
        if publication.source != HUB:
            self._dispatch(publication.topic, publication.message)
            return
        await self._send_topic(publication)
        if publication.topic == BROADCAST:
            self._tell_agents(publication.message)


# =============================================================================
# Outside the hub
# =============================================================================


class ZMQWorkerBus(_Bus):
    """The bus of a program outside the hub, one for all its agents: spawn it on a ``Services``."""

    name = "bus"
    _upstream = b""  # a DEALER's one peer: the hub

    def __init__(self, lg: Logger, config: WorkerBusConfig | None = None) -> None:
        super().__init__(lg)
        self._config = config or WorkerBusConfig()
        self.subscribe(BROADCAST, self._tell_agents)

    @classmethod
    def discover(cls, lg: Logger, hub_url: str) -> ZMQWorkerBus:
        """A bus for the hub whose HTTP API is at ``hub_url`` (``"http://localhost:8080"``).

        Raises:
            ConnectionError: The hub is unreachable or returns no bus config.
        """
        return cls(lg, _fetch_config(f"{hub_url.rstrip('/')}/bus/config"))

    async def setup(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Connect to the hub; what is sent before it is there waits for it."""
        cfg = self._config
        ctx = zmq.asyncio.Context()
        sockets = _Sockets(ctx, *(ctx.socket(k) for k in (zmq.DEALER, zmq.PUB, zmq.SUB)))
        sockets.rpc.setsockopt_string(zmq.IDENTITY, uuid4().hex)  # the same after a reconnect
        sockets.rpc.connect(cfg.router_addr)
        sockets.pub.connect(cfg.sub_addr)
        sockets.sub.connect(cfg.pub_addr)
        sockets.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self._sockets = sockets

    async def _passed_on(self, call: Call) -> bool:
        """As the base; one client's agent is not unregistered by another: the hub sees no clients."""
        request = call.request
        if (
            isinstance(request, UnregisterRequest)
            and request.agent_id in self._agents
            and not self._holds(call, request.agent_id)
        ):
            await self._fail([call], _not_yours(request.agent_id))
            return True
        return await super()._passed_on(call)

    async def _publish(self, publication: Publication) -> None:
        """An agent's goes to the hub."""
        await self._send_topic(publication)


def _fetch_config(url: str) -> WorkerBusConfig:
    """The bus config a hub's HTTP API returns; ConnectionError if it does not."""
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read())
    except Exception as e:
        raise ConnectionError(f"failed to fetch bus config from {url}: {e}") from e
    if not isinstance(data, dict):
        raise ConnectionError(
            f"invalid bus config from {url}: expected object, got {type(data).__name__}"
        )
    fields = {f.name for f in dataclasses.fields(WorkerBusConfig)}
    try:
        return WorkerBusConfig(**{k: v for k, v in data.items() if k in fields})
    except (TypeError, ValueError) as e:
        raise ConnectionError(f"invalid bus config from {url}: {e}") from e
