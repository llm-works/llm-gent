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
import dataclasses
import json
import urllib.request
from abc import abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import zmq
import zmq.asyncio
from appinfra.log import Logger
from appinfra.runtime import Chan, ChanClosedError, Target
from appinfra.service import AsyncService

from .client import HUB, Call, Client, GaveUp, Publication, Reply
from .protocol import (
    MESSAGE_REGISTRY,
    AgentJoined,
    AgentLeft,
    Envelope,
    HeartbeatRequest,
    HeartbeatResponse,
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

RequestHandler = Callable[[Request, str | None], Response]
MessageHandler = Callable[[Message], None]


@dataclass
class _Sockets:
    """A bus's ZMQ sockets: requests and replies, topics out, topics in."""

    context: zmq.asyncio.Context
    rpc: zmq.asyncio.Socket
    pub: zmq.asyncio.Socket
    sub: zmq.asyncio.Socket


class _Bus(AsyncService):
    """The bus of one process, an appinfra service on the runtime's event loop.

    It hands each request to the agent it is for, in this process or in
    another program, and never waits for the answer. Handlers run on the
    event loop: they must not block.
    """

    default_target = Target.LOCAL
    #: The ZMQ peer to ask for an agent that is not known here.
    _upstream: bytes | None = None

    def __init__(self, lg: Logger) -> None:
        self._lg = lg
        self._chan: Chan[Any] = Chan(None)
        self._agents: dict[str, Chan[Any] | bytes] = {}  # its Chan, or its program's ZMQ identity
        self._asked: dict[str, Call] = {}  # by request id: sent to another program, unanswered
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
                item.fail("the bus has stopped")
            else:
                await self._guarded(self._take(item))
        for call in self._asked.values():
            call.fail("the bus has stopped")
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

    # -------------------------------------------------------------------------
    # From this process
    # -------------------------------------------------------------------------

    async def _take(self, item: Any) -> None:
        """Handle what an agent, the hub or the bus itself posted."""
        if isinstance(item, Call):
            try:
                await self._pass_on(item)
            except Exception as e:
                self._lg.warning("request not passed on", extra={"to": item.to, "exception": e})
                item.fail(f"request to {item.to} failed: {e}")
        elif isinstance(item, Reply):
            await self._send(item.peer, item.response.to_envelope())
        elif isinstance(item, Publication):
            await self._publish(item)
        elif isinstance(item, GaveUp):
            self._asked.pop(item.id, None)

    async def _pass_on(self, call: Call) -> None:
        """Hand a request to the agent it is for, or to the program that knows it."""
        self._note_membership(call)
        where = self._agents.get(call.to)
        if where is None and call.peer is None:
            where = self._upstream
        if isinstance(where, bytes):
            passed_on = await self._sent(where, call)
        else:
            passed_on = where is not None and self._posted(call.to, where, call)
        if not passed_on:
            call.fail(f"agent {call.to} is not on the bus")

    def _note_membership(self, call: Call) -> None:
        """Keep where the agent that registers is; forget one that unregisters."""
        if isinstance(call.request, UnregisterRequest):
            self._agents.pop(call.source, None)
        elif isinstance(call.request, RegisterRequest):
            where = call.inbox if call.peer is None else call.peer
            if where is not None:
                self._agents[call.source] = where

    def _posted(self, name: str, chan: Chan[Any], item: Any) -> bool:
        """Post to an agent here; False if it has gone, and it is forgotten."""
        try:
            chan.post(item)
        except ChanClosedError:
            self._agents.pop(name, None)
            return False
        return True

    @abstractmethod
    async def _publish(self, publication: Publication) -> None:
        """Send on what an agent here, or the hub, published."""

    def _tell_agents(self, message: Message) -> None:
        """Post a broadcast to every agent here.

        A heartbeat is answered for each at once: one that is busy reads it
        late, and adds its stats then.
        """
        if isinstance(message, AgentJoined | AgentLeft):
            return  # nothing an agent acts on, and there is one for each agent that starts
        for name, where in list(self._agents.items()):
            if isinstance(where, bytes) or not self._posted(name, where, message):
                continue
            if isinstance(message, HeartbeatRequest):
                alive = HeartbeatResponse(id=message.id, agent_id=name, round_id=message.round_id)
                self._chan.post(Publication(name, HEARTBEAT, alive))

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
        self._asked[call.request.id] = call
        try:
            await self._send(peer, envelope)
        except zmq.ZMQError as e:
            self._asked.pop(call.request.id, None)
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
        """Take another program's request, or its reply, or a chunk of one, to a request sent."""
        envelope = Envelope.from_bytes(frames[-1])
        message = envelope.unwrap(MESSAGE_REGISTRY)
        if isinstance(message, Request):
            source, to = envelope.source or "", envelope.target or HUB
            await self._take(Call(source, to, message, self._chan, peer=frames[0]))
        elif isinstance(message, Response) and message.id in self._asked:
            call = self._asked[message.id]
            if getattr(message, "is_final", True):
                del self._asked[message.id]
            call.answer(message)

    async def _from_topic(self, frames: list[bytes]) -> None:
        """Take what another program published."""
        topic, data = frames
        self._dispatch(topic.decode(), Envelope.from_bytes(data).unwrap(MESSAGE_REGISTRY))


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

    def broadcast(self, message: Message) -> None:
        """Send ``message`` to every agent."""
        self.publish(BROADCAST, message)

    def publish(self, topic: str, message: Message) -> None:
        """Publish ``message`` on ``topic`` to the other programs."""
        self._hub.publish(topic, message)

    async def _pass_on(self, call: Call) -> None:
        """As the base; a request to the hub goes to its handler."""
        if call.to != HUB:
            await super()._pass_on(call)
        elif self._request_handler is None:
            call.fail("the hub takes no requests")
        else:
            self._note_membership(call)
            call.answer(self._request_handler(call.request, call.source))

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
