# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The bus of a program: it passes each request on to the mailbox of the agent it is for.

ZMQ is only between programs, and only the bus uses its socket: a ROUTER in the hub's program, a
DEALER in every other. Requests, replies and topics all go over the one connection between the two.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import math
import sys
import urllib.parse
import urllib.request
from abc import abstractmethod
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable, Hashable
from dataclasses import dataclass
from functools import partial
from typing import Any, cast
from uuid import uuid4

import zmq
import zmq.asyncio
from appinfra.log import Logger
from appinfra.rate_limit import Backoff
from appinfra.runtime import (
    Chan,
    ChanClosedError,
    Inbox,
    InboxConfig,
    StoppedError,
    StopSignal,
    Target,
)
from appinfra.service import AsyncService

from .client import HUB, Call, Client, Join, Link, Publication
from .delivery import ask_once, deliver, is_final, new_reply
from .protocol import (
    MESSAGE_REGISTRY,
    AgentBusy,
    Envelope,
    Message,
    RegisterRequest,
    Request,
    RequestAbandoned,
    RequestReceived,
    Response,
    ShutdownNotice,
    UnregisterRequest,
)


#: The topic every agent of another program gets; the hub follows its own through their runs.
BROADCAST = "broadcast"
#: The topic agents answer the hub's heartbeats on.
HEARTBEAT = "heartbeat"
#: The topic the hub tells other programs on who joins and leaves; no broadcast, as those go to
#: every agent, and there is a notice for each one that starts.
MEMBERSHIP = "membership"

#: Milliseconds a closing socket has to send what it still holds.
_LINGER_MS = 100
#: The longest time ZMQ takes, in milliseconds: about 25 days.
_MAX_MS = 2**31 - 1
#: The bus passes a request on at once: how many may wait is up to the mailbox of the agent asked.
_BUS_INBOX = InboxConfig(max_pending=sys.maxsize)
#: Why a request fails that the bus leaves unanswered.
_STOPPED = "the bus has stopped"
#: How often a program says that it is there, in the time without a word that would have who asked
#: its agent take it for gone.
_WORDS = 5


# =============================================================================
# Configuration
# =============================================================================


def _check_lost_after(seconds: Any) -> None:
    """ValueError unless it is a number over 0; infinity is no limit."""
    if not (isinstance(seconds, (int, float)) and seconds > 0):
        raise ValueError(f"lost_after must be over 0, not {seconds!r}")


@dataclass
class CoordinatorBusConfig:
    """Configuration for the coordinator (hub) side of the bus."""

    router_port: int = 5555
    bind_host: str = "*"
    lost_after: float = 15.0  # as WorkerBusConfig's

    def __post_init__(self) -> None:
        _check_lost_after(self.lost_after)


@dataclass
class WorkerBusConfig:
    """Configuration for the bus of a program outside the hub."""

    coordinator_host: str = "localhost"
    router_port: int = 5555
    # Seconds without a word on a request of this program's, after which the one asked, or the hub,
    # is taken for gone and the request fails. It goes with the request: who has it says so in time.
    # Also how long the connection may be silent, or take for one message, before it is given up
    lost_after: float = 15.0

    def __post_init__(self) -> None:
        _check_lost_after(self.lost_after)

    @property
    def router_addr(self) -> str:
        return f"tcp://{self.coordinator_host}:{self.router_port}"


# =============================================================================
# Both sides
# =============================================================================

#: Answers a request, also given the ZMQ identity of the program it comes from: None for this one.
RequestHandler = Callable[[Request, bytes | None], Response]
MessageHandler = Callable[[Message], None]


@dataclass
class Holder:
    """Who held the name ``name`` when the bus was asked; ``agent`` is None if nobody did."""

    name: str
    agent: Join | bytes | None


@dataclass(eq=False)
class _Asked:
    """A call the bus has not answered yet.

    ``peer`` is the ZMQ identity of the program it comes from, None if that is
    this one; ``gone`` is set once its caller has left, which gives it up
    after ``lost_after`` seconds without a word. ``reply`` takes a chunk, and
    whether it is the last; it is False if the caller's program is not connected.
    """

    call: Call
    peer: bytes | None
    reply: Callable[[Response, bool], Awaitable[bool]]
    gone: StopSignal
    lost_after: float
    last: Response | None = None  # its last chunk, once that is on its way
    task: asyncio.Task[None] | None = None  # the one at work on it


class _Bus(AsyncService):
    """The bus of one program, an appinfra service on the runtime's event loop.

    It passes each request on to the agent it is for, in this program or in
    another, and the reply back, chunk by chunk. It sends one from here again
    while the agent is busy, and fails the ones an agent leaves unanswered.
    Handlers run on the event loop: they must not block. A bus runs once.
    """

    default_target = Target.LOCAL
    #: The ZMQ peer to ask for an agent that is not known here.
    _upstream: bytes | None = None

    def __init__(self, lg: Logger, lost_after: float) -> None:
        self._lg = lg
        self._lost_after = lost_after
        self._inbox = Inbox(_BUS_INBOX)
        self._notes: Chan[Publication | Holder] = Chan(None)
        self._agents: dict[str, Join | bytes] = {}  # bytes: its program's ZMQ identity
        self._joining: Counter[str] = Counter()  # by name, the Joins the hub has yet to answer
        self._asked: dict[str, set[_Asked]] = {}  # by the agent asked
        self._replies: dict[str, Chan[Response]] = {}  # from other programs, by the id asked with
        self._handlers: dict[str, list[MessageHandler]] = {}
        self._tasks = asyncio.TaskGroup()
        self._socket: zmq.asyncio.Socket | None = None  # with a ZMQ context of its own
        self._ended = StopSignal()  # set however the run ends, also as it fails

    def link(self) -> Link:
        """The bus for any agent of this program: a platform with a ``BusTrait`` is given it."""
        return Link(self._inbox.client(), self._notes)

    def client(self, name: str) -> Client:
        """The bus as agent ``name`` uses it."""
        return self.link().client(name)

    def subscribe(self, topic: str, handler: MessageHandler) -> None:
        """Call ``handler`` with what comes in on ``topic``; "" takes the topics without a handler.

        The hub's bus gets what agents publish. Another program's gets what the hub publishes, but
        only while an agent of that program is on the bus.
        """
        self._handlers.setdefault(topic, []).append(handler)

    async def run(self) -> None:
        """Pass messages on until stopped."""
        async with self._tasks as tasks:
            tasks.create_task(self._read_socket())
            tasks.create_task(self._read_notes())
            try:
                await self._read_calls()
            finally:
                self._ended.set()

    async def _read_calls(self) -> None:
        """Start work on each call of a client here."""
        async for key, call in self._inbox:
            reply, gone = partial(self._answer, key), self._inbox.gone(key)
            asked = _Asked(call, None, reply, gone, self._lost_after)
            self._start(asked, self._seat if isinstance(call, Join) else self._pass_on)
            await asyncio.sleep(0)  # the Inbox does not yield while calls wait

    async def finalize(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Fail the unanswered requests, send the rest, then close the socket."""
        self._ended.set()
        self._inbox.close()
        async for key, call in self._inbox:
            self._inbox.reply(key, call.failure(_STOPPED))
        self._notes.close()
        async for note in self._notes:
            await self._guarded(self._take(note))
        for name in list(self._asked):
            await self._fail(name, _STOPPED)
        if self._socket is not None:
            self._socket.close(linger=_LINGER_MS)
            await asyncio.to_thread(self._socket.context.term)
            self._socket = None

    def _new_socket(self, kind: int) -> zmq.asyncio.Socket:
        """A socket for the bus, with a ZMQ context of its own."""
        sock = zmq.asyncio.Context().socket(kind)
        sock.setsockopt(zmq.SNDHWM, 0)  # no limit: past one, a send fails
        # A connection is given up once ZMQ gets no answer for lost_after seconds: not every one
        # that breaks is reported, and only a program that knows connects again
        lost_after = int(min(max(self._lost_after * 1000, _WORDS), _MAX_MS))
        sock.setsockopt(zmq.HEARTBEAT_IVL, lost_after // _WORDS)  # at least 1: 0 is none
        sock.setsockopt(zmq.HEARTBEAT_TIMEOUT, lost_after)
        sock.setsockopt(zmq.TCP_MAXRT, lost_after)  # ZMQ asks nothing while half a message waits
        return sock

    def _check_not_ended(self) -> None:
        """RuntimeError once the bus has run: its clients hold the Inbox it has closed."""
        if self._ended.is_set():
            raise RuntimeError("a bus runs once: make a new one")

    @property
    def _open_socket(self) -> zmq.asyncio.Socket:
        """The bus's socket, once it is open."""
        if self._socket is None:
            raise RuntimeError("bus not started")
        return self._socket

    async def _guarded(self, work: Awaitable[Any]) -> None:
        """Await ``work`` on one message; its failure is logged and does not end the bus."""
        try:
            await work
        except Exception as e:
            self._lg.warning("bus message failed", extra={"exception": e})

    async def _read_notes(self) -> None:
        """Handle what clients publish, and whom the hub has the bus forget."""
        async for note in self._notes:
            await self._guarded(self._take(note))
            await asyncio.sleep(0)  # nor does the Chan yield while notes wait

    async def _take(self, note: Publication | Holder) -> None:
        """Handle one of them."""
        if isinstance(note, Publication):
            await self._publish(note)
        # `is`, as two runs of an agent in another program are equal: both are that program's id
        elif self._agents.get(note.name) is note.agent:
            removed = f"agent {note.name} was removed from the bus"
            await self._drop(note.name, removed)
            if isinstance(note.agent, bytes):  # its program does not know
                notice = ShutdownNotice(reason=removed, grace_period_secs=0.0).to_envelope()
                notice.target = note.name
                if not await self._sent(note.agent, notice):
                    self._lg.warning(
                        "agent off the bus, but its program is not connected to be told",
                        extra={"agent": note.name},
                    )

    # -------------------------------------------------------------------------
    # Requests
    # -------------------------------------------------------------------------

    def _start(self, asked: _Asked, work: Callable[[_Asked], Awaitable[None]]) -> None:
        """Work on a call beside the others, until it is done or :meth:`_fail` ends it."""

        def done(task: asyncio.Task[None]) -> None:
            if not task.cancelled():  # else finalize() answers the call, unless _fail() has
                self._done_with(asked)

        self._asked.setdefault(asked.call.to, set()).add(asked)
        asked.task = self._tasks.create_task(self._worked_on(asked, work))
        asked.task.add_done_callback(done)

    async def _worked_on(self, asked: _Asked, work: Callable[[_Asked], Awaitable[None]]) -> None:
        """Work on a call; one that cannot be passed on fails."""
        to = asked.call.to
        try:
            await work(asked)
        except StoppedError:  # nobody waits for it any more
            pass
        except Exception as e:
            self._lg.warning("request not passed on", extra={"to": to, "exception": e})
            failure = asked.call.failure(f"request to {to} failed: {e}")
            await self._guarded(self._reach(asked, failure))

    async def _pass_on(self, asked: _Asked) -> None:
        """Have the agent a call is for answer it."""
        backoff: Backoff | None = None
        while (busy := await self._passed_on(asked)) is not None:
            if backoff is None:
                backoff = Backoff(self._lg, base=busy.backoff_base, max_delay=busy.backoff_max)
            if await asked.gone.stopped(backoff.next_delay()):
                return

    async def _passed_on(self, asked: _Asked) -> AgentBusy | None:
        """Pass a call and its reply on, but for a busy agent's to a call from here: returns that."""
        from_here = asked.peer is None
        async with contextlib.aclosing(self._chunks(asked)) as chunks:
            async for chunk in chunks:
                if from_here and isinstance(chunk, AgentBusy):
                    return chunk
                if not (from_here and isinstance(chunk, RequestReceived)):
                    await self._reach(asked, chunk)
        return None

    async def _reach(self, asked: _Asked, chunk: Response) -> None:
        """Send a caller a chunk, again later while its program is not connected.

        After ``lost_after`` seconds its caller is taken for gone.
        """
        now = asyncio.get_running_loop().time
        lost_at = now() + asked.lost_after
        backoff = Backoff(self._lg, max_delay=asked.lost_after / _WORDS)
        if final := is_final(chunk):
            asked.last = chunk
        while not await asked.reply(chunk, final):
            left = lost_at - now()
            # The hub answers its own in turn: the others would wait, too
            if asked.call.to == HUB or left <= 0:
                asked.gone.set()
            if await asked.gone.stopped(min(backoff.next_delay(), left)):
                return

    def _chunks(self, asked: _Asked) -> AsyncGenerator[Response]:
        """The reply to a call, from the agent it is for or the program that knows it."""
        where = self._agents.get(asked.call.to)
        if isinstance(where, Join):
            return _from_agent(where, asked)
        if where is None and asked.peer is None:
            where = self._upstream
        return self._from_program(where, asked)

    async def _from_program(self, peer: bytes | None, asked: _Asked) -> AsyncGenerator[Response]:
        """The reply from another program, a failure if there is none, or it is not connected."""
        call, asked_with = asked.call, uuid4().hex  # the request's own id may be sent twice
        request, final = _envelope(call, call.request, asked_with), False
        request.lost_after = asked.lost_after  # the caller's, also if the hub only passes it on
        replies = self._replies[asked_with] = Chan(None)
        limit = math.inf if isinstance(call, Join) else asked.lost_after  # who joins sets its own
        try:
            if peer is None or not await self._sent(peer, request):
                final = True
                yield call.failure(f"agent {call.to} is not on the bus")
            while not final:
                chunk = await replies.arecv(limit, stop=asked.gone)
                chunk.id, final = call.request.id, is_final(chunk)
                yield chunk
        except TimeoutError:
            error = f"no word on it for {limit:g} s: its program, or the hub, is gone"
            failure = call.failure(f"agent {call.to} did not answer: {error}")
            failure.timed_out = True
            yield failure
        finally:
            del self._replies[asked_with]
            if peer is not None and not final and call.to != HUB:  # the hub answers at once
                abandoned = RequestAbandoned(id=asked_with)
                await self._guarded(self._sent(peer, _envelope(call, abandoned, asked_with)))

    async def _answer(self, key: Hashable, response: Response, final: bool) -> bool:
        """Send a client a chunk of its reply; one that reads slowly is waited for."""
        await self._inbox.areply(key, response, final=final, timeout=None)
        return True  # one that has left does not miss it

    async def _fail(self, name: str, error: str) -> None:
        """End each call to agent ``name`` with a failure, or with its last chunk if it has one.

        While the bus runs, one that has it is left alone: that chunk is on its way.
        """
        for asked in list(self._asked.get(name, ())):
            if asked.last is not None and not self._ended.is_set():
                continue
            self._done_with(asked)
            if asked.task is not None:
                asked.task.cancel()
            await self._guarded(self._end(asked, asked.last or asked.call.failure(error)))

    async def _end(self, asked: _Asked, last: Response) -> None:
        """Send a caller its last chunk; if its program is not connected, go on beside the others.

        Once the bus has ended, there is one attempt only.
        """
        if not await asked.reply(last, True) and not self._ended.is_set():
            self._start(asked, partial(self._reach, chunk=last))

    def _done_with(self, asked: _Asked) -> None:
        """Keep a call no longer; nothing if :meth:`_fail` has ended it."""
        to = asked.call.to
        if (calls := self._asked.get(to)) is not None:
            calls.discard(asked)
            if not calls:
                del self._asked[to]

    # -------------------------------------------------------------------------
    # Agents
    # -------------------------------------------------------------------------

    async def _seat(self, asked: _Asked) -> None:
        """Have an agent of this program on the bus until it leaves, unless the hub refuses it."""
        join = cast(Join, asked.call)
        answer: Response | None = None
        try:
            answer = await self._registered(asked, join)
            await asked.reply(answer, not answer.success)
            if answer.success:
                await asked.gone.stopped()
        finally:
            try:
                await self._unseat(asked, join, unanswered=answer is None)
            finally:
                join.notices.close()

    async def _registered(self, asked: _Asked, join: Join) -> Response:
        """The hub's answer to a Join; the agent is on the bus then, unless refused."""
        name = join.source
        self._joining[name] += 1
        try:
            [answer] = [chunk async for chunk in self._chunks(asked)]
            if answer.success:
                await self._put(name, join)
            return answer
        finally:
            self._joining[name] -= 1
            if not self._joining[name]:
                del self._joining[name]

    async def _unseat(self, asked: _Asked, join: Join, unanswered: bool) -> None:
        """Take an agent off the bus: it has left, or the bus is stopping."""
        name = join.source
        if held := self._agents.get(name) is join:
            del self._agents[name]
            if asked.gone.is_set():  # else finalize() fails the calls to it
                await self._fail(name, f"agent {name} has left the bus")
        # The hub knows the agents here by name only: it is not told while another has, or may
        # soon have, this one. Nor once the bus has forgotten the agent: the name is not its own.
        if (held or unanswered) and name not in self._agents and name not in self._joining:
            await self._guarded(self._unregister(name))

    @abstractmethod
    async def _unregister(self, name: str) -> None:
        """Tell the hub that an agent of this program has left.

        Waits until it knows, but no longer than ``lost_after`` seconds, or until the bus ends.
        """

    async def _put(self, name: str, agent: Join | bytes) -> None:
        """Keep where the agent that has registered is."""
        await self._drop(name, f"agent {name} has registered anew")
        self._agents[name] = agent

    async def _drop(self, name: str, error: str) -> None:
        """Forget an agent, have it know if it is here, and fail the calls it leaves."""
        agent = self._agents.pop(name, None)
        if isinstance(agent, Join):
            agent.notices.close()
        if agent is not None:
            await self._fail(name, error)

    @abstractmethod
    async def _publish(self, publication: Publication) -> None:
        """Send on what an agent here, or the hub, published."""

    def _dispatch(self, topic: str, message: Message) -> None:
        """Call the topic's handlers."""
        for handler in self._handlers.get(topic) or self._handlers.get("") or ():
            handler(message)

    # -------------------------------------------------------------------------
    # Between programs
    # -------------------------------------------------------------------------

    async def _send(self, peer: bytes, envelope: Envelope) -> None:
        """Send to another program, without waiting; ZMQError if it is not connected."""
        frames = [b"", envelope.to_bytes()]
        frames = [peer, *frames] if peer else frames
        await self._open_socket.send_multipart(frames, zmq.NOBLOCK)

    async def _sent(self, peer: bytes, envelope: Envelope) -> bool:
        """Send to another program; False if it is not connected."""
        try:
            await self._send(peer, envelope)
        except zmq.ZMQError as e:
            if e.errno != zmq.EHOSTUNREACH:
                raise
            return False  # its agents stay known: it may connect again
        return True

    async def _read_socket(self) -> None:
        """Handle every message from another program."""
        while True:
            await self._guarded(self._from_peer(await self._open_socket.recv_multipart()))
            await asyncio.sleep(0)  # receiving does not yield while messages wait

    async def _from_peer(self, frames: list[bytes]) -> None:
        """Take what another program publishes, asks, replies or gives up, or its notice."""
        envelope = Envelope.from_bytes(frames[-1])
        if envelope.topic is not None:
            self._dispatch(envelope.topic, envelope.unwrap(MESSAGE_REGISTRY))
            return
        try:
            message = envelope.unwrap(MESSAGE_REGISTRY)
        except ValueError as e:  # not a type of the bus's own, or its fields are another version's
            await self._refuse(frames[0], envelope, str(e))
            return
        if isinstance(message, Request):
            await self._asked_by(frames[0], envelope, message)
        elif isinstance(message, Response):
            if not self._replied(message) and isinstance(message, RequestReceived):
                await self._disown(frames[0], envelope.source, message.id)
        elif isinstance(message, RequestAbandoned):
            self._abandoned(frames[0], envelope.target or HUB, message.id)
        elif isinstance(message, ShutdownNotice) and frames[0] == self._upstream:
            name = envelope.target or HUB  # an agent here, which the hub has dropped
            self._notify(self._agents.get(name), message)
            await self._drop(name, message.reason)

    @staticmethod
    def _notify(agent: Join | bytes | None, message: Message) -> None:
        """Post a notice of the hub to an agent, if it is here."""
        if isinstance(agent, Join):
            with contextlib.suppress(ChanClosedError):  # it is leaving
                agent.notices.post(message)

    async def _asked_by(self, peer: bytes, envelope: Envelope, request: Request) -> None:
        """Answer another program's request."""

        async def reply(response: Response, final: bool) -> bool:
            chunk = response.to_envelope()
            chunk.source = call.to
            chunk.payload["id"] = request.id  # what it is known by there, whatever the agent set
            return await self._sent(peer, chunk)

        call = Call(envelope.source or "", envelope.target or HUB, request)
        lost_after = envelope.lost_after or self._lost_after
        asked = _Asked(call, peer, reply, StopSignal(), lost_after)
        if call.to == HUB:  # in turn: an agent may register and leave again
            await self._worked_on(asked, self._pass_on)
        else:
            self._start(asked, self._pass_on)

    def _abandoned(self, peer: bytes, to: str, request_id: str) -> None:
        """End the work on another program's request to agent ``to``: its caller has left."""
        for asked in self._asked.get(to, ()):
            if asked.peer == peer and asked.call.request.id == request_id:
                asked.gone.set()
                return

    def _replied(self, response: Response) -> bool:
        """Give a call sent to another program its reply; False if it waits no more."""
        replies = self._replies.get(response.id)
        if replies is None:
            return False
        replies.post(response)
        return True

    async def _disown(self, peer: bytes, agent: str | None, request_id: str) -> None:
        """Have ``agent`` of another program drop a request that nobody here waits for.

        That program has not heard so: the hub is another one by now, or was not connected.
        """
        envelope = RequestAbandoned(id=request_id).to_envelope()
        envelope.target = agent
        await self._sent(peer, envelope)

    async def _refuse(self, peer: bytes, envelope: Envelope, error: str) -> None:
        """Fail the call that a message which cannot be read is for."""
        failure = Response(id=str(envelope.payload.get("id")), success=False, error=error)
        # Version 1 also has requests to the hub without a target
        is_request = envelope.target is not None or envelope.msg_type.endswith("_request")
        if not is_request:  # a reply: the call was sent from here
            self._replied(failure)
        else:
            await self._send(peer, failure.to_envelope())


def _envelope(call: Call, message: Message, asked_with: str) -> Envelope:
    """A message of a call to another program, which knows the call by the id ``asked_with``."""
    envelope = message.to_envelope()
    envelope.source, envelope.target = call.source, call.to
    envelope.payload["id"] = asked_with
    return envelope


def _published(publication: Publication) -> Envelope:
    """What is published, for another program."""
    envelope = publication.message.to_envelope()
    envelope.source, envelope.topic = publication.source, publication.topic
    return envelope


async def _from_agent(agent: Join, asked: _Asked) -> AsyncGenerator[Response]:
    """The reply of an agent of this program, a failure if it cannot be asked, or is busy.

    It says that the request is here once the agent has accepted it, and whenever its caller would
    otherwise hear nothing for so long as to give it up.
    """
    call, reply, final = asked.call, new_reply(), False
    interval = asked.lost_after / _WORDS
    ask = partial(ask_once, agent.mailbox)
    asking = asyncio.create_task(deliver(call.to, ask, call.request, reply))
    try:
        while not final:
            try:
                chunk = await reply.arecv(interval, stop=asked.gone)
            except TimeoutError:
                chunk = RequestReceived(id=call.request.id)
            final = is_final(chunk)
            yield chunk
    finally:
        reply.close()  # its reader has left: the agent does not wait to send more
        asking.cancel()
        await asyncio.wait([asking])


# =============================================================================
# The hub's side
# =============================================================================


class ZMQCoordinatorBus(_Bus):
    """The bus of the hub's program: ``bind()`` it, then spawn it on a ``Services``, once."""

    name = "hub-bus"

    def __init__(self, lg: Logger, config: CoordinatorBusConfig | None = None) -> None:
        self._config = config or CoordinatorBusConfig()
        super().__init__(lg, self._config.lost_after)
        self._hub = self.client(HUB)
        self._request_handler: RequestHandler | None = None

    def bind(self) -> None:
        """Bind the port other programs connect to.

        Raises:
            RuntimeError: The bus has run already.
            zmq.ZMQError: The port is in use.
        """
        self._check_not_ended()
        cfg = self._config
        sock = self._new_socket(zmq.ROUTER)
        try:
            sock.setsockopt(zmq.ROUTER_MANDATORY, 1)  # an agent's lost program is an error
            sock.setsockopt(zmq.ROUTER_HANDOVER, 1)  # one that connects again may still seem open
            sock.bind(f"tcp://{cfg.bind_host}:{cfg.router_port}")
        except zmq.ZMQError:
            sock.context.destroy(linger=0)
            raise
        self._socket = sock

    def unbind(self) -> None:
        """Give the port back if the bus has not run and never will; its end does so otherwise."""
        if self._socket is not None:
            self._socket.context.destroy(linger=0)
            self._socket = None

    async def setup(self) -> None:  # type: ignore[override]  # a coroutine, as AsyncService's
        """Check that the port is bound."""
        self._check_not_ended()
        if self._socket is None:
            raise RuntimeError("the hub's bus has no port: call bind() before its start")

    def on_request(self, handler: RequestHandler) -> None:
        """Have ``handler`` answer the requests agents send to the hub."""
        self._request_handler = handler

    def holder(self, name: str) -> Holder:
        """Who holds ``name`` now, to give to :meth:`forget`."""
        return Holder(name, self._agents.get(name))

    def forget(self, holder: Holder) -> None:
        """Drop an agent, wherever it is: requests to it fail, also those it has not answered.

        For an agent that has ended, or is taken for dead, without
        unregistering; its name is free again. If another holds the name
        by now, that one stays. An agent of another program gets a
        shutdown notice, if that is connected.
        """
        with contextlib.suppress(ChanClosedError):  # stopped: it knows no agent any more
            self._notes.post(holder)

    def broadcast(self, message: Message) -> None:
        """Send ``message`` to every agent of the other programs."""
        self.publish(BROADCAST, message)

    def publish(self, topic: str, message: Message) -> None:
        """Publish ``message`` on ``topic`` to the other programs with an agent on the bus."""
        self._hub.publish(topic, message)

    def _chunks(self, asked: _Asked) -> AsyncGenerator[Response]:
        """As the base; a request to the hub is answered by its handler."""
        return super()._chunks(asked) if asked.call.to != HUB else self._from_hub(asked)

    async def _from_hub(self, asked: _Asked) -> AsyncGenerator[Response]:
        """The handler's response, unless the caller may not have the name it asks for."""
        call, request, peer = asked.call, asked.call.request, asked.peer
        if isinstance(request, UnregisterRequest) and self._agents.get(request.agent_id) != peer:
            yield call.failure(f"agent {request.agent_id} was not registered by its sender")
        elif isinstance(request, RegisterRequest) and await self._taken(request.agent_id, peer):
            yield call.failure(f"agent name {request.agent_id} is taken")
        elif self._request_handler is None:
            yield call.failure("the hub takes no requests")
        else:
            response = self._request_handler(request, peer)
            if response.success and peer is not None:
                await self._note_membership(peer, request)
            yield response

    async def _note_membership(self, peer: bytes, request: Request) -> None:
        """Keep that an agent of another program has registered, or drop it as it unregisters."""
        if isinstance(request, UnregisterRequest):
            await self._drop(request.agent_id, f"agent {request.agent_id} has left the bus")
        elif isinstance(request, RegisterRequest):
            await self._put(request.agent_id, peer)

    async def _unregister(self, name: str) -> None:
        """Tell the handler."""
        if self._request_handler is not None:
            self._request_handler(UnregisterRequest(agent_id=name), None)

    async def _taken(self, name: str, peer: bytes | None) -> bool:
        """True if ``name`` is the hub's, or that of an agent which is not the caller's own."""
        if name == HUB:
            return True
        agent = self._agents.get(name)
        if agent is None or agent == peer:
            return False
        if isinstance(agent, Join):
            return peer is not None  # of two here, the newer is the agent's next run
        return await self._sent(agent, Response(id="").to_envelope())  # to no call: it is dropped

    async def _publish(self, publication: Publication) -> None:
        """The hub's goes to the other programs with an agent on the bus, an agent's to the hub."""
        if publication.source != HUB:
            self._dispatch(publication.topic, publication.message)
            return
        envelope = _published(publication)
        for program in {agent for agent in self._agents.values() if isinstance(agent, bytes)}:
            await self._sent(program, envelope)


# =============================================================================
# Outside the hub
# =============================================================================


class ZMQWorkerBus(_Bus):
    """The bus of a program outside the hub, one for all its agents.

    Spawn it on a ``Services``, once.
    """

    name = "bus"
    _upstream = b""  # a DEALER's one peer: the hub

    def __init__(self, lg: Logger, config: WorkerBusConfig | None = None) -> None:
        self._config = config or WorkerBusConfig()
        super().__init__(lg, self._config.lost_after)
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
        self._check_not_ended()
        try:
            self._socket = self._new_socket(zmq.DEALER)  # messages pile up while the hub is away
            self._socket.setsockopt_string(zmq.IDENTITY, uuid4().hex)  # the same after a reconnect
            self._socket.connect(self._config.router_addr)
        except zmq.ZMQError:  # not an address, or the program has too many files open
            await self.finalize()  # the runtime calls it only after a setup that succeeded
            raise

    async def _unregister(self, name: str) -> None:
        """Send it to the hub; without an answer, the message may still reach it."""

        async def check(response: Response, final: bool) -> bool:
            """Log a failure: there is no caller to reply to."""
            if not response.success:
                extra = {"agent": name, "error": response.error}
                self._lg.warning("hub has not confirmed that an agent left", extra=extra)
            return True

        call = Call(name, HUB, UnregisterRequest(agent_id=name))
        with contextlib.suppress(StoppedError):
            await self._pass_on(_Asked(call, None, check, self._ended, self._lost_after))

    async def _publish(self, publication: Publication) -> None:
        """An agent's goes to the hub."""
        await self._send(self._upstream, _published(publication))

    def _tell_agents(self, message: Message) -> None:
        """Post a broadcast of the hub to every agent here."""
        for agent in self._agents.values():
            self._notify(agent, message)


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
    known = {k: v for k, v in data.items() if k in fields}
    known.setdefault("coordinator_host", urllib.parse.urlsplit(url).hostname)
    if "lost_after" in known and known["lost_after"] is None:
        known["lost_after"] = math.inf  # JSON has no infinity
    try:
        return WorkerBusConfig(**known)
    except (TypeError, ValueError) as e:
        raise ConnectionError(f"invalid bus config from {url}: {e}") from e
