# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Bus protocol: envelope, base message types, and messages.

All bus communication uses envelope-wrapped messages for versioning and routing.
Messages are Pydantic models serialized to JSON for transport.

Serialization flow:
    Message -> to_envelope() -> Envelope -> model_dump_json() -> bytes
    bytes -> Envelope.model_validate_json() -> unwrap(REGISTRY) -> Message
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


#: The protocol's version, raised with each change that a program without it cannot follow.
VERSION = 2


# =============================================================================
# Message tiers (FIX-style session/application separation)
# =============================================================================


class MessageTier(StrEnum):
    """Classification tier for bus messages.

    Inspired by FIX protocol session/application separation:
    - SYSTEM: infrastructure (heartbeat, registration, shutdown)
    - APPLICATION: business logic (ask, feedback, errors)
    - CUSTOM: agent-defined protocols (collaboration)
    """

    SYSTEM = "system"
    APPLICATION = "application"
    CUSTOM = "custom"


# =============================================================================
# Base message types
# =============================================================================


class Message(BaseModel):
    """Base message type for bus communication."""

    message_type: ClassVar[str] = "base"
    tier: ClassVar[MessageTier] = MessageTier.SYSTEM

    def to_envelope(self) -> Envelope:
        """Wrap this message in an envelope for transport."""
        return Envelope(
            msg_type=self.message_type,
            tier=self.tier.value,
            payload=self.model_dump(mode="json"),
        )


class Request(Message):
    """Request message with unique ID for correlation."""

    message_type: ClassVar[str] = "request"

    id: str = Field(default_factory=lambda: uuid4().hex[:12])


class Response(Message):
    """Response message correlated to a request."""

    message_type: ClassVar[str] = "response"

    id: str
    success: bool = True
    error: str | None = None
    timed_out: bool = False
    """It has failed as the agent, or its program, did not respond in time."""
    not_asked: bool = False
    """It has failed before the agent got the request, which may be sent again."""


# =============================================================================
# Envelope
# =============================================================================


class Envelope(BaseModel):
    """Transport envelope wrapping any message.

    Provides protocol versioning, message type routing, and optional
    source/target for agent-to-agent communication.
    """

    model_config = ConfigDict(ser_json_inf_nan="constants")  # by default, no limit arrives as null

    version: int = Field(default=VERSION, ge=1)
    msg_type: str
    tier: str = "system"
    source: str | None = None
    target: str | None = None
    topic: str | None = None
    """The topic it is published on; None if it is a message of a request or its reply."""
    lost_after: float | None = Field(default=None, gt=0)
    """Of a request: seconds without a word after which its caller takes the agent for gone."""
    payload: dict[str, Any] = Field(default_factory=dict)

    def unwrap(self, registry: dict[str, type[Message]]) -> Message:
        """Deserialize payload into a typed message.

        Args:
            registry: Mapping of message_type -> Message class.

        Returns:
            Deserialized message instance.

        Raises:
            ValueError: If message type is unknown, or the sender's protocol version is another.
        """
        if self.version != VERSION:
            raise ValueError(
                f"sent with version {self.version} of the bus's protocol, not {VERSION}"
            )
        msg_class = registry.get(self.msg_type)
        if msg_class is None:
            raise ValueError(f"unknown message type: {self.msg_type}")
        return msg_class.model_validate(self.payload)

    def to_bytes(self) -> bytes:
        """Serialize envelope to bytes for transport."""
        return self.model_dump_json().encode()

    @classmethod
    def from_bytes(cls, data: bytes) -> Envelope:
        """Deserialize envelope from bytes."""
        return cls.model_validate_json(data)


# =============================================================================
# Messages
# =============================================================================


class AgentStats(BaseModel):
    """Runtime statistics reported by agents in heartbeats."""

    ticks: int = 0
    errors: int = 0
    llm_tokens_used: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


# -- Registration --


class RegisterRequest(Request):
    """Agent requests to join the swarm."""

    message_type: ClassVar[str] = "register_request"

    agent_id: str
    capabilities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    health_url: str | None = None
    http: bool = False
    """The agent can be asked over HTTP, too, if the hub's platform has a web server."""


class RegisterResponse(Response):
    """Hub acknowledges registration."""

    message_type: ClassVar[str] = "register_response"

    agent_id: str
    registered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


# -- Heartbeat --


class HeartbeatRequest(Request):
    """Heartbeat challenge or agent-initiated liveness signal.

    Two usage modes:
    - Hub broadcast: hub publishes with round_id set, agent_id empty.
      Agents respond with HeartbeatResponse.
    - Agent p2p: agent sends via DEALER with agent_id and stats set.
      Hub responds with HeartbeatResponse.
    """

    message_type: ClassVar[str] = "heartbeat_request"

    agent_id: str = ""
    round_id: str = ""
    stats: AgentStats = Field(default_factory=AgentStats)


class HeartbeatResponse(Response):
    """Heartbeat response from agent (broadcast) or hub (p2p).

    When responding to a broadcast, agent sets agent_id, round_id, and stats.
    When hub acknowledges a p2p heartbeat, hub sets agent_id and ack_time.
    """

    message_type: ClassVar[str] = "heartbeat_response"

    agent_id: str = ""
    round_id: str = ""
    stats: AgentStats = Field(default_factory=AgentStats)
    ack_time: datetime = Field(default_factory=lambda: datetime.now(UTC))


# -- Unregister --


class UnregisterRequest(Request):
    """Agent requests to leave the swarm."""

    message_type: ClassVar[str] = "unregister_request"

    agent_id: str


class UnregisterResponse(Response):
    """Hub acknowledges unregistration."""

    message_type: ClassVar[str] = "unregister_response"

    agent_id: str


# -- Error escalation --


class ErrorReport(BaseModel):
    """Structured error report from an agent."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    severity: str = "error"
    source: str = ""
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorRequest(Request):
    """Agent escalates an error to the hub."""

    message_type: ClassVar[str] = "error_request"
    tier: ClassVar[MessageTier] = MessageTier.APPLICATION

    agent_id: str
    error: ErrorReport
    escalation_reason: str = "severity"


class ErrorResponse(Response):
    """Hub acknowledges error receipt."""

    message_type: ClassVar[str] = "error_response"
    tier: ClassVar[MessageTier] = MessageTier.APPLICATION

    acknowledged: bool = True


# -- Agent operations (hub -> agent) --


class AskRequest(Request):
    """Hub asks an agent a question."""

    message_type: ClassVar[str] = "ask_request"
    tier: ClassVar[MessageTier] = MessageTier.APPLICATION

    question: str
    session: str | None = None
    """The session to continue, as an earlier response returned it; ``None`` opens one."""
    kwargs: dict[str, Any] = Field(default_factory=dict)
    """Keyword arguments of the agent's own ``ask``, passed through unread."""
    stream: bool = False
    """Reply with an :class:`AskProgress` per step of the ask before the :class:`AskResponse`."""


class AskProgress(Response):
    """One step of a streamed ask; a chunk of the reply, before its :class:`AskResponse`."""

    message_type: ClassVar[str] = "ask_progress"
    tier: ClassVar[MessageTier] = MessageTier.APPLICATION

    is_final: bool = False
    name: str
    data: dict[str, Any] = Field(default_factory=dict)


class AskResponse(Response):
    """Agent responds to a question."""

    message_type: ClassVar[str] = "ask_response"
    tier: ClassVar[MessageTier] = MessageTier.APPLICATION

    response: str = ""
    session: str = ""
    """The session the question ran in; pass it back to continue."""


class FeedbackRequest(Request):
    """Hub sends feedback to an agent."""

    message_type: ClassVar[str] = "feedback_request"
    tier: ClassVar[MessageTier] = MessageTier.APPLICATION

    message: str


class FeedbackResponse(Response):
    """Agent acknowledges feedback."""

    message_type: ClassVar[str] = "feedback_response"
    tier: ClassVar[MessageTier] = MessageTier.APPLICATION


class HTTPRequest(Request):
    """An HTTP request to a route of the agent's own."""

    message_type: ClassVar[str] = "http_request"
    tier: ClassVar[MessageTier] = MessageTier.APPLICATION

    method: str
    path: str
    """What follows ``/agents/{name}``, from the slash on."""
    query: dict[str, str] = Field(default_factory=dict)
    """The query's parameters; one that is repeated has its last value."""
    body: Any = None
    """The JSON value sent; None if there is none."""


class HTTPResponse(Response):
    """What the agent answers to an :class:`HTTPRequest`, also if ``status`` is an error's."""

    message_type: ClassVar[str] = "http_response"
    tier: ClassVar[MessageTier] = MessageTier.APPLICATION

    status: int = 200
    body: Any = None
    """A JSON value."""


class ShutdownRequest(Request):
    """Hub tells a specific agent to shut down (p2p via DEALER)."""

    message_type: ClassVar[str] = "shutdown_request"
    tier: ClassVar[MessageTier] = MessageTier.SYSTEM


class ShutdownResponse(Response):
    """Agent acknowledges shutdown."""

    message_type: ClassVar[str] = "shutdown_response"
    tier: ClassVar[MessageTier] = MessageTier.SYSTEM


class ShutdownNotice(Message):
    """Hub broadcasts impending shutdown to all agents, or tells one that it is off the bus.

    System-tier — not a request, no response expected. After a
    broadcast, agents should clean up within the grace period before
    the hub tears down the bus.
    """

    message_type: ClassVar[str] = "shutdown_notice"

    reason: str = ""
    grace_period_secs: float = 5.0


# -- Swarm membership notices --


class AgentJoined(Message):
    """An agent has joined the swarm; the hub tells other programs, expecting no response."""

    message_type: ClassVar[str] = "agent_joined"

    agent_id: str
    agent_type: str = "external"
    capabilities: list[str] = Field(default_factory=list)


class AgentLeft(Message):
    """An agent has left the swarm; the hub tells other programs, expecting no response."""

    message_type: ClassVar[str] = "agent_left"

    agent_id: str
    # voluntary: an agent of another program has unregistered itself
    # dead: such an agent's heartbeats have stopped
    # shutdown: the hub has stopped the agent, or a run of the hub's own agent has ended; if that
    #   one is restarted, an AgentJoined follows
    reason: str = "voluntary"


# -- Requests between programs --


class RequestReceived(Response):
    """The agent's program has the request; it goes on to say so until the agent answers.

    The agent may still turn it down as busy. Who hears nothing for ``lost_after`` seconds takes
    that program for gone, and gives the request up.
    """

    message_type: ClassVar[str] = "request_received"

    is_final: bool = False


class AgentBusy(Response):
    """The agent's mailbox is full; the request may be sent again later, as its config says."""

    message_type: ClassVar[str] = "agent_busy"

    success: bool = False
    backoff_base: float
    backoff_max: float


class RequestAbandoned(Message):
    """Nobody waits for the answer to request ``id`` any more; the other program sends none."""

    message_type: ClassVar[str] = "request_abandoned"

    id: str


# =============================================================================
# Message registry
# =============================================================================


MESSAGE_REGISTRY: dict[str, type[Message]] = {
    "response": Response,
    "register_request": RegisterRequest,
    "register_response": RegisterResponse,
    "heartbeat_request": HeartbeatRequest,
    "heartbeat_response": HeartbeatResponse,
    "unregister_request": UnregisterRequest,
    "unregister_response": UnregisterResponse,
    "error_request": ErrorRequest,
    "error_response": ErrorResponse,
    "ask_request": AskRequest,
    "ask_progress": AskProgress,
    "ask_response": AskResponse,
    "feedback_request": FeedbackRequest,
    "feedback_response": FeedbackResponse,
    "http_request": HTTPRequest,
    "http_response": HTTPResponse,
    "shutdown_request": ShutdownRequest,
    "shutdown_response": ShutdownResponse,
    "shutdown_notice": ShutdownNotice,
    "agent_joined": AgentJoined,
    "agent_left": AgentLeft,
    "request_received": RequestReceived,
    "agent_busy": AgentBusy,
    "request_abandoned": RequestAbandoned,
}
