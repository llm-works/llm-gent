# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The default agent's own HTTP routes."""

from __future__ import annotations

import uuid
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from ...core.llm.caller import Caller
from ...core.traits.builtin.directive import DirectiveTrait
from ...core.traits.builtin.http import HTTPBinding, HTTPCall, HTTPError
from ...core.traits.builtin.memory import MemoryBinding, MemoryTrait


if TYPE_CHECKING:
    from .agent import Agent  # it has these routes


#: How many of the last completions can be given feedback on.
_MAX_RESPONSES = 1000


class _Completion(BaseModel):
    """A query, and a system prompt that follows the agent's directive."""

    query: str
    system_prompt: str | None = None


class _Fact(BaseModel):
    """A fact to remember."""

    fact: str
    category: str = "general"


class _FactId(BaseModel):
    """Which fact to forget."""

    fact_id: int


class _Search(BaseModel):
    """What to recall: the facts like ``query``, the most similar first."""

    query: str
    top_k: int = Field(default=5, ge=1)
    min_similarity: float = 0.5
    categories: list[str] | None = None


class _Feedback(BaseModel):
    """What a completion was worth, and what it should have been."""

    response_id: str
    signal: Literal["positive", "negative"]
    correction: str | None = None


class _Insights(BaseModel):
    """How many results to tell."""

    limit: int = Field(default=10, ge=1)


class Routes:
    """One model call as the agent, feedback on it, the agent's memory, and its recent results."""

    def __init__(self, agent: Agent, caller: Caller) -> None:
        """The routes of ``agent``, which has the model called by ``caller``."""
        self._agent = agent
        self._caller = caller
        self._responses: OrderedDict[str, None] = OrderedDict()  # ids, oldest first

    def add_to(self, http: HTTPBinding) -> None:
        """Have the routes served by ``http``."""
        http.route("POST", "/v1/complete", self._complete)
        http.route("POST", "/v1/feedback", self._feedback)
        http.route("POST", "/v1/remember", self._remember)
        http.route("POST", "/v1/recall", self._recall)
        http.route("DELETE", "/v1/facts/{fact_id}", self._forget)
        http.route("GET", "/insights", self._insights)

    def _complete(self, call: HTTPCall) -> dict[str, Any]:
        """Answer a query with one model call, without the agent's tools or a session."""
        asked = call.body_as(_Completion)
        messages = [{"role": "user", "content": asked.query}]
        system = self._system_message(asked.system_prompt)
        if system:
            messages.insert(0, {"role": "system", "content": system})
        result = self._caller.chat(messages=messages)
        return {
            "response_id": self._new_response(),
            "content": result.content,
            "model": result.model,
            "tokens_used": (result.usage or {}).get("total_tokens", 0),
        }

    def _system_message(self, system_prompt: str | None) -> str:
        """The agent's directive, then ``system_prompt``; empty without either."""
        directive = self._agent.get(DirectiveTrait)
        parts = [directive.directive.prompt if directive is not None else "", system_prompt or ""]
        return "\n\n".join(filter(None, parts))

    def _new_response(self) -> str:
        """An id for a completion, to give feedback on it by; the oldest is forgotten."""
        response_id = str(uuid.uuid4())
        self._responses[response_id] = None
        if len(self._responses) > _MAX_RESPONSES:
            self._responses.popitem(last=False)
        return response_id

    def _feedback(self, call: HTTPCall) -> dict[str, Any]:
        """Keep in memory what a completion was worth."""
        given = call.body_as(_Feedback)
        if given.response_id not in self._responses:
            raise HTTPError(404, f"Unknown response_id: {given.response_id}")
        context = given.model_dump(include={"response_id", "correction"}, exclude_none=True)
        content = given.correction or ""
        self._memory().record_feedback(content=content, signal=given.signal, context=context)
        return {"success": True}

    def _remember(self, call: HTTPCall) -> dict[str, Any]:
        """Keep a fact in memory."""
        given = call.body_as(_Fact)
        return {"fact_id": self._memory().remember(fact=given.fact, category=given.category)}

    def _forget(self, call: HTTPCall) -> dict[str, Any]:
        """Take a fact out of memory, if it is there."""
        self._memory().forget(fact_id=call.args_as(_FactId).fact_id)
        return {"success": True}

    def _recall(self, call: HTTPCall) -> dict[str, Any]:
        """The facts in memory that are like a query."""
        asked = call.body_as(_Search)
        memory = self._memory()
        if not memory.has_embedder:
            raise HTTPError(400, "the agent's memory has no embedder to search it with")
        return {
            "facts": [
                {
                    "fact_id": found.entity.id,
                    "content": found.entity.content,
                    "category": found.entity.category,
                    "similarity": found.score,
                }
                for found in memory.recall(**asked.model_dump())
            ]
        }

    def _memory(self) -> MemoryBinding:
        """The agent's memory; HTTPError if it has none."""
        memory = self._agent.get(MemoryTrait)
        if memory is None:
            raise HTTPError(400, "the agent has no memory")
        return memory

    def _insights(self, call: HTTPCall) -> dict[str, Any]:
        """The results of the agent's last cycles and asks, newest last."""
        results = self._agent.get_recent_results(call.args_as(_Insights).limit)
        fields = ("success", "content", "iterations")
        return {"insights": [{f: getattr(result, f) for f in fields} for result in results]}
