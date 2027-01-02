# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""HTTP trait: an agent that has it can be asked over HTTP, and has routes of its own there."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

from appinfra.log import Logger
from appinfra.runtime import StoppedError
from pydantic import BaseModel, ValidationError
from pydantic_core import from_json, to_json

from ....bus.protocol import HTTPRequest, HTTPResponse
from ...errors import AgentError


if TYPE_CHECKING:
    from ...agent import Agent


ModelT = TypeVar("ModelT", bound=BaseModel)

METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")
"""What an agent's own route can be for."""

PLATFORM_ROUTES = frozenset(
    ("POST", path) for path in ("/start", "/stop", "/ask", "/ask/stream", "/feedback")
)
"""The routes below ``/agents/{name}`` that are the same for every agent."""


class HTTPTrait:
    """Has an agent answer over HTTP, under ``/agents/{name}`` at the address of its hub's platform.

    A :class:`ScopedTrait`, on every platform: an agent holds its own :class:`HTTPBinding`. Only an
    agent with it can be asked there, and given feedback; any can be listed, and stopped. The hub
    looks for it as the agent starts under it. It does nothing where that platform has no web
    server.

    Example:
        agent.use(HTTPTrait)
        agent.require(HTTPTrait).route("GET", "/notes/{day}", lambda call: notes[call.args["day"]])
    """

    trait_name = "http"

    def bind(self, agent: Agent) -> HTTPBinding:
        """``agent``'s routes: those it defines, if it is a :class:`DefinesRoutes`."""
        http = HTTPBinding(agent.lg)
        if isinstance(agent, DefinesRoutes):
            agent.define_routes(http)
        return http

    def on_start(self) -> None:
        """Nothing to start: the web server is a service of the hub's platform."""

    def on_stop(self) -> None:
        """Nothing to stop: the web server is a service of the hub's platform."""


@runtime_checkable
class DefinesRoutes(Protocol):
    """An agent whose class has HTTP routes."""

    def define_routes(self, http: HTTPBinding) -> None:
        """Add the routes to ``http``: called once, as the agent is given the :class:`HTTPTrait`."""
        ...


class HTTPError(AgentError):
    """Raised by a route, to answer with ``status``, an error's, and ``detail``, a JSON value."""

    def __init__(self, status: int, detail: Any) -> None:
        """ValueError if ``status`` is none of an error."""
        if not 400 <= status <= 599:
            raise ValueError(f"the status of an error is from 400 to 599, not {status}")
        super().__init__(status, detail)
        self.status = status
        self.detail = _json(detail)


@dataclass(frozen=True)
class HTTPCall:
    """What a route is called with.

    ``args`` are the parameters of its path and of the query, by name; the path's win. ``body`` is
    the JSON value sent, or None.
    """

    args: dict[str, str]
    body: Any

    def args_as(self, model: type[ModelT]) -> ModelT:
        """The ``args`` as a ``model``; HTTPError, with status 422, if they are none."""
        return _parsed(model, self.args)

    def body_as(self, model: type[ModelT]) -> ModelT:
        """The ``body`` as a ``model``; HTTPError, with status 422, if it is none."""
        return _parsed(model, self.body)


class HTTPBinding:
    """An agent's own HTTP routes, next to the :data:`PLATFORM_ROUTES`."""

    def __init__(self, lg: Logger) -> None:
        """No routes yet."""
        self._lg = lg
        self._routes: dict[tuple[str, str], _Route] = {}  # by method and path

    def on_start(self) -> None:
        """Nothing to start: what serves the agent's mailbox calls the routes."""

    def on_stop(self) -> None:
        """Nothing to stop: what serves the agent's mailbox calls the routes."""

    def route(self, method: str, path: str, answer: Callable[[HTTPCall], Any]) -> None:
        """Have ``answer`` called for each ``method`` request to ``path``; its result is sent as JSON.

        ``{name}`` in the path stands for a part of it, without a slash. Of two routes that match,
        the first is called; one for the same method and path as an earlier one replaces that. Like
        an ask, a call takes its turn with what else the agent does, on a thread.

        Raises:
            ValueError: No such method or path can be had, or it is one of the platform's routes.
        """
        if method not in METHODS:
            raise ValueError(f"a route's method is one of {', '.join(METHODS)}, not {method!r}")
        if (method, path) in PLATFORM_ROUTES:
            raise ValueError(
                f"{method} {path} is the same for every agent: the platform answers it"
            )
        self._routes[method, path] = _Route(_pattern(path), answer)

    def answer(self, request: HTTPRequest) -> HTTPResponse:
        """What the route for ``request`` answers; status 404 without one, and 500 if it fails.

        Raises:
            StoppedError: The task this is called in was stopped meanwhile.
        """
        try:
            return HTTPResponse(id=request.id, body=_json(self._call(request)))
        except StoppedError:
            raise
        except HTTPError as e:
            error = e
        except Exception as e:
            extra = {"method": request.method, "path": request.path, "exception": e}
            self._lg.warning("http route failed", extra=extra)
            error = HTTPError(
                500, "the agent has failed to answer"
            )  # no more than that: see its log
        return HTTPResponse(id=request.id, status=error.status, body={"detail": error.detail})

    def _call(self, request: HTTPRequest) -> Any:
        """Call the route for ``request``; HTTPError if there is none."""
        for (method, _), route in list(self._routes.items()):
            found = route.pattern.fullmatch(request.path) if method == request.method else None
            if found is not None:
                return route.answer(HTTPCall(request.query | found.groupdict(), request.body))
        raise HTTPError(404, f"the agent has no route {request.method} {request.path}")


@dataclass(frozen=True)
class _Route:
    """What is called for the paths that ``pattern`` matches."""

    pattern: re.Pattern[str]
    answer: Callable[[HTTPCall], Any]


def _pattern(path: str) -> re.Pattern[str]:
    """What matches ``path``, with a group for each ``{name}`` in it; ValueError if nothing does."""
    if not path.startswith("/"):
        raise ValueError(f"a route's path starts with a slash, unlike {path!r}")
    parts = re.split(r"\{(\w+)\}", path)  # text, name, text, name, ..., text
    groups = (f"(?P<{p}>[^/]+)" if i % 2 else re.escape(p) for i, p in enumerate(parts))
    try:
        return re.compile("".join(groups))
    except re.error as e:  # a name twice, or one that starts with a digit
        raise ValueError(f"a route's path cannot be {path!r}: {e}") from e


def _json(value: Any) -> Any:
    """``value`` as JSON has it, which has no NaN: it is null there."""
    # Not to_jsonable_python: it leaves a NaN that is in a model
    return from_json(to_json(value, inf_nan_mode="null"))


def _parsed(model: type[ModelT], value: Any) -> ModelT:
    """``value`` as a ``model``; HTTPError, with what is wrong, if it is none."""
    try:
        return model.model_validate(value)
    except ValidationError as e:
        raise HTTPError(422, e.errors(include_url=False, include_context=False)) from None
