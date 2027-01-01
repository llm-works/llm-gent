# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The platform's web server as a service, next to the hub that answers its requests."""

from __future__ import annotations

import threading
from collections.abc import Hashable
from contextlib import closing
from typing import Any

from appinfra.app.fastapi import ApiConfig, IPCConfig, Lazy, ServerBuilder
from appinfra.log import Logger
from appinfra.runtime import FlatTimeout, Inbox, Scope, StoppedError, Target, Task, this_task
from appinfra.service import Service, Services, ServiceTask

from ..hub import Hub, HubConfig
from .dispatch import Dispatcher
from .protocol.base import Response
from .protocol.management import SPARE_PLACES


_SERVER = "web-server"
_STOPPING = "the server is stopping"

# Seconds the web server has to end, once its requests have been answered
_STOP_SECS = 5.0


class WebService(Service):
    """A web server whose requests ``hub`` answers, each in a task of its own.

    The web server runs in a process of its own, or several, and is restarted there as ``config``
    says; the service fails once it is down for good. At the service's stop, the requests under way
    have ``stop_timeout`` of ``hub_config`` to finish, while new ones are refused; then the web
    server ends.
    """

    name = "web"
    default_target = Target.LOCAL  # where the hub is
    depends_on = (Hub.name,)

    def __init__(self, lg: Logger, config: ApiConfig, hub: Hub, hub_config: HubConfig) -> None:
        self._lg = lg
        self._config = config
        self._hub_config = hub_config
        self._dispatcher = Dispatcher(hub, config.response_timeout)
        self._lock = threading.Lock()  # no request starts once finalize() waits for the others
        self._ending = False
        self._requests: Scope[Task]  # a task for each, from setup() on, as what follows
        self._services: Services
        self._server: ServiceTask  # its first run
        self._taking: Task

    def setup(self) -> None:
        """Start the web server, then take its requests."""
        builder = self._builder()
        server = builder.build_service()
        inbox = server.inbox
        assert inbox is not None  # as _builder() gives it IPC
        me = this_task()
        self._ending = False
        self._requests = Scope(me)
        self._services = Services.start(me)
        try:
            self._server = self._services.spawn(server)
            self._server.wait_ready(stop=self.stopping)
            self._taking = me.spawn(self._take, inbox, name="web-requests", target=Target.LOCAL)
        except BaseException:
            self._services.cancel().join()
            raise
        address = {"host": self._config.host, "port": self._config.port}
        self._lg.info("web server started", extra=address)

    def _builder(self) -> ServerBuilder:
        """What builds the web server; its routes are built in its own process (``Lazy``)."""
        config, routes = self._config, "llm_gent.server.management"
        builder: ServerBuilder = ServerBuilder(self._lg, _SERVER).with_config(config)
        pending = (config.ipc or IPCConfig()).max_pending
        (
            builder.subprocess.with_ipc()
            .with_response_timeout(config.response_timeout)
            .with_max_pending(pending + SPARE_PLACES)
        )
        builder.routes.with_router(Lazy(f"{routes}:create_management_routes"))
        if self._hub_config.router_port != 0:  # else no other program is to join
            bus: dict[str, Any] = self._hub_config.model_dump(include={"router_port", "lost_after"})
            builder.routes.with_router(Lazy(f"{routes}:create_bus_routes", bus))
        return builder

    def run(self) -> None:
        """Wait for the stop; raises what the web server has failed with, once it is down for good."""
        run = self._server
        try:
            while after := self._services.current(_SERVER, after=run, stop=self.stopping):
                run = after
        except StoppedError:
            return
        if self.stopping.is_set():  # a cancel, which may have reached the web server first
            return
        run.wait()
        raise RuntimeError("the web server has ended")

    def finalize(self) -> None:
        """Have the requests under way finish, then stop the web server."""
        with self._lock:
            self._ending = True
        if not self._requests.join(self._hub_config.stop_timeout):
            left = len(self._requests.tasks)
            self._lg.warning("requests given up at the stop", extra={"requests": left})
        self._requests.cancel().join()  # their callers are told, while the web server still runs
        self._services.cancel(FlatTimeout(_STOP_SECS)).join()
        self._taking.cancel().join()

    def _take(self, inbox: Inbox) -> None:
        """Start each request as it comes, until this task is stopped."""
        stop = this_task().stop
        while True:
            try:
                key, request = inbox.recv(stop=stop)
            except StoppedError:
                return
            self._start(inbox, key, request)

    def _start(self, inbox: Inbox, key: Hashable, request: Any) -> None:
        """Have a request answered in a task of its own; refused once the service ends."""
        with self._lock:
            if not self._ending:
                call = (self._answer, inbox, key, request)
                try:
                    self._requests.spawn(*call, name="web-request", target=Target.LOCAL)
                    return
                except StoppedError:
                    pass  # by a cancel, before finalize()
                except Exception as e:  # e.g. no thread is to be had now: a later one may get one
                    self._fail(inbox, key, request, e)
                    return
        inbox.fail(key, StoppedError(_STOPPING))

    def _answer(self, inbox: Inbox, key: Hashable, request: Any) -> None:
        """Answer a request, its reply sent on chunk by chunk."""
        try:
            with closing(self._dispatcher.replies(request)) as chunks:
                for chunk in chunks:
                    if not inbox.reply(key, chunk, final=getattr(chunk, "is_final", True)):
                        return  # its caller has left
        except StoppedError:
            inbox.fail(key, StoppedError(_STOPPING))
        except Exception as e:
            self._fail(inbox, key, request, e)

    def _fail(self, inbox: Inbox, key: Hashable, request: Any, error: Exception) -> None:
        """Log what a request has failed with; its caller is told no more than that it has."""
        self._lg.error("request failed", extra={"exception": error})
        inbox.reply(key, Response(id=request.id, success=False, error="Internal server error"))
