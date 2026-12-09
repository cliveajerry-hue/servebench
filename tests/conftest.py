import threading
import time
from contextlib import ExitStack, contextmanager

import pytest
import uvicorn

from servebench.gateway import Settings, create_app
from tests.fake_engine import create_fake_engine


@contextmanager
def serve(app):
    """Run an ASGI app on a free local port in a background thread (real sockets, real streaming)."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        assert time.time() < deadline, "server did not start"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


@pytest.fixture
def engine():
    app = create_fake_engine()
    with serve(app) as url:
        app.state.url = url
        yield app.state


@pytest.fixture
def gateway(engine, tmp_path):
    """Start a gateway in front of the fake engine. Returns (url, log_path). Settings override via kwargs."""
    with ExitStack() as stack:
        def start(**overrides):
            log = tmp_path / "requests.jsonl"
            settings = Settings(**{"engine_url": engine.url, "log_path": str(log), **overrides})
            return stack.enter_context(serve(create_app(settings))), log
        yield start
