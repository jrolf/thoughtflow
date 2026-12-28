"""
Streamable HTTP and typed errors, against a local server on a spare port.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from thoughtflow import MCP, MCPAuthRequired, MCPError, MCPTimeout, MCPUnreachable

TOOLS = {"tools": [{"name": "ping", "description": "Ping"}]}


@pytest.fixture
def server(monkeypatch):
    """Start a fake MCP server; its behavior is set on the returned object."""
    # A proxy variable must not divert requests meant for this machine
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    state = {"shape": "json", "status": 200, "session": "s1", "legacy": False, "seen": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body=b"", content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if state["session"]:
                self.send_header("Mcp-Session-Id", state["session"])
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["seen"].append((message["method"], dict(self.headers)))
            if state["status"] != 200:
                return self.send(state["status"], b"denied")
            if "id" not in message:
                return self.send(202)
            if state["legacy"] and message["method"] == "initialize":
                return self.send(400, b"unknown method")
            reply = {"jsonrpc": "2.0", "id": message["id"], "result": TOOLS}
            if state["shape"] == "json":
                return self.send(200, json.dumps(reply).encode())
            note = {"jsonrpc": "2.0", "method": "notifications/progress"}
            events = "".join(
                "event: message\ndata: {}\n\n".format(json.dumps(item)) for item in (note, reply))
            self.send(200, events.encode(), "text/event-stream")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state["url"] = "http://127.0.0.1:{}/mcp".format(httpd.server_port)
    yield state
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("shape", ["json", "events"])
def test_handshake_then_call_in_both_reply_shapes(server, shape):
    server["shape"] = shape
    mcp = MCP(server["url"], timeout=5)

    assert server["seen"] == []
    assert [t.name for t in mcp.list_tools()] == ["ping"]
    mcp.list_tools()

    methods = [method for method, _headers in server["seen"]]
    assert methods == ["initialize", "notifications/initialized", "tools/list", "tools/list"]
    headers = server["seen"][2][1]
    assert headers["Mcp-Session-Id"] == "s1"
    assert "text/event-stream" in headers["Accept"]


def test_a_server_that_rejects_initialize_is_used_plainly(server):
    server["legacy"] = True
    mcp = MCP(server["url"], timeout=5, headers={"accept": "application/json"})

    assert len(mcp.list_tools()) == 1

    method, headers = server["seen"][-1]
    assert method == "tools/list"
    assert "Mcp-Session-Id" not in headers
    assert headers["Accept"] == "application/json"


@pytest.mark.parametrize("status, error", [(401, MCPAuthRequired), (403, MCPAuthRequired)])
def test_sign_in_failures(server, status, error):
    server["status"] = status

    with pytest.raises(error, match="MCP HTTP error {}".format(status)):
        MCP(server["url"], timeout=5).list_tools()
    assert len(server["seen"]) == 1


def test_other_http_errors_are_mcp_errors_and_runtime_errors(server):
    server["status"] = 500

    with pytest.raises(RuntimeError) as caught:
        MCP(server["url"], timeout=5).list_tools()

    assert type(caught.value) is MCPError
    assert [method for method, _ in server["seen"]] == ["initialize", "tools/list"]


def test_refused_connection_is_unreachable(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    with pytest.raises(MCPUnreachable):
        MCP("http://127.0.0.1:1/mcp", timeout=5).list_tools()


def test_stdio_timeout_is_typed(tmp_path):
    script = tmp_path / "hang.py"
    script.write_text("import time\ntime.sleep(30)\n")

    with pytest.raises(MCPTimeout) as caught:
        MCP([sys.executable, str(script)], timeout=1)

    assert isinstance(caught.value, TimeoutError)
    assert isinstance(caught.value, RuntimeError)
