"""
MCP (Model Context Protocol) client for ThoughtFlow.

Connects to MCP servers and discovers their available tools, returning them
as TOOL instances that integrate seamlessly with the rest of ThoughtFlow.

The MCP protocol uses JSON-RPC 2.0 over two possible transports:
- Stdio: launches the server as a subprocess, communicates via stdin/stdout
- Streamable HTTP: POSTs each request; the reply is one JSON body or an SSE stream

Over HTTP the client performs the ``initialize`` handshake before its first
request (not at construction) and echoes ``Mcp-Session-Id``. A server that
rejects ``initialize`` is treated as a plain JSON-RPC endpoint.

Every failure raises ``MCPError``, a ``RuntimeError``; the subclasses say
whether to sign in, check the address, or wait longer.

This implementation uses only the Python standard library (subprocess, urllib,
json, threading) — no third-party MCP SDK required.
"""

from __future__ import annotations

import collections
import http.client
import json
import os
import queue
import socket
import subprocess
import threading
import time
import urllib.request
import urllib.error

from thoughtflow.tool import TOOL

# Marks "the caller did not pass timeout", which None cannot do: None is a
# request to wait forever.
_UNSET = object()


class MCPError(RuntimeError):
    """
    An MCP request failed. Catching ``RuntimeError`` still works.

    Example:
        >>> try:
        ...     mcp.call_tool("read_file", {"path": "a"})
        ... except MCPError as error:
        ...     print(error)
    """


class MCPAuthRequired(MCPError):
    """The HTTP server answered 401 or 403; send credentials in ``headers``."""


class MCPUnreachable(MCPError):
    """The server could not be reached, or its process is gone."""


class MCPTimeout(MCPError, TimeoutError):
    """The server did not answer within ``timeout``."""


class MCP:
    """
    Client for connecting to MCP (Model Context Protocol) servers.

    MCP is an industry-standard protocol for discovering and invoking tools
    hosted on external servers. This client connects to an MCP server, lists
    its available tools, and returns them as TOOL instances that can be passed
    directly to an AGENT.

    Supports two transports (HTTP is MCP's Streamable HTTP):
    - **Stdio:** The server is a local command launched as a subprocess.
      Communication happens over stdin/stdout using JSON-RPC 2.0.
    - **Streamable HTTP:** The server is a remote URL. Requests are sent via HTTP
      POST; each reply is a JSON body or a Server-Sent Events stream. The
      constructor makes no network call.

    The transport is auto-detected from the server argument: if it starts with
    'http://' or 'https://', HTTP+SSE is used; otherwise it is treated as a
    shell command for stdio transport.

    Attributes:
        server (str): The server command or URL.
        transport (str): 'stdio' or 'http'.
        tools (list[TOOL]): Cached tools after list_tools() is called.

    Example:
        >>> # Stdio transport — local MCP server
        >>> with MCP("npx -y @modelcontextprotocol/server-filesystem /tmp") as mcp:
        ...     tools = mcp.list_tools()
        ...     result = mcp.call_tool("read_file", {"path": "/tmp/notes.txt"})

        >>> # HTTP transport — remote MCP server
        >>> with MCP("https://my-mcp-server.example.com/mcp") as mcp:
        ...     tools = mcp.list_tools()
    """

    def __init__(self, server, env=None, headers=None, timeout=_UNSET, prefix=None):
        """
        Initialize an MCP client and connect to the server.

        Args:
            server (str | list[str]): Either a shell command string or argv
                list (``shell=False``) to launch a local MCP server over stdio,
                or an HTTP(S) URL for a remote server.
            env (dict, optional): Additional environment variables to set when
                launching a stdio subprocess. Merged with the current env.
            headers (dict, optional): Extra HTTP headers sent with every request
                to an HTTP server (for example an Authorization header). Ignored
                for stdio servers.
            timeout (float, optional): Seconds to wait for each request. When
                not given, HTTP requests wait 60 seconds and stdio requests
                wait without a limit. A value applies to both transports, and
                ``None`` waits forever. A stdio timeout terminates the
                subprocess.
            prefix (str, optional): Optional namespace prefix prepended to
                discovered ``TOOL.name`` values (e.g. ``'metrics__'``) so tools
                from multiple federated MCP servers do not collide, while still
                routing calls to the server's unprefixed tool name.
        """
        self.server = server
        self.prefix = prefix
        self.tools = []
        self._request_id = 0
        self._env = env
        self._headers = dict(headers or {})
        self._stdout_queue = None
        self._stderr_lines = collections.deque(maxlen=200)
        self._http_ready = False
        self._http_lock = threading.Lock()
        self._session_id = None

        # Auto-detect transport
        if isinstance(server, str) and (
            server.startswith("http://") or server.startswith("https://")
        ):
            self.transport = "http"
            self._timeout = 60 if timeout is _UNSET else timeout
            self._base_url = server.rstrip("/")
            self._process = None
        else:
            self.transport = "stdio"
            # Local tools may legitimately run for minutes, so there is no
            # limit unless the caller asks for one
            self._timeout = None if timeout is _UNSET else timeout
            self._base_url = None
            self._process = None
            self._connect_stdio()

    def _connect_stdio(self):
        """
        Launch the MCP server as a subprocess and establish JSON-RPC communication.

        Accepts either a shell string (legacy default ``shell=True``) or an
        explicit argv ``list[str]`` (``shell=False`` so dynamic paths/args are
        not interpreted by ``/bin/sh``).
        """
        env = dict(os.environ)
        if self._env:
            env.update(self._env)

        use_shell = isinstance(self.server, str)
        cmd = self.server if use_shell else list(self.server)

        self._process = subprocess.Popen(
            cmd,
            shell=use_shell,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self._start_stdio_readers(self._process)

        # Send the initialize handshake. If it fails, close the subprocess
        # so a hung or crashed server does not leak a process.
        try:
            self._jsonrpc_call("initialize", self._initialize_params("2024-11-05"))

            # Send initialized notification (no response expected)
            self._jsonrpc_notify("notifications/initialized", {})
        except Exception:
            self.close()
            raise

    @staticmethod
    def _initialize_params(protocol_version):
        """The ``initialize`` parameters, naming this library and its version."""
        try:
            from importlib.metadata import version as _pkg_version
            tf_version = _pkg_version("thoughtflow")
        except Exception:
            tf_version = "0.3.3"
        return {
            "protocolVersion": protocol_version,
            "capabilities": {},
            "clientInfo": {"name": "thoughtflow", "version": tf_version},
        }

    def _start_stdio_readers(self, process):
        """
        Drain stdout and stderr on daemon threads.

        stdout lines go into a queue so ``_stdio_call`` can wait with a
        timeout. stderr is kept in a bounded buffer for ``stderr_tail``.
        The process and queue are passed in so ``close()`` clearing
        ``self._process`` cannot race the readers.
        """
        self._stdout_queue = queue.Queue()
        stdout_queue = self._stdout_queue
        stderr_lines = self._stderr_lines

        def read_stdout():
            """Copy stdout lines into the queue, then signal EOF."""
            try:
                for raw in iter(process.stdout.readline, b""):
                    stdout_queue.put(raw)
            except Exception:
                pass
            stdout_queue.put(None)

        def read_stderr():
            """Keep the most recent stderr lines for diagnosis."""
            try:
                for raw in iter(process.stderr.readline, b""):
                    if isinstance(raw, bytes):
                        text = raw.decode("utf-8", errors="replace").strip()
                    elif isinstance(raw, str):
                        text = raw.strip()
                    else:
                        break
                    if text:
                        stderr_lines.append(text)
            except Exception:
                pass

        threading.Thread(target=read_stdout, daemon=True).start()
        threading.Thread(target=read_stderr, daemon=True).start()

    def _stderr_hint(self):
        """Return the last few stderr lines, or an empty string."""
        if not self._stderr_lines:
            return ""
        recent = list(self._stderr_lines)[-5:]
        return " Server stderr: " + " | ".join(recent)

    @property
    def stderr_tail(self):
        """
        Recent stderr text from a stdio server.

        Returns an empty string for HTTP servers or when the server has
        written nothing. At most the last 200 lines are kept.

        Example:
            >>> mcp.stderr_tail
            'server started'
        """
        return "\n".join(self._stderr_lines)

    def _next_id(self):
        """Generate the next JSON-RPC request ID."""
        self._request_id += 1
        return self._request_id

    def _jsonrpc_call(self, method, params=None):
        """
        Send a JSON-RPC 2.0 request and wait for the response.

        Args:
            method (str): The JSON-RPC method name.
            params (dict, optional): Method parameters.

        Returns:
            dict: The 'result' field from the JSON-RPC response.

        Raises:
            MCPError: If the response contains an error.
        """
        if self.transport == "stdio":
            return self._stdio_call(method, params)
        else:
            return self._http_call(method, params)

    def _jsonrpc_notify(self, method, params=None):
        """
        Send a JSON-RPC 2.0 notification (no response expected).

        Args:
            method (str): The notification method name.
            params (dict, optional): Notification parameters.
        """
        msg = {
            "jsonrpc": "2.0",
            "method": method,
        }
        if params is not None:
            msg["params"] = params

        if self.transport == "stdio" and self._process and self._process.stdin:
            line = json.dumps(msg) + "\n"
            self._process.stdin.write(line.encode("utf-8"))
            self._process.stdin.flush()

    def _stdio_call(self, method, params=None):
        """
        Send a JSON-RPC call over the stdio transport.

        Writes a JSON-RPC request to the subprocess's stdin, then reads
        lines from stdout until a matching response is found.

        Args:
            method (str): The JSON-RPC method name.
            params (dict, optional): Method parameters.

        Returns:
            dict: The 'result' field from the response.

        Raises:
            MCPError: If the server returns an error.
            MCPUnreachable: If the process is dead.
            MCPTimeout: If the server does not answer within ``timeout``.
        """
        if not self._process or self._process.poll() is not None:
            raise MCPUnreachable("MCP stdio process is not running.")

        req_id = self._next_id()
        msg = {
            "jsonrpc": "2.0",
            "method": method,
            "id": req_id,
        }
        if params is not None:
            msg["params"] = params

        line = json.dumps(msg) + "\n"
        self._process.stdin.write(line.encode("utf-8"))
        self._process.stdin.flush()

        deadline = None
        if self._timeout is not None:
            deadline = time.monotonic() + self._timeout

        # Read lines until we get our response
        while True:
            raw_line = self._read_stdout_line(method, deadline)
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8").strip()
            else:
                raw_line = str(raw_line).strip()
            if not raw_line:
                continue

            try:
                response = json.loads(raw_line)
            except json.JSONDecodeError:
                continue

            # Skip notifications (no 'id' field)
            if "id" not in response:
                continue

            if response.get("id") == req_id:
                if "error" in response:
                    err = response["error"]
                    raise MCPError("MCP error: {} ({})".format(
                        err.get("message", "Unknown"), err.get("code", "?")
                    ))
                return response.get("result", {})

    def _read_stdout_line(self, method, deadline):
        """
        Take the next stdout line, honoring the call deadline.

        Args:
            method (str): JSON-RPC method name, used in the timeout message.
            deadline (float or None): ``time.monotonic`` deadline, or None to wait.

        Returns:
            bytes: One stdout line.

        Raises:
            MCPTimeout: If the deadline passes first.
            MCPUnreachable: If the server closed stdout.
        """
        if deadline is None:
            raw_line = self._stdout_queue.get()
        else:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise MCPTimeout(
                    "MCP server did not answer {!r} within {} seconds.{}".format(
                        method, self._timeout, self._stderr_hint()
                    )
                )
            try:
                raw_line = self._stdout_queue.get(timeout=remaining)
            except queue.Empty:
                self.close()
                raise MCPTimeout(
                    "MCP server did not answer {!r} within {} seconds.{}".format(
                        method, self._timeout, self._stderr_hint()
                    )
                )
        if raw_line is None:
            raise MCPUnreachable(
                "MCP server closed stdout unexpectedly.{}".format(self._stderr_hint())
            )
        return raw_line

    def _http_call(self, method, params=None):
        """
        Send a JSON-RPC call over Streamable HTTP, once.

        Args:
            method (str): The JSON-RPC method name.
            params (dict, optional): Method parameters.

        Returns:
            dict: The 'result' field from the response.

        Raises:
            MCPError: If the server returns an error (see the subclasses).
        """
        self._prepare_http()
        msg = {"jsonrpc": "2.0", "method": method, "id": self._next_id()}
        if params is not None:
            msg["params"] = params
        return self._read_result(self._post(msg))

    def _prepare_http(self):
        """
        Do the handshake before the first HTTP request.

        A server that answers ``initialize`` with an error is an older plain
        JSON-RPC endpoint, so requests go to it as they always did. Sign-in,
        connection, and timeout failures are raised, and tried again next time.
        """
        with self._http_lock:
            if self._http_ready:
                return
            try:
                hello = {
                    "jsonrpc": "2.0", "method": "initialize", "id": self._next_id(),
                    "params": self._initialize_params("2025-03-26"),
                }
                self._read_result(self._post(hello))
                self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
            except (MCPAuthRequired, MCPUnreachable, MCPTimeout):
                raise
            except MCPError:
                self._session_id = None
            self._http_ready = True

    def _post(self, msg):
        """
        POST one JSON-RPC message and collect the reply.

        Args:
            msg (dict): A request (has ``id``) or a notification.

        Returns:
            dict or str: The reply document from an event stream, or the raw
            body text of a plain reply. Empty for a notification.

        Raises:
            MCPError: Or one of its subclasses.
        """
        headers = {"Content-Type": "application/json"}
        if not any(name.lower() == "accept" for name in self._headers):
            headers["Accept"] = "application/json, text/event-stream"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        headers.update(self._headers)
        request = urllib.request.Request(
            self._base_url, data=json.dumps(msg).encode("utf-8"), headers=headers)

        deadline = None
        if self._timeout is not None:
            deadline = time.monotonic() + self._timeout
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                reply_headers = getattr(response, "headers", None)
                session_id = None
                content_type = None
                if reply_headers is not None:
                    session_id = reply_headers.get("Mcp-Session-Id")
                    content_type = reply_headers.get("Content-Type")
                if isinstance(session_id, str) and session_id:
                    self._session_id = session_id
                # A notification is only acknowledged (202 or an empty body)
                if "id" not in msg:
                    return ""
                if isinstance(content_type, str) and "text/event-stream" in content_type:
                    return self._read_events(response, msg["id"], deadline)
                return response.read().decode("utf-8")
        except MCPError:
            raise
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            failure = MCPAuthRequired if e.code in (401, 403) else MCPError
            raise failure("MCP HTTP error {}: {}".format(e.code, error_body))
        except Exception as e:
            cause = getattr(e, "reason", e)
            if isinstance(cause, (socket.timeout, TimeoutError)):
                failure = MCPTimeout
            elif isinstance(e, (OSError, http.client.HTTPException)):
                failure = MCPUnreachable
            else:
                failure = MCPError
            raise failure("MCP HTTP request failed: {}".format(e))

    def _read_events(self, response, request_id, deadline):
        """
        Read an event stream until the reply to ``request_id`` arrives.

        Server notifications and other messages before it are skipped. The
        stream is not read past the reply, since a server may keep it open.
        """
        data = []
        while True:
            raw = response.readline()
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
            elif not line and data:
                try:
                    document = json.loads("\n".join(data))
                except ValueError:
                    document = None
                data = []
                if isinstance(document, dict) and document.get("id") == request_id:
                    if "result" in document or "error" in document:
                        return document
            if not raw:
                raise MCPError("MCP HTTP request failed: the event stream ended without a reply.")
            if deadline is not None and time.monotonic() > deadline:
                raise MCPTimeout("MCP HTTP request failed: no reply within {} seconds.".format(self._timeout))

    @staticmethod
    def _read_result(reply):
        """The ``result`` of a reply from ``_post``, raising for a JSON-RPC error."""
        if not isinstance(reply, dict):
            try:
                reply = json.loads(reply)
            except ValueError as e:
                raise MCPError("MCP HTTP request failed: {}".format(e))
        if "error" in reply:
            err = reply["error"]
            raise MCPError("MCP error: {} ({})".format(
                err.get("message", "Unknown"), err.get("code", "?")
            ))
        return reply.get("result", {})

    def list_tools(self, prefix=None):
        """
        Discover available tools from the MCP server.

        Sends a 'tools/list' JSON-RPC call and converts each tool definition
        into a ThoughtFlow TOOL instance. Results are cached in self.tools.

        Args:
            prefix (str, optional): Overrides ``self.prefix`` for this call,
                prepending ``prefix`` to each returned ``TOOL.name`` while
                preserving the unprefixed name on wire ``tools/call`` requests.

        Returns:
            list[TOOL]: The tools available on this MCP server.

        Example:
            >>> mcp = MCP("npx -y @modelcontextprotocol/server-filesystem /tmp")
            >>> tools = mcp.list_tools()
            >>> for t in tools:
            ...     print(t.name, t.description)
        """
        result = self._jsonrpc_call("tools/list", {})
        raw_tools = result.get("tools", [])
        eff_prefix = self.prefix if prefix is None else prefix

        self.tools = []
        for raw in raw_tools:
            raw_name = raw.get("name", "")
            exposed_name = "{}{}".format(eff_prefix, raw_name) if eff_prefix else raw_name
            description = raw.get("description", "")
            input_schema = raw.get("inputSchema", {"type": "object", "properties": {}})

            # Create a TOOL whose fn calls back to this MCP server using raw_name
            tool = TOOL(
                name=exposed_name,
                description=description,
                parameters=input_schema,
                fn=self._make_tool_caller(raw_name),
            )
            self.tools.append(tool)

        return list(self.tools)

    def _make_tool_caller(self, tool_name):
        """
        Create a callable that invokes a tool on this MCP server.

        Returns a function that, when called with keyword arguments, sends
        a 'tools/call' JSON-RPC request to the server.

        Args:
            tool_name (str): The name of the tool to invoke.

        Returns:
            callable: A function(**kwargs) that calls the MCP tool.
        """
        def call_tool(**kwargs):
            """Call an MCP tool with the given arguments."""
            return self.call_tool(tool_name, kwargs)

        call_tool.__name__ = tool_name
        call_tool.__qualname__ = "MCP.{}".format(tool_name)
        return call_tool

    def call_tool(self, name, arguments=None):
        """
        Invoke a specific tool on the MCP server by name.

        Args:
            name (str): The tool name to call.
            arguments (dict, optional): Arguments to pass to the tool.

        Returns:
            The tool's result. For text content, returns the text string.
            For other content types, returns the raw content list.

        Example:
            >>> result = mcp.call_tool("read_file", {"path": "/tmp/test.txt"})
        """
        result = self._jsonrpc_call("tools/call", {
            "name": name,
            "arguments": arguments or {},
        })

        # MCP tool results come as {"content": [...], "isError": bool?}
        content = result.get("content", [])
        if result.get("isError"):
            if len(content) == 1 and content[0].get("type") == "text":
                detail = content[0].get("text", "Unknown error")
            else:
                detail = str(content)
            raise MCPError("MCP tool '{}' error: {}".format(name, detail))
        if len(content) == 1 and content[0].get("type") == "text":
            return content[0].get("text", "")
        return content

    def list_resources(self):
        """
        List available resources from the MCP server.

        Returns:
            list[dict]: Resource definitions from the server, each containing
                'uri', 'name', and optionally 'description' and 'mimeType'.
        """
        result = self._jsonrpc_call("resources/list", {})
        return result.get("resources", [])

    def read_resource(self, uri):
        """
        Read a specific resource from the MCP server.

        Args:
            uri (str): The URI of the resource to read.

        Returns:
            str or bytes: The resource content. Text resources return a string;
                binary resources return bytes.
        """
        result = self._jsonrpc_call("resources/read", {"uri": uri})
        contents = result.get("contents", [])
        if contents:
            first = contents[0]
            if "text" in first:
                return first["text"]
            if "blob" in first:
                import base64
                return base64.b64decode(first["blob"])
        return ""

    def close(self):
        """
        Shut down the MCP connection.

        For stdio transport, terminates the subprocess. For HTTP transport,
        this is a no-op (HTTP is stateless).
        """
        process = self._process
        if process:
            try:
                process.stdin.close()
            except Exception:
                pass
            try:
                process.terminate()
                process.wait(timeout=5)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
            # Closing the pipes unblocks the reader threads.
            try:
                process.stdout.close()
            except Exception:
                pass
            try:
                process.stderr.close()
            except Exception:
                pass
            self._process = None

    def __enter__(self):
        """Support context manager usage: with MCP(...) as mcp:"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Clean up on context manager exit."""
        self.close()
        return False

    def __str__(self):
        """Return a concise string representation."""
        tool_count = len(self.tools)
        srv = " ".join(self.server) if isinstance(self.server, (list, tuple)) else str(self.server)
        return "MCP({}, transport={}, tools={})".format(
            srv[:40], self.transport, tool_count
        )

    def __repr__(self):
        """Return a detailed string representation."""
        return "MCP(server={!r}, transport='{}', tools={})".format(
            self.server, self.transport, len(self.tools)
        )
