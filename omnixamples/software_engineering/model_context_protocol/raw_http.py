"""A hand-written MCP client for Streamable HTTP. Standard library only.

replicas.py and tenants.py use it to send what the official client never would:
a session from another replica, an edited token, a request for someone else's job.
"""

import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

from mcp_lab import PREFIX, VERSION


class Reply(NamedTuple):
    status: int
    headers: dict[str, str]
    body: dict[str, Any]


def send(port: int, body: dict[str, Any], headers: dict[str, str]) -> Reply:
    """POST one JSON-RPC message to the single /mcp endpoint."""
    fixed = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/mcp", json.dumps(body).encode(), {**fixed, **headers}, method="POST"
    )
    try:
        response = urllib.request.urlopen(request, timeout=10)
    except urllib.error.HTTPError as exc:
        response = exc  # a 4xx reply still carries a JSON-RPC error worth reading
    with response:
        text = response.read().decode()
        found = {name.lower(): value for name, value in response.headers.items()}
    if found.get("content-type", "").startswith("text/event-stream"):
        text = next(line.removeprefix("data:") for line in text.splitlines() if line.startswith("data: {"))
    return Reply(response.status or 0, found, json.loads(text) if text else {})


def post(
    port: int,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    capabilities: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> Reply:
    """Send one 2026-07-28 request. Everything the server needs travels with it."""
    params = params or {}
    meta = {PREFIX + "protocolVersion": VERSION, PREFIX + "clientCapabilities": capabilities or {}}
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": {**params, "_meta": meta}}
    # The same facts again as headers, so a gateway can route without parsing JSON.
    routing = {"MCP-Protocol-Version": VERSION, "Mcp-Method": method}
    if "name" in params:
        routing["Mcp-Name"] = params["name"]
    return send(port, body, {**routing, **(headers or {})})


def outcome(reply: Reply) -> str:
    """One line for a human: an error, a question, a list of tools or an answer."""
    if "error" in reply.body:
        error = reply.body["error"]
        if isinstance(error, dict):
            return f"error {error['code']}: {error['message']}"
        return reply.body["error_description"]  # refused by the HTTP layer, before MCP
    result = reply.body["result"]
    if result.get("resultType") == "input_required":
        return "asks: " + next(iter(result["inputRequests"].values()))["params"]["message"]
    if "tools" in result:
        return "tools: " + ", ".join(tool["name"] for tool in result["tools"])
    if "content" not in result:
        return "ok"
    text = result["content"][0]["text"]
    if not result["isError"]:
        return text
    # The SDK puts "Error executing tool NAME: " in front of every message. Leave it out here.
    return "tool error: " + re.sub(r"^Error executing tool \w+: ", "", text)


@contextmanager
def serving(script: str, copies: int = 1, **environment: str) -> Iterator[list[int]]:
    """Run `script --serve PORT` in separate processes and yield their ports."""
    ports = [_free_port() for _ in range(copies)]
    children = [
        subprocess.Popen([sys.executable, script, "--serve", str(port)], env={**os.environ, **environment})
        for port in ports
    ]
    try:
        for port in ports:
            _wait_until_open(port)
        yield ports
    finally:
        for child in children:
            child.terminate()
            child.wait(timeout=10)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _wait_until_open(port: int, attempts: int = 100) -> None:
    for _ in range(attempts):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"Nothing is listening on port {port}.")
