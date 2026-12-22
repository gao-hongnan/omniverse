"""Watch a small MCP 2026-07-28 exchange using only the Python standard library.

Run python3 mcp_lab.py --wire to see both sides of a real stdio pipe.
Only this demo's three methods, one request at a time, and fictional jobs
are supported. Use the official SDK for a service. No network or LLM.
"""

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

VERSION = "2026-07-28"
PREFIX = "io.modelcontextprotocol/"
TOOL = {
    "name": "get_job",
    "description": "Look up a translation job's status, stage, time and error code by ID.",
    "inputSchema": {
        "type": "object",
        "properties": {"job_id": {"type": "string", "pattern": "^TR-[0-9]{4}$"}},
        "required": ["job_id"],
        "additionalProperties": False,
    },
}


# The business function knows nothing about MCP, a chat or a language model.
def get_job(job_id: str) -> dict:
    jobs = {
        "TR-1042": ("failed", "ocr", "UPSTREAM_TIMEOUT", "2026-12-01T02:12:00Z"),
        "TR-1043": ("completed", "export", None, "2026-12-01T02:13:00Z"),
    }
    if job_id not in jobs:
        raise ValueError("Job unavailable. Try TR-1042 or TR-1043.")
    status, stage, code, time = jobs[job_id]
    return {"job_id": job_id, "status": status, "stage": stage, "error_code": code, "at_utc": time}


# Server side. One JSON-RPC response for each request. No replies to notifications.
def respond(request: dict) -> dict:
    # Plain JSON-RPC answers an unreadable ID with "id": null. MCP's schema allows
    # only a string or an integer there, so this server leaves the field out.
    known_id = isinstance(request.get("id"), str | int)
    envelope = {"jsonrpc": "2.0", **({"id": request["id"]} if known_id else {})}

    def error(code, message, **data):
        detail = {"code": code, "message": message}
        if data:
            detail["data"] = data
        return {**envelope, "error": detail}

    def complete(**fields):
        info = {PREFIX + "serverInfo": {"name": "jobs", "version": "1.0"}}
        return {**envelope, "result": {"resultType": "complete", "_meta": info, **fields}}

    if request.get("jsonrpc") != "2.0" or not known_id or not isinstance(request.get("method"), str):
        return error(-32600, "Invalid request")
    params = request.get("params")
    if request["method"] == "initialize":
        # Clients from before 2026-07-28 open with this. They may show only the message.
        asked = params.get("protocolVersion") if isinstance(params, dict) else None
        return error(-32022, f"This server speaks only MCP {VERSION}", requested=str(asked), supported=[VERSION])
    meta = params.get("_meta") if isinstance(params, dict) else None
    if not isinstance(meta, dict) or not isinstance(meta.get(PREFIX + "clientCapabilities"), dict):
        return error(-32602, "Missing or invalid clientCapabilities in params._meta")
    version = meta.get(PREFIX + "protocolVersion")
    if not isinstance(version, str):
        return error(-32602, "Missing or invalid protocolVersion in params._meta")
    if version != VERSION:
        return error(-32022, "Unsupported protocol version", requested=version, supported=[VERSION])

    match request["method"]:
        case "server/discover":
            return complete(supportedVersions=[VERSION], capabilities={"tools": {}}, ttlMs=60000, cacheScope="private")
        case "tools/list":
            return complete(tools=[TOOL], ttlMs=60000, cacheScope="private")
        case "tools/call":
            if params.get("name") != TOOL["name"]:
                return error(-32602, "Unknown tool")
            args = params.get("arguments", {})
            if not isinstance(args, dict):
                return error(-32602, "arguments must be an object")
            try:
                pattern = TOOL["inputSchema"]["properties"]["job_id"]["pattern"]
                if set(args) != {"job_id"} or not isinstance(args["job_id"], str):
                    raise ValueError("Supply just job_id as a string.")
                if not re.fullmatch(pattern, args["job_id"]):
                    raise ValueError("Expected TR- followed by four digits.")
                data = get_job(args["job_id"])
            except ValueError as exc:
                return complete(isError=True, content=[{"type": "text", "text": str(exc)}])
            text = {"type": "text", "text": json.dumps(data)}
            return complete(isError=False, content=[text], structuredContent=data)
        case _:
            return error(-32601, "Method not found")


def serve():
    # The server reserves stdout for protocol messages. Send diagnostics to stderr.
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}}
        else:
            if isinstance(request, dict) and "method" in request and "id" not in request:
                continue
            reply = respond(request if isinstance(request, dict) else {})
        print(json.dumps(reply), flush=True)


# Client side. The host chooses the tool explicitly so the trace is repeatable.
def explore(child, options):
    def rpc(number, method, **params):
        params["_meta"] = {
            PREFIX + "protocolVersion": VERSION,
            PREFIX + "clientCapabilities": {},
            PREFIX + "clientInfo": {"name": "walkthrough", "version": "1.0"},
        }
        request = {"jsonrpc": "2.0", "id": number, "method": method, "params": params}
        print(f"\n{number}. {method}")
        if options.wire:
            print("Client sends", json.dumps(request, indent=2))
        child.stdin.write(json.dumps(request) + "\n")
        child.stdin.flush()
        line = child.stdout.readline()
        if not line:
            raise SystemExit("The server closed its output without replying.")
        reply = json.loads(line)
        if options.wire:
            print("Server replies", json.dumps(reply, indent=2))
        if reply.get("id") != number:
            raise RuntimeError("Response ID mismatch")
        if "error" in reply:
            print("Protocol error", reply["error"]["code"], reply["error"]["message"])
            return None
        result = reply["result"]
        if result.get("isError"):
            print("Tool error", result["content"][0]["text"])
        return result

    if not options.skip_discovery and (info := rpc(1, "server/discover")):
        print("Versions", info["supportedVersions"], "| Features", list(info["capabilities"]))
    catalog = rpc(2, "tools/list")
    if not catalog:
        return
    tool = catalog["tools"][0]
    print(tool["name"], "| Required inputs", tool["inputSchema"]["required"])
    result = rpc(3, "tools/call", name=tool["name"], arguments={"job_id": options.job})
    if result and not result.get("isError"):
        print(json.dumps(result["structuredContent"], indent=2))
    if options.errors:
        rpc(4, "tools/missing")
        rpc(5, "tools/call", name=tool["name"], arguments={"job_id": "TR-9999"})
        rpc(6, "tools/call", name="delete_job", arguments={"job_id": "TR-1042"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", default="TR-1042", help="Try TR-1042 or TR-1043")
    parser.add_argument("--wire", action="store_true", help="Show JSON in both directions")
    parser.add_argument("--errors", action="store_true", help="Add protocol and tool errors")
    parser.add_argument("--skip-discovery", action="store_true", help="Go straight to tools/list")
    parser.add_argument("--server", action="store_true", help="Run just the stdio server")
    parser.add_argument("--peer", help="Launch another stdio server instead, for example 'uv run jobs_server.py'")
    options = parser.parse_args()
    if options.server:
        serve()
        return
    command = [sys.executable, str(Path(__file__).resolve()), "--server"]
    if options.peer:
        command = shlex.split(options.peer)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as child:
        explore(child, options)


if __name__ == "__main__":
    main()
