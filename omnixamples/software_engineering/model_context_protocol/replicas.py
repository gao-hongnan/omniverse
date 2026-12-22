# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp>=2.4,<3"]
# ///
"""Two copies of one server, and requests that land on the wrong copy.

uv run replicas.py
"""

import itertools
import os
import secrets
import sys
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Elicit, RequestStateSecurity, Resolve
from pydantic import BaseModel
from raw_http import Reply, outcome, post, send, serving

KEY = os.environ.get("LAB_STATE_KEY")
mcp = MCPServer(
    "retries",
    version="1.0",
    log_level="CRITICAL",
    # Without a key from us, each process invents its own and never shares it.
    request_state_security=RequestStateSecurity(keys=[KEY]) if KEY else None,
)
runs = itertools.count(1)


class Confirm(BaseModel):
    confirm: bool


def ask_first(job_id: str) -> Elicit[Confirm]:
    return Elicit(f"Retry {job_id}?", Confirm)


@mcp.tool()
def retry_job(job_id: str, answer: Annotated[Confirm, Resolve(ask_first)]) -> str:
    """Run a failed job again, after asking the user."""
    if not answer.confirm:
        return f"{job_id} left alone"
    return f"{job_id} queued as run {next(runs)}"


def retry(port: int, job_id: str = "TR-1042", **answer: Any) -> Reply:
    params = {"name": "retry_job", "arguments": {"job_id": job_id}, **answer}
    return post(port, "tools/call", params, capabilities={"elicitation": {"form": {}}})


def say_yes(asked: Reply) -> dict[str, Any]:
    """Build the retry: the user's answer, plus the server's state handed back untouched."""
    result = asked.body["result"]
    answers = {key: {"action": "accept", "content": {"confirm": True}} for key in result["inputRequests"]}
    return {"inputResponses": answers, "requestState": result["requestState"]}


def show(replica: str, what: str, reply: Reply) -> None:
    print(f"   {replica}  {what:<30} {reply.status}  {outcome(reply)}")


def main() -> None:
    with serving(__file__, copies=2) as (a, b):
        print("1. The old protocol: a session lives in one replica's memory")
        client = {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "old", "version": "1"}}
        hello = send(a, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": client}, {})
        show("A", "initialize", hello)
        session = {"Mcp-Session-Id": hello.headers["mcp-session-id"], "MCP-Protocol-Version": "2025-11-25"}
        listing = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        show("B", "tools/list, A's session", send(b, listing, session))

        print("2. The new protocol: any replica can answer any request")
        show("A", "tools/list", post(a, "tools/list"))
        asked = retry(b)
        show("B", "retry_job", asked)

        print("3. B asked, but the answer reaches A")
        show("A", "retry_job + answer + state", retry(a, **say_yes(asked)))

    with serving(__file__, copies=2, LAB_STATE_KEY=secrets.token_hex(32)) as (a, b):
        print("4. The same, with one key shared by both replicas")
        yes = say_yes(retry(b))
        show("A", "retry_job + answer + state", retry(a, **yes))

        print("5. What the sealed state stops, and what it does not")
        state = yes["requestState"]
        edited = state[:40] + ("A" if state[40] != "A" else "B") + state[41:]
        show("A", "one character edited", retry(a, **{**yes, "requestState": edited}))
        show("A", "same state, another job", retry(a, "TR-1043", **yes))
        show("A", "exact same request again", retry(a, **yes))


if __name__ == "__main__":
    if "--serve" in sys.argv:
        mcp.run(transport="streamable-http", port=int(sys.argv[-1]))
    else:
        main()
