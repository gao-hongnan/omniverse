# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp>=2.4,<3"]
# ///
"""The smallest host that can answer the question, with every hop printed.

uv run host.py                     # both servers
uv run host.py --without-metrics   # the metrics server is down
uv run host.py --max-rounds 1      # the loop hits its limit
"""

import argparse
import asyncio
import json
import re
import sys
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timedelta
from typing import Any, NamedTuple, Self

from mcp import Client, MCPError, StdioServerParameters, stdio_client
from mcp.types import TextContent

QUESTION = "Why did TR-1042 fail, and did other jobs have the same problem?"
SERVERS = {"jobs": "jobs_server.py", "metrics": "metrics_server.py"}
ALLOWED = {"jobs": {"get_job"}, "metrics": {"get_ocr_timeouts"}}


class ToolUse(NamedTuple):
    id: str
    name: str
    input: dict[str, Any]


class Reply(NamedTuple):
    """All a model can produce: words, or requests for the host to consider."""

    text: str = ""
    tool_uses: tuple[ToolUse, ...] = ()


async def list_allowed(clients: dict[str, Client]) -> tuple[list[dict[str, Any]], dict[str, tuple[Client, str]]]:
    """Collect approved tools. The prefix keeps two servers' get_job tools apart."""
    tools, routes = [], {}
    for server, client in clients.items():
        for tool in (await client.list_tools()).tools:
            if tool.name in ALLOWED[server]:
                alias = f"{server}__{tool.name}"
                tools.append({"name": alias, "description": tool.description, "input_schema": tool.input_schema})
                routes[alias] = client, tool.name
    return tools, routes


async def run_tool(use: ToolUse, routes: dict[str, tuple[Client, str]]) -> Any:
    """The only place where a request from the model becomes a call."""
    if use.name not in routes:
        return {"error": f"{use.name} is not available."}
    client, name = routes[use.name]
    try:
        result = await client.call_tool(name, use.input, read_timeout_seconds=10)
    except MCPError as exc:  # a protocol error or a timeout: the model still needs a reply
        return {"error": exc.message}
    if result.is_error:
        return {"error": " ".join(block.text for block in result.content if isinstance(block, TextContent))}
    return result.structured_content


async def answer(question: str, clients: dict[str, Client], max_rounds: int) -> str:
    model = ScriptedModel()
    tools, routes = await list_allowed(clients)
    conversation: list[dict[str, Any]] = [{"role": "user", "content": question}]
    for number in range(1, max_rounds + 1):
        print(f"\nRound {number}")
        reply = model.reply(conversation, tools)
        conversation.append({"role": "assistant", "content": reply})
        if not reply.tool_uses:
            print("  model   answers")
            return reply.text
        for use in reply.tool_uses:
            print(f"  model   asks for {use.id}: {use.name} {json.dumps(use.input)}")
        for use in reply.tool_uses:
            content = await run_tool(use, routes)
            conversation.append({"role": "tool", "tool_use_id": use.id, "content": content})
            print(f"  host    returns  {use.id}: {json.dumps(content)}")
    return f"I ran out of rounds ({max_rounds}) before I had an answer."


class ScriptedModel:
    """Stands in for an LLM, so the lab needs no API key and prints the same trace.

    It receives what a real model receives, a conversation and a list of tools,
    and it returns a Reply. Notice what it does not receive: a client.
    """

    def __init__(self) -> None:
        self.ids = (f"call_{letter}" for letter in "ABCDEFGH")

    def ask(self, name: str, **arguments: str) -> ToolUse:
        return ToolUse(next(self.ids), name, arguments)

    def reply(self, conversation: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        results = [message["content"] for message in conversation if message["role"] == "tool"]
        if not results:
            (job_id,) = re.findall(r"TR-\d{4}", conversation[0]["content"])
            return Reply(tool_uses=(self.ask("jobs__get_job", job_id=job_id),))
        job, *windows = results
        if "error" in job:
            return Reply(f"I could not look up the job. {job['error']}")
        failed_at = datetime.fromisoformat(job["at_utc"])
        if not windows and any(tool["name"] == "metrics__get_ocr_timeouts" for tool in tools):
            start = failed_at - timedelta(minutes=failed_at.minute % 5, seconds=failed_at.second)
            edges = [f"{start + timedelta(minutes=offset):%Y-%m-%dT%H:%M:%SZ}" for offset in (-5, 0, 5)]
            before = self.ask("metrics__get_ocr_timeouts", start_utc=edges[0], end_utc=edges[1])
            during = self.ask("metrics__get_ocr_timeouts", start_utc=edges[1], end_utc=edges[2])
            return Reply(tool_uses=(before, during))
        text = f"{job['job_id']} failed during {job['stage']} at {failed_at:%H:%M} UTC with {job['error_code']}. "
        if not windows or any("error" in window for window in windows):
            return Reply(text + "I had no metrics, so I cannot say whether other jobs were affected.")
        before, during = windows
        return Reply(
            text + f"In that five-minute window {during['timed_out']} of {during['ocr_jobs']} OCR jobs timed out, "
            f"up from {before['timed_out']} of {before['ocr_jobs']} in the window before, so it was not only this job. "
            "Nothing here says what caused the spike."
        )


class Tap:
    """Plumbing: prints the JSON-RPC ID of each tools/call as it leaves the host."""

    def __init__(self, stream: Any, server: str) -> None:
        self.stream, self.server = stream, server

    async def send(self, item: Any) -> None:
        message = item.message
        if getattr(message, "method", "") == "tools/call":
            print(f"  client  sends    {self.server} request {message.id}: tools/call {message.params['name']}")
        await self.stream.send(item)

    async def aclose(self) -> None:
        await self.stream.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()


@asynccontextmanager
async def tapped(server: str) -> AsyncIterator[tuple[Any, Any]]:
    async with stdio_client(StdioServerParameters(command=sys.executable, args=[SERVERS[server]])) as (read, write):
        yield read, Tap(write, server)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--without-metrics", action="store_true")
    parser.add_argument("--max-rounds", type=int, default=4)
    options = parser.parse_args()
    names = ["jobs"] if options.without_metrics else list(SERVERS)
    async with AsyncExitStack() as stack:
        # One client per server. The host is what brings them together.
        clients = {name: await stack.enter_async_context(Client(tapped(name))) for name in names}
        print("Question:", QUESTION)
        print("\nAnswer:", await answer(QUESTION, clients, options.max_rounds))


if __name__ == "__main__":
    asyncio.run(main())
