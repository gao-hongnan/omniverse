# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp>=2.4,<3"]
# ///
"""One client, any server. The target alone decides the transport.

uv run client.py jobs_server.py               # SDK server over stdio
uv run client.py "mcp_lab.py --server"        # hand-written server over stdio
uv run client.py http://127.0.0.1:8000/mcp    # SDK server over HTTP
"""

import asyncio
import shlex
import sys
import textwrap

from mcp import Client, MCPError, StdioServerParameters
from mcp.types import TextContent


def resolve(target: str) -> str | StdioServerParameters:
    """A URL names a running service. Anything else is a script to launch."""
    if target.startswith(("http://", "https://")):
        return target
    return StdioServerParameters(command=sys.executable, args=shlex.split(target))


async def try_call(client: Client, name: str, job_id: str) -> None:
    label = f"{name}({job_id})"
    try:
        result = await client.call_tool(name, {"job_id": job_id})
    except MCPError as exc:
        print(f"{label:<20} protocol error {exc.code}: {exc.message}")
        return
    if result.is_error:
        text = " ".join(block.text for block in result.content if isinstance(block, TextContent))
        print(f"{label:<20} tool error: {textwrap.shorten(text, 135)}")
    else:
        print(f"{label:<20} {result.structured_content}")


async def main(target: str) -> None:
    async with Client(resolve(target), read_timeout_seconds=10) as client:
        print("Protocol ", client.protocol_version)
        print("Tools    ", [tool.name for tool in (await client.list_tools()).tools])
        # A capability the server does not declare is None, so ask before you list.
        if client.server_capabilities.resources:
            print("Resources", [str(item.uri) for item in (await client.list_resources()).resources])
        if client.server_capabilities.prompts:
            print("Prompts  ", [prompt.name for prompt in (await client.list_prompts()).prompts])
        for name, job_id in (
            ("get_job", "TR-1042"),
            ("get_job", "TR-9999"),
            ("get_job", "1042"),
            ("delete_job", "TR-1042"),
        ):
            await try_call(client, name, job_id)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "jobs_server.py"))
