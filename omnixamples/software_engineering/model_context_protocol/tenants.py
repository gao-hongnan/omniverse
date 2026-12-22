# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp>=2.4,<3"]
# ///
"""Alice and Bob share one server. The server, not the model, keeps them apart.

uv run tenants.py

The tokens are a fixed table so that the lab needs no login page. A real server
verifies a signed token or asks its authorization server about it.
"""

import sys

from mcp.server import MCPServer
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AnyHttpUrl
from raw_http import Reply, outcome, post, serving

JOBS = {("acme", "TR-1042"): "failed at ocr", ("globex", "TR-2001"): "failed at export"}


class TokenTable(TokenVerifier):
    def __init__(self, here: str) -> None:
        def token(name: str, tenant: str, scopes: list[str], resource: str = here) -> AccessToken:
            return AccessToken(
                token=name, client_id="chat-app", scopes=scopes, resource=resource, claims={"tenant": tenant}
            )

        self.known = {
            "alice": token("alice", "acme", ["jobs:read", "jobs:write"]),
            "bob": token("bob", "globex", ["jobs:read"]),
            "alice-calendar": token("alice-calendar", "acme", ["jobs:read"], "https://calendar.example.com/mcp"),
        }

    async def verify_token(self, token: str) -> AccessToken | None:
        return self.known.get(token)


def tenant_and_scopes() -> tuple[str, list[str]]:
    """Who is calling, according to the verified token and nothing else."""
    token = get_access_token()
    if token is None or not token.claims:
        raise ToolError("Sign in first.")
    return token.claims["tenant"], token.scopes


def get_job(job_id: str) -> str:
    """Read one of the caller's own jobs."""
    tenant, _ = tenant_and_scopes()
    if (tenant, job_id) not in JOBS:
        raise ToolError("Job unavailable.")
    return JOBS[tenant, job_id]


def get_job_naive(job_id: str, tenant: str) -> str:
    """The same lookup, but it believes its arguments. Never ship this one."""
    return JOBS[tenant, job_id]


def retry_job(job_id: str) -> str:
    """Run one of the caller's failed jobs again."""
    tenant, scopes = tenant_and_scopes()
    if "jobs:write" not in scopes:
        raise ToolError("Retrying needs the jobs:write scope.")
    if (tenant, job_id) not in JOBS:
        raise ToolError("Job unavailable.")
    return f"{job_id} queued"


def build(port: int) -> MCPServer:
    here = f"http://127.0.0.1:{port}/mcp"
    auth = AuthSettings(
        issuer_url=AnyHttpUrl("https://login.example.com"),
        resource_server_url=AnyHttpUrl(here),
        required_scopes=["jobs:read"],
        validate_token_resource=True,  # refuse tokens that were issued for another server
    )
    mcp = MCPServer("jobs", version="1.0", log_level="CRITICAL", token_verifier=TokenTable(here), auth=auth)
    for tool in (get_job, get_job_naive, retry_job):
        mcp.tool()(tool)
    return mcp


def main() -> None:
    with serving(__file__) as (port,):

        def call(token: str, tool: str, **arguments: str) -> Reply:
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            return post(port, "tools/call", {"name": tool, "arguments": arguments}, headers=headers)

        def show(who: str, what: str, reply: Reply) -> None:
            print(f"{who:<6} {what:<30} {reply.status}  {outcome(reply)}")

        refused = call("", "get_job", job_id="TR-1042")
        show("nobody", "get_job TR-1042", refused)
        print(f"       WWW-Authenticate: {refused.headers['www-authenticate']}".replace(str(port), "PORT"))
        show("Alice", "with a calendar token", call("alice-calendar", "get_job", job_id="TR-1042"))
        show("Alice", "get_job TR-1042", call("alice", "get_job", job_id="TR-1042"))
        show("Bob", "get_job TR-1042", call("bob", "get_job", job_id="TR-1042"))
        show("Bob", "get_job TR-9999", call("bob", "get_job", job_id="TR-9999"))
        show("Bob", "retry_job TR-2001", call("bob", "retry_job", job_id="TR-2001"))
        show("Bob", "get_job_naive TR-1042 for acme", call("bob", "get_job_naive", job_id="TR-1042", tenant="acme"))


if __name__ == "__main__":
    if "--serve" in sys.argv:
        port_number = int(sys.argv[-1])
        build(port_number).run(transport="streamable-http", port=port_number)
    else:
        main()
