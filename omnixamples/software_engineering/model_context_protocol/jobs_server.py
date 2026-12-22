# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp>=2.4,<3"]
# ///
"""The jobs server from mcp_lab.py, rebuilt on the official SDK.

uv run jobs_server.py                 # stdio: waits for a client on stdin
uv run jobs_server.py --serve 8000    # Streamable HTTP on http://127.0.0.1:8000/mcp
"""

import sys
from typing import Annotated, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_lab import get_job as lookup
from pydantic import BaseModel, Field

mcp = MCPServer("jobs", version="1.0", log_level="WARNING")

JobId = Annotated[str, Field(pattern=r"^TR-[0-9]{4}$", description="Job ID, for example TR-1042.")]


class Job(BaseModel):
    job_id: str
    status: Literal["completed", "failed"]
    stage: str
    error_code: str | None
    at_utc: str


@mcp.tool()
def get_job(job_id: JobId) -> Job:
    """Look up a translation job's status, stage, time and error code by ID."""
    try:
        row = lookup(job_id)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return Job(**row)


@mcp.resource("runbook://ocr/timeouts", mime_type="text/markdown")
def ocr_timeouts() -> str:
    """What to check when OCR jobs time out."""
    return "Compare the timeout rate with the previous window. One failed job is not an incident."


@mcp.prompt()
def investigate(job_id: str) -> str:
    """Start a structured investigation of one failed job."""
    return f"Investigate {job_id}. Separate what the data shows, what you suspect and what to check next."


if __name__ == "__main__":
    if "--serve" in sys.argv:
        mcp.run(transport="streamable-http", port=int(sys.argv[-1]))
    else:
        mcp.run()
