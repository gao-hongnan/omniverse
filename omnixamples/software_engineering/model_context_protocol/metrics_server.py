# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp>=2.4,<3"]
# ///
"""A second, unrelated server: OCR timeout counts in five-minute windows."""

from datetime import UTC, datetime, timedelta

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AwareDatetime, BaseModel

mcp = MCPServer("metrics", version="1.0", log_level="WARNING")

WINDOW = timedelta(minutes=5)
COUNTS = {  # window start -> (OCR jobs, jobs with an upstream timeout)
    datetime(2026, 12, 1, 2, 5, tzinfo=UTC): (200, 2),
    datetime(2026, 12, 1, 2, 10, tzinfo=UTC): (200, 18),
}


class Timeouts(BaseModel):
    start_utc: datetime
    end_utc: datetime
    ocr_jobs: int
    timed_out: int
    rate: float


@mcp.tool()
def get_ocr_timeouts(start_utc: AwareDatetime, end_utc: AwareDatetime) -> Timeouts:
    """Count OCR jobs that hit an upstream timeout. Start is included, end is not."""
    rows = [row for start, row in COUNTS.items() if start_utc <= start and start + WINDOW <= end_utc]
    if not rows:
        raise ToolError("No complete five-minute window in that range. Data covers 02:05 to 02:15 on 2026-12-01.")
    jobs, timed_out = (sum(column) for column in zip(*rows, strict=True))
    return Timeouts(start_utc=start_utc, end_utc=end_utc, ocr_jobs=jobs, timed_out=timed_out, rate=timed_out / jobs)


if __name__ == "__main__":
    mcp.run()
