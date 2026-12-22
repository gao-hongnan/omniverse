# /// script
# requires-python = ">=3.12"
# dependencies = ["mcp>=2.4,<3", "pytest>=8"]
# ///
"""Check that the lab still behaves the way the chapters say it does.

uv run test_lab.py

Each test runs a command from the chapters and looks for the lines they explain.
A failure after an SDK upgrade means that a chapter needs an edit.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from raw_http import serving

HERE = Path(__file__).parent


def run(*command: str, stdin: str = "") -> str:
    done = subprocess.run(
        [sys.executable, *command], cwd=HERE, input=stdin, capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_failed_job_is_a_successful_call() -> None:
    output = run("mcp_lab.py", "--wire")
    assert '"status": "failed"' in output
    assert '"isError": false' in output


def test_discovery_is_optional() -> None:
    output = run("mcp_lab.py", "--skip-discovery", "--job", "TR-1043")
    assert "server/discover" not in output
    assert '"status": "completed"' in output


def test_unreadable_message_gets_an_error_without_an_id() -> None:
    reply = json.loads(run("mcp_lab.py", "--server", stdin="this is not json\n"))
    assert reply == {"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}}


def test_old_client_is_told_which_version_to_use() -> None:
    old = {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "old", "version": "1"}}
    hello = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": old})
    error = json.loads(run("mcp_lab.py", "--server", stdin=hello + "\n"))["error"]
    assert error["code"] == -32022
    assert "2026-07-28" in error["message"]
    assert error["data"] == {"requested": "2025-11-25", "supported": ["2026-07-28"]}


def test_official_client_understands_the_hand_written_server() -> None:
    output = run("client.py", "mcp_lab.py --server")
    assert "Protocol  2026-07-28" in output
    assert "'status': 'failed'" in output
    assert "tool error: Job unavailable. Try TR-1042 or TR-1043." in output
    assert "protocol error -32602: Unknown tool" in output


def test_hand_written_client_understands_the_official_server() -> None:
    output = run("mcp_lab.py", "--errors", "--peer", f"{sys.executable} jobs_server.py")
    assert "Features ['prompts', 'resources', 'tools']" in output
    assert "Protocol error -32601 Method not found" in output
    # The specification asks for a protocol error here. SDK 2.4 sends a tool error.
    assert "Tool error Unknown tool: delete_job" in output


def test_transport_does_not_change_the_answers() -> None:
    over_stdio = run("client.py", "jobs_server.py")
    with serving(str(HERE / "jobs_server.py")) as (port,):
        over_http = run("client.py", f"http://127.0.0.1:{port}/mcp")
    assert over_stdio == over_http


@pytest.mark.parametrize(
    ("options", "ending"),
    [
        ([], "Nothing here says what caused the spike."),
        (["--without-metrics"], "I cannot say whether other jobs were affected."),
        (["--max-rounds", "1"], "I ran out of rounds (1) before I had an answer."),
    ],
)
def test_host_says_only_what_it_knows(options: list[str], ending: str) -> None:
    assert run("host.py", *options).rstrip().endswith(ending)


def test_two_connections_can_use_the_same_request_id() -> None:
    output = run("host.py")
    assert "jobs request 3" in output
    assert "metrics request 3" in output


def test_replicas() -> None:
    lines = [" ".join(line.split()) for line in run("replicas.py").splitlines()]
    assert "B tools/list, A's session 404 error -32600: Session not found" in lines
    assert lines.count("A retry_job + answer + state 200 error -32602: Invalid or expired requestState") == 1
    assert "A retry_job + answer + state 200 TR-1042 queued as run 1" in lines
    assert "A one character edited 200 error -32602: Invalid or expired requestState" in lines
    assert "A same state, another job 200 error -32602: Invalid or expired requestState" in lines
    assert "A exact same request again 200 TR-1042 queued as run 2" in lines


def test_tenants() -> None:
    lines = [" ".join(line.split()) for line in run("tenants.py").splitlines()]
    assert "nobody get_job TR-1042 401 Authentication required" in lines
    assert "Alice with a calendar token 401 Authentication required" in lines
    assert "Alice get_job TR-1042 200 failed at ocr" in lines
    # Not yours and not there must look the same, or the wording confirms the ID.
    refusal = "200 tool error: Job unavailable."
    assert f"Bob get_job TR-1042 {refusal}" in lines
    assert f"Bob get_job TR-9999 {refusal}" in lines
    assert "Bob get_job_naive TR-1042 for acme 200 failed at ocr" in lines


if __name__ == "__main__":
    # -c keeps the repository's own pytest settings, meant for omnivault, out of this.
    raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", "-c", os.devnull, "--rootdir", str(HERE), __file__]))
