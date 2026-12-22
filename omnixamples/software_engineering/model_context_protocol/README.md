# MCP lab

The code behind the
[MCP tutorial](https://www.gaohongnan.com/software_engineering/model_context_protocol/intro.html)
on Omniverse. It covers MCP specification revision `2026-07-28` and version 2.4
of the official Python SDK. The data is made up. No script needs an API key.

## Run the lab

Chapter 1 needs only Python 3.10 or later:

```bash
python3 mcp_lab.py --wire
```

The other scripts need
[uv](https://docs.astral.sh/uv/getting-started/installation/), which reads the
dependencies at the top of each file and installs them in a separate
environment. Run every command from this folder, because the scripts import each
other.

| Chapter | Command                                                      | What it shows                                                    |
| ------- | ------------------------------------------------------------ | ---------------------------------------------------------------- |
| 1       | `python3 mcp_lab.py --wire`                                  | Every message between a client and a server                      |
| 1       | `python3 mcp_lab.py --errors`                                | Protocol errors and tool errors                                  |
| 2       | `uv run client.py jobs_server.py`                            | The official client and the official server                      |
| 2       | `uv run client.py "mcp_lab.py --server"`                     | The official client and the hand-written server                  |
| 2       | `python3 mcp_lab.py --errors --peer "uv run jobs_server.py"` | The hand-written client and the official server                  |
| 2       | `uv run jobs_server.py --serve 8000`                         | The same server at `http://127.0.0.1:8000/mcp`                   |
| 3       | `uv run host.py`                                             | An agent loop with two servers and a scripted model              |
| 4       | `uv run replicas.py`                                         | Two copies of one server, and requests that reach the wrong copy |
| 5       | `uv run tenants.py`                                          | Two users on one server, and one tool that leaks                 |

## Check the lab

```bash
uv run test_lab.py
```

The tests run the commands from the chapters and look for the lines that the
chapters explain. If a test fails after an SDK upgrade, a chapter needs an edit.

## Know the limits

-   `mcp_lab.py` handles one request at a time and only the methods that chapter
    1 needs. Use the SDK for a real server.
-   `host.py` contains a script in place of a model. It shows how the parts
    connect, not how well a model chooses.
-   `tenants.py` contains a fixed table of tokens in place of an authorization
    server. Its tool `get_job_naive` is unsafe on purpose.
