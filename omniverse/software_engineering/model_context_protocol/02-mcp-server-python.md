---
jupytext:
    cell_metadata_filter: -all
    formats: md:myst
    text_representation:
        extension: .md
        format_name: myst
        format_version: 0.13
        jupytext_version: 1.11.5
mystnb:
    number_source_lines: true
kernelspec:
    display_name: Python 3
    language: python
    name: python3
og:description:
    "The tool stays the same. The server moves from your laptop to a URL. See
    which parts of an MCP server change, and which part of MCP the SDK writes
    for you."
myst:
    html_meta:
        "description lang=en":
            "Build an MCP server in Python with the official SDK, test it
            against a hand-written one, then move it from stdio to HTTP
            without changing a tool."
        "keywords":
            "MCP server Python, MCP Python SDK, MCPServer, stdio, Streamable
            HTTP, tools, resources, prompts"
---

# Build an MCP Server in Python, Then Swap the Transport

[![Twitter Handle](https://img.shields.io/badge/Twitter-@gaohongnan-blue?style=social&logo=twitter)](https://twitter.com/gaohongnan)
[![LinkedIn Profile](https://img.shields.io/badge/LinkedIn-@gaohongnan-blue?style=social&logo=linkedin)](https://linkedin.com/in/gao-hongnan)
[![GitHub Profile](https://img.shields.io/badge/GitHub-gao--hongnan-lightgrey?style=social&logo=github)](https://github.com/gao-hongnan)
![Tag](https://img.shields.io/badge/Tag-Structured_Musings-purple)
![Tag](https://img.shields.io/badge/Level-Beginner-green)

```{contents}
:local:
```

How much of the protocol code from {doc}`chapter 1 <01-how-mcp-works>` do you
have to write yourself? With the official Python SDK, none of it. You write a
typed function, and the SDK writes the messages.

That raises a better question. If you never see the messages, how do you know
that they are right? In this chapter you find out by testing. You connect the
official client to a hand-written server, and a hand-written client to the
official server. They understand each other, except in one place. Then you move
the server from your laptop to a URL and check which answers change.

The chapter is for Python programmers who want to build an MCP server and know
what it does on their behalf. Afterwards you can turn a function into a tool,
choose between stdio and HTTP, and deal with four surprises of the stdio
transport.

```{admonition} Prerequisites
:class: note

Read {doc}`How MCP works <01-how-mcp-works>` first. You need the whole lab
folder and [uv](https://docs.astral.sh/uv/getting-started/installation/), as the
{doc}`series introduction <intro>` describes. `uv run` installs what each script
needs, so the first run of a script takes longer.
```

## What does the SDK write for you?

Here is the whole `get_job` tool from `jobs_server.py`. It has no JSON-RPC, no
`_meta` and no error codes. `lookup` is the plain function from chapter 1.

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/jobs_server.py
:language: python
:start-at: JobId = Annotated
:end-at: return Job(**row)
```

Each part of that code turns into something that a client can see:

| You write                    | The client receives                                              |
| ---------------------------- | ---------------------------------------------------------------- |
| The function name, `get_job` | The tool's `name`                                                |
| The docstring                | The tool's `description`                                         |
| `job_id: JobId`              | `inputSchema`, with the pattern and the description from `Field` |
| `-> Job`                     | `outputSchema`, and later the `structuredContent` of each reply  |
| `raise ToolError("...")`     | `"isError": true` with your message                              |
| Any other exception          | `"isError": true` with the tool's name and no details            |

Two rows deserve a second look.

**The docstring is part of the interface.** A model reads it to decide whether
to use the tool. Write it for that reader: say what the tool does and what it
returns.

**Unexpected exceptions stay private.** An exception message can contain a
password or a file path. The SDK therefore sends only
`Error executing tool get_job` to the client, and writes the rest to the
server's log. When you want the model to read your message, raise `ToolError`.

You can check the table yourself. The hand-written client from chapter 1 can
launch any stdio server, and `--wire` prints what that server says:

```bash
python3 mcp_lab.py --wire --peer "uv run jobs_server.py"
```

```{dropdown} The tool definition that the SDK generated
~~~json
{
  "description": "Look up a translation job's status, stage, time and error code by ID.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "job_id": {
        "description": "Job ID, for example TR-1042.",
        "pattern": "^TR-[0-9]{4}$",
        "type": "string"
      }
    },
    "required": [
      "job_id"
    ]
  },
  "name": "get_job",
  "outputSchema": {
    "properties": {
      "job_id": {
        "type": "string"
      },
      "status": {
        "enum": [
          "completed",
          "failed"
        ],
        "type": "string"
      },
      "stage": {
        "type": "string"
      },
      "error_code": {
        "anyOf": [
          {
            "type": "string"
          },
          {
            "type": "null"
          }
        ]
      },
      "at_utc": {
        "type": "string"
      }
    },
    "required": [
      "job_id",
      "status",
      "stage",
      "error_code",
      "at_utc"
    ],
    "title": "Job",
    "type": "object"
  }
}
~~~
```

## Can two programs that never met work together?

The lab has two clients and two servers. One of each is written by hand from the
specification. The other two use the official SDK. Start with the official
client and give it each server in turn:

```bash
uv run client.py jobs_server.py          # the official server
uv run client.py "mcp_lab.py --server"   # the hand-written server
```

The first command prints this:

```text
Protocol  2026-07-28
Tools     ['get_job']
Resources ['runbook://ocr/timeouts']
Prompts   ['investigate']
get_job(TR-1042)     {'job_id': 'TR-1042', 'status': 'failed', 'stage': 'ocr', 'error_code': 'UPSTREAM_TIMEOUT', 'at_utc': '2026-12-01T02:12:00Z'}
get_job(TR-9999)     tool error: Error executing tool get_job: Job unavailable. Try TR-1042 or TR-1043.
get_job(1042)        tool error: Error executing tool get_job: 1 validation error for get_jobArguments job_id String should match pattern '^TR-[0-9]{4}$' [...]
delete_job(TR-1042)  tool error: Unknown tool: delete_job
```

The second command prints this:

```text
Protocol  2026-07-28
Tools     ['get_job']
get_job(TR-1042)     {'job_id': 'TR-1042', 'status': 'failed', 'stage': 'ocr', 'error_code': 'UPSTREAM_TIMEOUT', 'at_utc': '2026-12-01T02:12:00Z'}
get_job(TR-9999)     tool error: Job unavailable. Try TR-1042 or TR-1043.
get_job(1042)        tool error: Expected TR- followed by four digits.
delete_job(TR-1042)  protocol error -32602: Unknown tool
```

The same client works with both, although the two servers share no protocol
code. They share only a specification. The opposite pairing works too:

```bash
python3 mcp_lab.py --errors --peer "uv run jobs_server.py"
```

Now compare the last line of the two outputs. The wording of an error may
differ, but here the two servers disagree about the **kind** of failure.

```{admonition} Where the specification and the SDK disagree
:class: warning

The specification lists an unknown tool as a protocol error with code `-32602`.
Version 2.4.0 of the Python SDK reports it as a tool error instead. You saw the
second form in the first output.

A client that handles only one of the two misses the other. When you write a
client, handle both.
```

## What changes when the server moves to a URL?

So far the client started the server as a child process. It wrote to the
server's standard input and read from its standard output. MCP calls this way of
moving messages the **stdio transport**.

The other one is **Streamable HTTP**. Start the server yourself this time. It
prints nothing and waits.

```bash
uv run jobs_server.py --serve 8000
```

In a second terminal, give the client a URL in place of a file name:

```bash
uv run client.py http://127.0.0.1:8000/mcp
```

What do you expect to change in the output? Nothing does. It is identical to the
first output above. In the server, one line decides:

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/jobs_server.py
:language: python
:start-at: if __name__ == "__main__":
```

A transport moves messages. It does not change what they mean. What does change
is everything around the messages:

|                              | stdio                          | Streamable HTTP                       |
| ---------------------------- | ------------------------------ | ------------------------------------- |
| Who starts the server?       | The client, as a child process | Somebody else. It is already running. |
| Where does a request go?     | One line on standard input     | The body of one `POST` to one URL     |
| Who can reach it?            | The client that started it     | Everyone who can reach the URL        |
| How do credentials arrive?   | In the environment, at launch  | As a token in every request           |
| How do you cancel a request? | Send `notifications/cancelled` | Close the response                    |
| Where do logs go?            | Standard error                 | Wherever your service writes them     |

Which one do you need? Choose stdio when the tool works on the user's own
machine for that one user. Choose HTTP when several people share the server, or
when its data must stay in one place. In that case, read
{doc}`chapter 5 <05-mcp-authorization>` before you share the URL.

## Why does HTTP repeat the tool name in a header?

An HTTP request names the tool twice: once in the body, and once in a header
called `Mcp-Name`. The specification gives the reason. With the headers,
"intermediaries (load balancers, gateways, observability tooling) can route and
inspect requests without parsing the body."

But two copies of a fact can disagree. Suppose that a gateway allows `get_job`
and blocks `delete_job`. The gateway reads the header. The server reads the
body. Somebody sends a header that says `get_job` with a body that says
`delete_job`. What should the server do?

```bash
curl -si http://127.0.0.1:8000/mcp \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -H 'MCP-Protocol-Version: 2026-07-28' \
    -H 'Mcp-Method: tools/call' \
    -H 'Mcp-Name: get_job' \
    -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{
         "name":"delete_job","arguments":{"job_id":"TR-1042"},"_meta":{
         "io.modelcontextprotocol/protocolVersion":"2026-07-28",
         "io.modelcontextprotocol/clientCapabilities":{}}}}'
```

The reply, without the date, server and length headers:

```text
HTTP/1.1 400 Bad Request
content-type: application/json

{"jsonrpc":"2.0","id":3,"error":{"code":-32020,"message":"mcp-name header does not match the request body's 'name' parameter"}}
```

The server refuses. It does not pick a winner, because then the gateway and the
server could still act on different tools. You will see the same idea again:
when two parts of a system trust different copies of a fact, somebody can slip
between them.

## Should it be a tool, a resource or a prompt?

A server can offer three kinds of things. The difference between them is **who
decides** to use one:

| Kind     | Who decides                                  | In this server           |
| -------- | -------------------------------------------- | ------------------------ |
| Tool     | The model asks for it.                       | `get_job`                |
| Resource | The application adds it to the conversation. | `runbook://ocr/timeouts` |
| Prompt   | The user picks it, for example from a menu.  | `investigate`            |

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/jobs_server.py
:language: python
:start-at: "@mcp.resource"
:end-at: return f"Investigate
```

So the choice is not about the data. If the application must always show the
runbook next to a failed job, make the runbook a resource. A tool would leave
that decision to the model.

## Why does my stdio server hang or stay silent?

Expect four surprises when you work with stdio.

**The server seems to hang.** Run `uv run jobs_server.py` on its own and nothing
happens. The server is waiting for a client to write to its input. Press
**Ctrl+C** to stop it.

**A request that you pipe in gets no reply.** `echo` writes its text and closes
the pipe. A closed input tells a stdio server to shut down, and the SDK obeys
before your tool has finished. Let `cat` keep the pipe open, and press
**Ctrl+D** when you have the reply: `(echo '...'; cat) | uv run jobs_server.py`.

**An environment variable is missing.** On macOS and Linux, the official client
passes only `HOME`, `LOGNAME`, `PATH`, `SHELL`, `TERM` and `USER` to the server
that it launches. Your `JOBS_API_KEY` is not among them. Pass it on purpose:

```python
StdioServerParameters(command="uv", args=["run", "jobs_server.py"], env={"JOBS_API_KEY": key})
```

**A `print()` lands between the messages.** Standard output belongs to the
protocol, and the specification forbids a server to write anything else there.
While it serves, SDK 2.4 redirects stray output to standard error. Text that is
printed before or after that can still reach the client. Send your own messages
to standard error: `print("...", file=sys.stderr)`.

## Your turn: add a second tool

Add this function to `jobs_server.py`, below `get_job`:

```python
@mcp.tool()
def count_jobs(status: Literal["completed", "failed"]) -> int:
    """Count translation jobs that have the given status."""
    return sum(lookup(job_id)["status"] == status for job_id in ("TR-1042", "TR-1043"))
```

Before you run anything, write down your answers:

1. What does `inputSchema` say about `status`?
2. The function returns a bare number. What does `structuredContent` contain?
3. A client sends `"status": "broken"`. Does your function run?

For the first question, look at the reply to `tools/list`:

```bash
python3 mcp_lab.py --wire --peer "uv run jobs_server.py"
```

For the other two, send a call yourself. Press **Ctrl+D** when you have the
reply. Then change `failed` to `broken` and send it again.

```bash
(echo '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{'\
'"name":"count_jobs","arguments":{"status":"failed"},"_meta":{'\
'"io.modelcontextprotocol/protocolVersion":"2026-07-28",'\
'"io.modelcontextprotocol/clientCapabilities":{}}}}'; cat) |
  uv run jobs_server.py
```

```{dropdown} Check your answers
1. It says `"enum": ["completed", "failed"]`. The SDK turned `Literal` into a
   list of allowed values, so the model knows its options before it asks.
2. It contains `{"result": 1}`. The SDK wraps a bare value in an object with one
   field, `result`.
3. No. The SDK checks the input first. The client receives a tool error that
   says `Input should be 'completed' or 'failed'`, which a model can act on.
```

## Summary

If I had to compress this chapter into a single sentence: **you describe a tool
once, with a name, types and a docstring, and neither the other side's code nor
the transport changes what it means.**

-   The SDK builds the tool definition from your function. The docstring is
    written for the model.
-   A specification is tested by programs that share nothing else. All four
    pairings in the lab work. They differ in the wording of errors, and in how
    they report an unknown tool.
-   stdio and HTTP carry the same messages. They differ in who starts the
    server, who can reach it, and how credentials arrive.
-   Tools are chosen by the model, resources by the application, and prompts by
    the user.

Next, {doc}`put this server behind an agent loop <03-mcp-agent-loop>` and find
out who really makes the call. To test yourself first, try the
{ref}`questions about transports <mcp-skill-transports>`. If you want more
detail on the types used here, see the notes on
{doc}`Pydantic <../python/pydantic>`.

## References and Further Readings

```{admonition} References
:class: seealso

-   [MCP Python SDK documentation](https://py.sdk.modelcontextprotocol.io/)
-   [MCP specification: tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
-   [MCP specification: stdio transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)
-   [MCP specification: Streamable HTTP transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)
-   [uv guide: running scripts with dependencies](https://docs.astral.sh/uv/guides/scripts/)
```
