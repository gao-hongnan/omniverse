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
    "One Python file, three requests, three replies. Read the JSON between an
    MCP client and an MCP server, and find out why isError: false can bring
    bad news."
myst:
    html_meta:
        "description lang=en":
            "How MCP works, message by message: run one Python file, read the
            JSON between an MCP client and server, and learn the three ways a
            call can fail."
        "keywords":
            "how MCP works, MCP protocol, JSON-RPC, tools/call, isError, MCP
            client, MCP host"
---

# How MCP Works: Read Every Message on the Wire

[![Twitter Handle](https://img.shields.io/badge/Twitter-@gaohongnan-blue?style=social&logo=twitter)](https://twitter.com/gaohongnan)
[![LinkedIn Profile](https://img.shields.io/badge/LinkedIn-@gaohongnan-blue?style=social&logo=linkedin)](https://linkedin.com/in/gao-hongnan)
[![GitHub Profile](https://img.shields.io/badge/GitHub-gao--hongnan-lightgrey?style=social&logo=github)](https://github.com/gao-hongnan)
![Tag](https://img.shields.io/badge/Tag-Structured_Musings-purple)
![Tag](https://img.shields.io/badge/Level-Beginner-green)

```{contents}
:local:
```

When an AI application uses a tool in another program, what do the two programs
say to each other? You can read descriptions of it, or you can look. This
chapter looks.

You run one Python file. It starts a small server, sends it three requests, and
prints both sides of the conversation. No model, no network and no library is
involved, so everything you see is the Model Context Protocol (MCP) itself.

The chapter is for anyone who can read Python. By the end you can read an MCP
message field by field and name the program that sent it. You can also sort a
failure into one of three kinds. The third kind is the surprising one: a call
that worked and brought back bad news.

```{admonition} Prerequisites
:class: note

You need Python 3.10 or later and the file `mcp_lab.py`. The
{doc}`series introduction <intro>` shows how to download it. No other chapter
comes before this one.
```

## What happens when you run it?

Guess first: how many requests does it take to use one tool?

```bash
python3 mcp_lab.py
```

```text
1. server/discover
Versions ['2026-07-28'] | Features ['tools']

2. tools/list
get_job | Required inputs ['job_id']

3. tools/call
{
  "job_id": "TR-1042",
  "status": "failed",
  "stage": "ocr",
  "error_code": "UPSTREAM_TIMEOUT",
  "at_utc": "2026-12-01T02:12:00Z"
}
```

The script sent three. Each one has a plain meaning:

| Request           | In plain words                                               |
| ----------------- | ------------------------------------------------------------ |
| `server/discover` | Which protocol versions do you speak, and what do you offer? |
| `tools/list`      | Which tools do you have, and what input does each one take?  |
| `tools/call`      | Run this tool with this input.                               |

Each request got one reply, and nothing else was said. The last reply says that
translation job `TR-1042` failed at the `ocr` stage, where the system reads text
from images.

## Who is talking to whom?

MCP names three roles. The model is not one of them.

```{figure} ./assets/mcp-boundaries.svg
---
name: mcp-boundaries
alt: A host application contains your code, a model library and an MCP client. MCP is only the arrow between the MCP client and the MCP server.
---

MCP is the blue arrow and nothing else. The model and the backend are reached in
other ways.
```

| Role                    | What it does                                                                                   | In this lab                             |
| ----------------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------- |
| Host                    | The application. It holds the conversation, decides what runs, and asks the user for approval. | `explore`, which always picks `get_job` |
| Client                  | The part of the host that speaks MCP. One client talks to exactly one server.                  | `rpc`, a function inside `explore`      |
| Server                  | Offers tools and runs them. It sees the requests it receives and nothing else.                 | `respond` and `serve`                   |
| Model (not an MCP role) | Suggests which tool to use. It talks to the host.                                              | Nobody. A line of Python chooses.       |

People often call a whole chat application "the MCP client". The difference
matters when the application uses two servers. It is then one host with two
clients, and neither server can see the requests that the other one receives.

Now look at the last row again. The model is missing, and every message is still
there. **The model talks to the host. It never speaks MCP.**

The function that does the work does not speak MCP either:

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/mcp_lab.py
:language: python
:pyobject: get_job
```

Keep your own servers this way. You can test a plain function without a client,
and you can change the protocol around it without touching it.

## What does one request look like?

Add `--wire` to print each message in full:

```bash
python3 mcp_lab.py --wire
```

The third request looks like this:

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "tools/call",
  "params": {
    "name": "get_job",
    "arguments": {
      "job_id": "TR-1042"
    },
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {},
      "io.modelcontextprotocol/clientInfo": {
        "name": "walkthrough",
        "version": "1.0"
      }
    }
  }
}
```

The outer layer is [JSON-RPC 2.0](https://www.jsonrpc.org/specification), a
small standard for calling a function in another program. You send an object
with a method name and an ID. You get an object back with the same ID. MCP
decides what goes inside.

| Field               | What it says                                                         | Who needs it                                  |
| ------------------- | -------------------------------------------------------------------- | --------------------------------------------- |
| `jsonrpc`           | This is a JSON-RPC 2.0 message.                                      | Both sides                                    |
| `id`                | "This is my request 3." The reply repeats the number.                | The client, to match the reply to the request |
| `method`            | What kind of request this is.                                        | The server, to choose the code to run         |
| `name`, `arguments` | Which tool to run, and with what input.                              | The tool                                      |
| `_meta`             | The protocol version, what the client can do, and who it says it is. | The server, before it does anything else      |

Two IDs sit close together here, and they have nothing to do with each other.
`3` numbers a message on this connection. `TR-1042` names a job in a database.
If you mix them up, no log file makes sense.

The `_meta` block is on **every** request, not only the first one. The server
therefore has nothing to remember between requests. That small decision has
large consequences, and {doc}`chapter 4 <04-stateless-mcp>` is about them.

```{dropdown} What exactly does the specification require?
-   Every request MUST carry `protocolVersion` and `clientCapabilities` in
    `_meta`. If either is missing, the server answers with error `-32602`.
-   `clientInfo` is a SHOULD. It is what the client says about itself, and
    nobody checks it. Never use it to decide what a caller may do.
-   A request ID is a string or an integer. It is never `null`.
-   Every result has a `resultType`. The value `complete` means that you have
    the answer. The value `input_required` means that the server has a question,
    which {doc}`chapter 4 <04-stateless-mcp>` covers.

Source:
[specification, base protocol](https://modelcontextprotocol.io/specification/2026-07-28/basic).
```

## What comes back?

Here is the reply to request 3, with the long line of text cut:

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "resultType": "complete",
    "_meta": {
      "io.modelcontextprotocol/serverInfo": {
        "name": "jobs",
        "version": "1.0"
      }
    },
    "isError": false,
    "content": [
      {
        "type": "text",
        "text": "{\"job_id\": \"TR-1042\", \"status\": \"failed\", ...}"
      }
    ],
    "structuredContent": {
      "job_id": "TR-1042",
      "status": "failed",
      "stage": "ocr",
      "error_code": "UPSTREAM_TIMEOUT",
      "at_utc": "2026-12-01T02:12:00Z"
    }
  }
}
```

Two of these fields seem to disagree. `isError` is `false`, and `status` is
`failed`. Both are right, because they answer different questions:

-   `isError` answers "Did the **tool** do its work?" Yes. It looked for the job
    and found it.
-   `status` answers "Did the **job** do its work?" No. It failed during `ocr`.

Suppose that you set `isError` to `true` to draw attention to the failed job.
The model would then read that the lookup had failed. It might try again or
apologize, although the answer is already in the reply.

The same data appears twice. `content` holds text that the host can pass to a
model. `structuredContent` holds JSON that a program can use without parsing
text.

## How many ways can a call fail?

The `--errors` option adds three requests that go wrong:

-   request 4 uses a method that does not exist, `tools/missing`
-   request 5 asks for a job that does not exist, `TR-9999`
-   request 6 asks for a tool that does not exist, `delete_job`

Before you run it, choose the one that a model could fix by itself.

```bash
python3 mcp_lab.py --errors
```

```text
4. tools/missing
Protocol error -32601 Method not found

5. tools/call
Tool error Job unavailable. Try TR-1042 or TR-1043.

6. tools/call
Protocol error -32602 Unknown tool
```

Together with request 3, you have now seen three kinds of bad news. To tell them
apart, ask **who can fix it**:

| Kind           | What the reply contains              | Example                       | Who can fix it                                |
| -------------- | ------------------------------------ | ----------------------------- | --------------------------------------------- |
| Protocol error | `error` with a code, and no `result` | `tools/missing`, `delete_job` | The programmer. The request itself was wrong. |
| Tool error     | `result` with `"isError": true`      | `TR-9999`                     | The model or the user. Another ID may work.   |
| Bad news       | `result` with `"isError": false`     | `TR-1042` has failed          | The people who run the translation jobs.      |

So the answer is request 5. The specification describes tool errors as
"actionable feedback that language models can use to self-correct". A protocol
error is usually a mistake in the client's code, and a model cannot repair that.

This difference also tells you how to write the message. The reader of a tool
error is a model, so name the next step: "Try TR-1042 or TR-1043."

This part of the server makes the decision:

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/mcp_lab.py
:language: python
:start-at: case "tools/call":
:end-before: case _:
:dedent: 8
```

## Do you need the discovery step?

Try to leave it out:

```bash
python3 mcp_lab.py --skip-discovery --job TR-1043
```

```text
2. tools/list
get_job | Required inputs ['job_id']

3. tools/call
{
  "job_id": "TR-1043",
  "status": "completed",
  "stage": "export",
  "error_code": null,
  "at_utc": "2026-12-01T02:13:00Z"
}
```

It still works. Every request already carries its protocol version, so the
server needs no introduction. A client calls `server/discover` when it wants to
know in advance what a server supports. A server must implement it. A client may
skip it.

## Your turn: be the client yourself

The server reads a line of JSON and writes a line of JSON. You can therefore
replace the client with `echo`. This request asks for an older protocol version:

```bash
echo '{"jsonrpc":"2.0","id":7,"method":"tools/list","params":{"_meta":{'\
'"io.modelcontextprotocol/protocolVersion":"2025-11-25",'\
'"io.modelcontextprotocol/clientCapabilities":{}}}}' |
  python3 mcp_lab.py --server | python3 -m json.tool
```

The last command, `json.tool`, only makes the reply easier to read. Before you
press Enter, predict three things:

1. Which `id` will the reply have?
2. Will it contain a `result` or an `error`?
3. What could the server add to help the client recover?

```{dropdown} Check your prediction
~~~json
{
    "jsonrpc": "2.0",
    "id": 7,
    "error": {
        "code": -32022,
        "message": "Unsupported protocol version",
        "data": {
            "requested": "2025-11-25",
            "supported": [
                "2026-07-28"
            ]
        }
    }
}
~~~

1. The ID is 7, because a reply repeats the ID of its request.
2. It is an `error`. The server cannot serve this request at all, so there is no
   tool result to report.
3. The server lists the versions that it does support. The client can pick one
   and send the request again. Change the version in the command to
   `2026-07-28`, and you get the list of tools.
```

```{dropdown} What if the message is not JSON at all?
~~~bash
echo 'this is not json' | python3 mcp_lab.py --server
~~~

~~~text
{"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}}
~~~

This reply has no `id`, because the server could not read one. Here MCP and
plain JSON-RPC 2.0 differ. JSON-RPC 2.0 says that the reply must contain
`"id": null`. The MCP schema allows only a string or an integer, so the field
has to be left out.

It is easy to send `null` here by mistake. To find such mistakes, check your
messages against the
[published JSON schema](https://modelcontextprotocol.io/specification/2026-07-28/schema).
That is a good test for any server that you write by hand.
```

## Summary

If I had to compress this chapter into a single sentence: **MCP is a numbered
exchange of JSON between a client and a server, and the first thing to find out
about bad news is which layer it comes from.**

-   A host contains one client for each server. The model talks to the host and
    never speaks MCP.
-   Every request carries an ID, a method, its input, and a `_meta` block with
    the protocol version.
-   A protocol error is for the programmer. A tool error is for the model. A
    failed job inside a successful reply is for the people who run the jobs.

Next,
{doc}`build the same server with the official Python SDK <02-mcp-server-python>`
and see how much of this code disappears. To test yourself first, try the
{ref}`questions about roles <mcp-skill-roles>`, the
{ref}`questions about messages <mcp-skill-messages>` and the
{ref}`questions about errors <mcp-skill-errors>`.

## References and Further Readings

```{admonition} References
:class: seealso

-   [MCP specification: architecture](https://modelcontextprotocol.io/specification/2026-07-28/architecture)
-   [MCP specification: base protocol](https://modelcontextprotocol.io/specification/2026-07-28/basic)
-   [MCP specification: tools and error handling](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
-   [JSON-RPC 2.0 specification](https://www.jsonrpc.org/specification)
```
