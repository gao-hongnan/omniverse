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
    "A tool replies isError: false and status: failed, and both are right. Learn
    the Model Context Protocol by running it: five short chapters, one small lab
    and a page of questions."
myst:
    html_meta:
        "description lang=en":
            "MCP tutorial in Python: run a Model Context Protocol server, read
            every message, build an agent loop, then scale it and lock it down.
            No API key needed."
        "keywords":
            "MCP tutorial, Model Context Protocol, MCP server, Python, AI agents"
---

# MCP Tutorial: Learn the Model Context Protocol End to End

[![Twitter Handle](https://img.shields.io/badge/Twitter-@gaohongnan-blue?style=social&logo=twitter)](https://twitter.com/gaohongnan)
[![LinkedIn Profile](https://img.shields.io/badge/LinkedIn-@gaohongnan-blue?style=social&logo=linkedin)](https://linkedin.com/in/gao-hongnan)
[![GitHub Profile](https://img.shields.io/badge/GitHub-gao--hongnan-lightgrey?style=social&logo=github)](https://github.com/gao-hongnan)
![Tag](https://img.shields.io/badge/Tag-Structured_Musings-purple)
![Tag](https://img.shields.io/badge/Level-Beginner-green)

```{contents}
:local:
```

A translation job has failed. You ask a tool about it, and two lines of the
reply seem to disagree:

```text
"isError": false
"status": "failed"
```

Both lines are right. If you can explain why, you already have one of the
central ideas of the Model Context Protocol (MCP). If you can't yet, you are in
the right place.

This series takes MCP apart and puts it back together. You run a server written
in plain Python and read every message it sends. You rebuild it with the
official SDK, place it in an agent loop, and run two copies side by side. Then
you stop one user from reading another user's data. A page of questions at the
end checks what stayed with you.

The series is for people who can read Python. You need no experience with MCP,
agents or network protocols. Afterwards you can say what crosses the wire, and
find the part that is responsible when a call goes wrong. You can also judge
whether a server is safe to share.

## What is MCP, in one sentence?

MCP is an agreed set of messages between two programs: a **client** inside an AI
application and a **server** that offers it tools and data.

The messages are JSON. Two of them matter most. `tools/list` asks "What can you
do?" and `tools/call` says "Do this."

Why agree on messages at all? Without an agreement, every AI application needs
its own adapter for every service. With one, you write the server once, and any
application that speaks MCP can use it. Programming editors had the same problem
with programming languages. The
[Language Server Protocol](https://microsoft.github.io/language-server-protocol/)
solved it there, and the MCP specification names that protocol as an
inspiration.

It also helps to know what MCP is not:

-   **MCP is not the model.** The model never sends or receives an MCP message.
-   **MCP is not the agent.** It does not say how a tool is chosen, or when to
    stop.
-   **MCP is not a safety layer.** It carries a harmful request as faithfully as
    a harmless one.

{doc}`Chapter 3 <03-mcp-agent-loop>` shows the first two points in a running
agent, and {doc}`chapter 5 <05-mcp-authorization>` shows the third.

## Can you see it work in one minute?

You need Python 3.10 or later. There is no account, no API key and no library to
install.

```bash
curl -O https://raw.githubusercontent.com/gao-hongnan/omniverse/main/omnixamples/software_engineering/model_context_protocol/mcp_lab.py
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

The script started a second copy of itself as a server, sent it three requests
and printed the replies. {doc}`Chapter 1 <01-how-mcp-works>` opens those
messages and explains every field.

From chapter 2 on, you need the other files too. These commands download only
the lab folder, not the whole repository:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/gao-hongnan/omniverse.git
cd omniverse
git sparse-checkout set omnixamples/software_engineering/model_context_protocol
cd omnixamples/software_engineering/model_context_protocol
```

You also need [uv](https://docs.astral.sh/uv/getting-started/installation/). It
reads the dependencies listed at the top of each script and installs them in a
separate environment.

## What does each chapter answer?

One story runs through the whole series. Translation job `TR-1042` failed at
02:12. Why did it fail, and did other jobs have the same problem?

| Chapter                                            | The question                                        | You run                           | Afterwards you can                                                        |
| -------------------------------------------------- | --------------------------------------------------- | --------------------------------- | ------------------------------------------------------------------------- |
| {doc}`1. How MCP works <01-how-mcp-works>`         | What do the two programs say to each other?         | `python3 mcp_lab.py --wire`       | Read a message field by field, and sort a failure into one of three kinds |
| {doc}`2. Build a server <02-mcp-server-python>`    | How much of this do you write yourself?             | `uv run client.py jobs_server.py` | Turn a typed function into a tool, on a laptop or at a URL                |
| {doc}`3. The agent loop <03-mcp-agent-loop>`       | Who acts when "the model calls a tool"?             | `uv run host.py`                  | Follow one call through three IDs, and find the step that failed          |
| {doc}`4. Stateless MCP <04-stateless-mcp>`         | Which copy of a server must the next request reach? | `uv run replicas.py`              | Design a server that can run in more than one copy                        |
| {doc}`5. Authorization <05-mcp-authorization>`     | What stops Bob from reading Alice's job?            | `uv run tenants.py`               | List what a server must check on every request                            |
| {doc}`6. Questions and answers <06-mcp-questions>` | Do you really understand it?                        | Nothing. Use your memory.         | Defend each idea without notes                                            |

Read the chapters in order the first time. Each one uses words that the previous
one explained.

## How do you get the most out of it?

1. Before you run a command, write down what you expect to see. One line is
   enough.
2. Run the command and compare. A wrong prediction is useful, because it shows
   you which idea to look at.
3. After each chapter, answer the matching questions on the
   {doc}`questions page <06-mcp-questions>` without looking back.
4. Return to the questions you missed on another day.

## Which version of MCP is this?

-   MCP specification, revision `2026-07-28`
-   Official Python SDK, `mcp` 2.4.0
-   Checked on 2026-12-23, with outputs from runs on macOS

The revision matters more than usual. Before `2026-07-28`, every connection
opened with a handshake called `initialize`. That handshake is gone. If a
tutorial starts with `initialize`, it describes an earlier revision.
{doc}`Chapter 4 <04-stateless-mcp>` runs both versions next to each other and
shows why the change was made.

## What is left out?

The jobs are made up, the model is scripted, and the access tokens are a fixed
table. With these stand-ins you need no accounts, and every run prints the same
lines. Each chapter says what its stand-in hides.

The series does not cover deployment to a cloud provider, a real database, or a
connection to a live model.

## Start here

```{tableofcontents}

```

## References and Further Readings

```{admonition} References
:class: seealso

-   [Model Context Protocol specification, revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28)
-   [What changed in revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/changelog)
-   [MCP Python SDK documentation](https://py.sdk.modelcontextprotocol.io/)
-   [Source code of the lab](https://github.com/gao-hongnan/omniverse/tree/main/omnixamples/software_engineering/model_context_protocol)
```
