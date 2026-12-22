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
    "The model never calls the tool. It asks, and your program decides. Follow
    one agent run line by line, and see what happens when two results are
    swapped."
myst:
    html_meta:
        "description lang=en":
            "An LLM cannot call a tool. Trace one MCP agent loop step by step to
            see who does, how three different IDs fit together, and which step
            failed."
        "keywords":
            "MCP agent, agent loop, tool calling, tool use, MCP host, allowlist,
            LLM tools"
---

# MCP and the Agent Loop: Who Really Calls the Tool?

[![Twitter Handle](https://img.shields.io/badge/Twitter-@gaohongnan-blue?style=social&logo=twitter)](https://twitter.com/gaohongnan)
[![LinkedIn Profile](https://img.shields.io/badge/LinkedIn-@gaohongnan-blue?style=social&logo=linkedin)](https://linkedin.com/in/gao-hongnan)
[![GitHub Profile](https://img.shields.io/badge/GitHub-gao--hongnan-lightgrey?style=social&logo=github)](https://github.com/gao-hongnan)
![Tag](https://img.shields.io/badge/Tag-Structured_Musings-purple)
![Tag](https://img.shields.io/badge/Level-Intermediate-yellow)

```{contents}
:local:
```

"The model called a tool." The sentence is short, common and wrong. A language
model produces text. It cannot open a connection, start a process or run a
function. So who made the call?

To find out, you run a small agent with a real question to answer. Why did
translation job `TR-1042` fail, and did other jobs have the same problem? The
agent uses two MCP servers and prints every step that it takes. A script stands
in for the model, so you need no API key, and the trace is the same each time.

The chapter is for people who use agents, or want to build one, and want to know
where the control sits. Afterwards you can follow one tool call through three
different IDs. You can name the places where an application can refuse, and you
can find the step that failed when an agent gives a bad answer.

```{admonition} Prerequisites
:class: note

Read {doc}`How MCP works <01-how-mcp-works>` for the roles and the three kinds
of failure. {doc}`Chapter 2 <02-mcp-server-python>` explains the servers that
this agent uses.
```

## What does the agent do, step by step?

```bash
uv run host.py
```

The replies are long, so they are shortened here with `...`:

```text
Question: Why did TR-1042 fail, and did other jobs have the same problem?

Round 1
  model   asks for call_A: jobs__get_job {"job_id": "TR-1042"}
  client  sends    jobs request 3: tools/call get_job
  host    returns  call_A: {"job_id": "TR-1042", "status": "failed", "stage": "ocr", ...}

Round 2
  model   asks for call_B: metrics__get_ocr_timeouts {"start_utc": "2026-12-01T02:05:00Z", "end_utc": "2026-12-01T02:10:00Z"}
  model   asks for call_C: metrics__get_ocr_timeouts {"start_utc": "2026-12-01T02:10:00Z", "end_utc": "2026-12-01T02:15:00Z"}
  client  sends    metrics request 3: tools/call get_ocr_timeouts
  host    returns  call_B: {..., "ocr_jobs": 200, "timed_out": 2, "rate": 0.01}
  client  sends    metrics request 4: tools/call get_ocr_timeouts
  host    returns  call_C: {..., "ocr_jobs": 200, "timed_out": 18, "rate": 0.09}

Round 3
  model   answers
```

After the last round, the host prints the answer:

> TR-1042 failed during ocr at 02:12 UTC with UPSTREAM_TIMEOUT. In that
> five-minute window 18 of 200 OCR jobs timed out, up from 2 of 200 in the
> window before, so it was not only this job. Nothing here says what caused the
> spike.

Look at the first word of each line inside a round. The **model** only asks and
answers. The **client** sends. The **host** returns. It takes three parts to do
what people call one tool call.

## What can a model do on its own?

In the code, everything that a model can produce fits into two small types:

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/host.py
:language: python
:start-at: class ToolUse
:end-at: "tool_uses: tuple"
```

A reply is words, or requests for the host to consider. Neither one does
anything by itself. The loop around the model does the work:

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/host.py
:language: python
:pyobject: answer
```

1. The host sends the conversation and the list of tools to the model.
2. If the reply contains only words, the loop ends, and those words are the
   answer.
3. If the reply contains requests, the host decides about each one in
   `run_tool`.
4. The host adds every result to the conversation and starts the next round.
5. After `max_rounds`, the host stops, whatever the model wants.

An agent is this loop with a model inside. MCP is how the host reaches the
tools. The loop itself, with its limits and its refusals, is yours to write.

## Which ID belongs to what?

One tool call passes through three systems, and each one numbers things in its
own way.

```{figure} ./assets/mcp-three-ids.svg
---
name: mcp-three-ids
alt: A sequence diagram. The model asks the host for call_A, the host checks an allowlist and sends request 3 to the jobs server, and the server looks up TR-1042.
---

One tool call and its three IDs. Only the host sees all of them.
```

| ID          | Who creates it         | What it is for                                     | Who never sees it          |
| ----------- | ---------------------- | -------------------------------------------------- | -------------------------- |
| `call_A`    | The model's API        | To match a result to a request in the conversation | The MCP server             |
| `request 3` | The MCP client         | To match a reply to a message on one connection    | The model                  |
| `TR-1042`   | The translation system | To name the job                                    | Nobody. Everyone needs it. |

Look at the trace again. `jobs request 3` and `metrics request 3` both exist,
and that is fine. Each client counts on its own connection. Requests 1 and 2
were `server/discover` and `tools/list`.

What happens if the host mixes up two IDs? Suppose that it returns the result of
`call_B` as `call_C`, and the other way round. Nothing crashes. In this lab, the
final answer then says:

> In that five-minute window 2 of 200 OCR jobs timed out, up from 18 of 200 in
> the window before

The sentence is fluent, and it is wrong. If you write a host, test the pairing
of IDs. No error message points to this mistake.

## Where can the host say no?

There are two places. The first is the list of tools that the model gets to see:

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/host.py
:language: python
:pyobject: list_allowed
```

The second is the moment before the call:

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/host.py
:language: python
:pyobject: run_tool
```

Why check twice? A model can ask for a tool that it was never offered. It may
have read the name in a document, or in an earlier part of the conversation. The
list shapes what the model is likely to ask for. Only the second check decides
what runs.

`run_tool` is also the right place to ask the user. The specification says that
"there **SHOULD** always be a human in the loop with the ability to deny tool
invocations." This lab only reads data, so it does not ask.

The names in the trace show one more job of the host. The model asks for
`jobs__get_job`, but the client sends `get_job`. Tool names are unique only
within one server, so two servers can both offer a `get_job`. The host adds a
prefix for the model and removes it before the call.

## How do MCP fields reach a real model?

`list_allowed` returns each tool with the keys `name`, `description` and
`input_schema`, because Claude's API uses these names. Every provider has its
own, and the host has to translate:

| Step              | MCP                                       | Claude Messages API                                     | Amazon Bedrock Converse API                               |
| ----------------- | ----------------------------------------- | ------------------------------------------------------- | --------------------------------------------------------- |
| Offer a tool      | `name`, `description`, `inputSchema`      | `name`, `description`, `input_schema`                   | `toolSpec` with `name`, `description`, `inputSchema.json` |
| Ask for it        | (no message)                              | `tool_use` with `id`, `name`, `input`                   | `toolUse` with `toolUseId`, `name`, `input`               |
| Return the result | `content`, `structuredContent`, `isError` | `tool_result` with `tool_use_id`, `content`, `is_error` | `toolResult` with `toolUseId`, `content`, `status`        |

The middle row is the whole point of this chapter. When a model asks for a tool,
MCP has no message for it, because nothing has been sent to a server yet.

```{dropdown} Two traps when you connect a real model
**Names that are legal in MCP can be refused by the model's API.** MCP
recommends tool names of up to 128 characters, and it allows letters, digits,
`_`, `-` and `.`. Neither API in the table accepts a dot. Bedrock also stops at
64 characters, so a prefix can push a long name over its limit.

**Every request from the model needs a result, even if the tool failed.** The
Claude API expects one `tool_result` for each `tool_use`, directly in the next
message. If one is missing, the API answers with an error instead of a reply.
For that reason, `run_tool` turns tool errors and protocol errors into results
and does not raise them.

Sources:
[Claude: define tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools),
[Claude: handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls),
[Bedrock: ToolSpecification](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolSpecification.html).
```

## What if part of the evidence is missing?

Take the metrics server away. Before you run it, decide what an honest answer
would say.

```bash
uv run host.py --without-metrics
```

> TR-1042 failed during ocr at 02:12 UTC with UPSTREAM_TIMEOUT. I had no
> metrics, so I cannot say whether other jobs were affected.

Now give the loop too few rounds:

```bash
uv run host.py --max-rounds 1
```

> I ran out of rounds (1) before I had an answer.

Both answers say what is missing. The full answer in the first section is
careful in the same way. In the five minutes around `TR-1042`, 18 of 200 jobs
timed out, so the problem was wider than one job. The numbers do not say why,
and the answer admits that.

## Which step failed?

When an agent gives a bad answer, do not start with the model. Go through the
steps in order and stop at the first one that went wrong:

| Step                 | What to check                                         | A common cause                                                   |
| -------------------- | ----------------------------------------------------- | ---------------------------------------------------------------- |
| 1. Host to model     | Was the tool in the list that the model received?     | It is not on the allowlist, or the model's API refused its name. |
| 2. Model to host     | Did the model ask for the right tool?                 | The description is unclear.                                      |
| 3. Host to client    | Did the host pass the request on?                     | The name has no route, or the user said no.                      |
| 4. Client to server  | Did a `tools/call` go out, and did a reply come back? | A protocol error or a timeout.                                   |
| 5. Server to backend | Is `isError` true?                                    | A wrong ID, or a database that is down.                          |
| 6. Host to model     | Did each result go back under the right ID?           | Two results were swapped.                                        |

The trace from `host.py` prints steps 2, 4 and 6 for this reason. If you build a
host, log the same lines.

## What does the scripted model not prove?

It proves that the parts work together. It proves nothing about judgment. A real
model may choose another tool, ask for the wrong five minutes, or claim a cause
that the numbers do not support. You find that out by running it many times and
measuring the answers, not by reading a protocol.

To try a real model, replace `ScriptedModel` with a class that calls your
provider. The rest of the file uses only its `reply` method.

## Your turn: take a tool away

In `host.py`, empty the allowlist for the jobs server:

```python
ALLOWED = {"jobs": set(), "metrics": {"get_ocr_timeouts"}}
```

The scripted model does not look at its list for this tool, so it behaves like a
model that remembers a name. Predict three things:

1. Will the model still ask for `jobs__get_job`?
2. Will a request reach the jobs server?
3. What will the answer say?

```{dropdown} Check your prediction
~~~text
Round 1
  model   asks for call_A: jobs__get_job {"job_id": "TR-1042"}
  host    returns  call_A: {"error": "jobs__get_job is not available."}

Round 2
  model   answers

Answer: I could not look up the job. jobs__get_job is not available.
~~~

1. Yes. Nothing stops a model from asking.
2. No. There is no `client sends` line, so the request never left the host.
3. It says that the lookup failed, and why. The refusal went back to the model
   as a result under `call_A`, so the model could explain it.
```

## Summary

If I had to compress this chapter into a single sentence: **the model proposes,
the host decides, and the client makes the call.**

-   A model's reply is words, or requests. It has no effect until the host acts.
-   `call_A` belongs to the conversation, `request 3` to one connection, and
    `TR-1042` to the business. Only the host sees all three.
-   Hiding a tool from the model is a hint. The check before the call is the
    control.
-   When an answer is bad, look for the first step that failed.

This check protects you from the model. It does not protect the server from
somebody who writes their own client. {doc}`Chapter 5 <05-mcp-authorization>`
deals with that. First, {doc}`run two copies of a server <04-stateless-mcp>` and
see what breaks. The {ref}`questions about roles <mcp-skill-roles>` and
{ref}`about messages <mcp-skill-messages>` test what you read here.

## References and Further Readings

```{admonition} References
:class: seealso

-   [MCP specification: architecture](https://modelcontextprotocol.io/specification/2026-07-28/architecture)
-   [MCP specification: tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
-   [Claude documentation: handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)
-   [Amazon Bedrock documentation: client-side tool use](https://docs.aws.amazon.com/bedrock/latest/userguide/tool-use-client-side.html)
```
