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
    "Two copies of one server, and a request that reaches the wrong one. With
    sessions it fails, and without them it works. Run the experiment, then find
    the job that runs twice."
myst:
    html_meta:
        "description lang=en":
            "Stateless MCP explained by experiment: run two copies of a server,
            send requests to the wrong one, and see why the 2026-07-28 spec
            dropped sessions."
        "keywords":
            "stateless MCP, MCP session, Mcp-Session-Id, load balancer, MCP
            2026-07-28, elicitation, requestState"
---

# Stateless MCP: Where Did the Session Go?

[![Twitter Handle](https://img.shields.io/badge/Twitter-@gaohongnan-blue?style=social&logo=twitter)](https://twitter.com/gaohongnan)
[![LinkedIn Profile](https://img.shields.io/badge/LinkedIn-@gaohongnan-blue?style=social&logo=linkedin)](https://linkedin.com/in/gao-hongnan)
[![GitHub Profile](https://img.shields.io/badge/GitHub-gao--hongnan-lightgrey?style=social&logo=github)](https://github.com/gao-hongnan)
![Tag](https://img.shields.io/badge/Tag-Structured_Musings-purple)
![Tag](https://img.shields.io/badge/Level-Intermediate-yellow)

```{contents}
:local:
```

You start a second copy of your MCP server, and a load balancer spreads the
requests over the two. Which copy must the next request reach?

Before the `2026-07-28` revision of MCP, the answer was "the same one as last
time", because that copy kept your session in its memory. Now the answer is
"either one". In this chapter you run two copies of one server and send requests
to the wrong copy on purpose. You see what used to break, what works now, and
which problem is still yours to solve.

The chapter is for people who run MCP servers, and for everyone who wonders why
older tutorials start with a handshake. Afterwards you can design a server that
runs in several copies and let it ask the user a question in the middle of a
call. You can also explain what an encrypted state does not protect.

```{admonition} Prerequisites
:class: note

{doc}`Chapter 1 <01-how-mcp-works>` explains the `_meta` block, and
{doc}`chapter 2 <02-mcp-server-python>` explains the HTTP transport. Both return
here.
```

## What happens when a request reaches the wrong copy?

A **replica** is one running copy of a server. The script starts two of them, A
and B, as separate processes that share no memory. It plays the load balancer
and chooses a replica for every request.

```bash
uv run replicas.py
```

```text
1. The old protocol: a session lives in one replica's memory
   A  initialize                     200  ok
   B  tools/list, A's session        404  error -32600: Session not found
2. The new protocol: any replica can answer any request
   A  tools/list                     200  tools: retry_job
   B  retry_job                      200  asks: Retry TR-1042?
3. B asked, but the answer reaches A
   A  retry_job + answer + state     200  error -32602: Invalid or expired requestState
4. The same, with one key shared by both replicas
   A  retry_job + answer + state     200  TR-1042 queued as run 1
5. What the sealed state stops, and what it does not
   A  one character edited           200  error -32602: Invalid or expired requestState
   A  same state, another job        200  error -32602: Invalid or expired requestState
   A  exact same request again       200  TR-1042 queued as run 2
```

Each line shows the replica, the request, the HTTP status and the outcome. The
rest of the chapter goes through the five parts. The last line is the one to
worry about.

## Why did the old protocol need the same replica?

Look at part 1. Under the old protocol, a client introduced itself once, with
`initialize`. Replica A remembered the introduction and handed out a session ID.
The next request reached replica B, which has no such session. It answered
`404`.

There were two ways around this. A load balancer can send each client to the
same replica every time, which is called a **sticky session**. The proposal that
removed the handshake calls such solutions "complex and fragile". They can
spread the load unevenly, and a replica that fails takes its sessions with it.
The other way is a session store that all replicas share, which is one more
service to run.

A second problem went deeper. Nobody agreed on what a session was. The proposal
that removed sessions reports that some clients opened one "per tool call, some
per application launch, some per page load". A server author could not know
which of these a session would mean.

## Where is the information now?

The redesign asked what a server really had to remember, and found another home
for each item:

| What the server used to remember                      | Where it is now                                         |
| ----------------------------------------------------- | ------------------------------------------------------- |
| The protocol version and the client's capabilities    | In the `_meta` block of every request                   |
| Data that belongs together, such as a shopping basket | In your own storage, under an ID that the client passes |
| A question that waits for the user's answer           | In a sealed text that the client carries back           |

Part 2 shows the first row at work. A lists the tools, B runs one, and neither
was introduced to the client.

The specification puts the rule in one sentence: "A server processes each
request independently; no state should be inferred from previous requests, even
those on the same connection or stream."

**Stateless describes the protocol, not your application.** The jobs server
still needs a database. But it must be able to understand request 7 without
knowing what request 6 said.

## How does a server keep a shopping basket without a session?

It gives the basket an ID and lets the client pass that ID. The specification
calls such an ID a **handle**, and uses this example:

```text
create_basket()                                 returns basket_id "bsk_a1b2c3"
add_item(basket_id="bsk_a1b2c3", sku="...")     uses it as an ordinary argument
```

The basket is in the server's storage, so every replica can find it. The ID
travels in plain sight, so the model can see it too, and that turns out to be
useful. Suppose that an agent starts two helpers. They must fill **one** basket,
but each needs **its own** browser window. With a session, both things were
shared or neither was. With handles, the agent gives both helpers the same
`basket_id` and two different `browser_id` values.

A visible ID needs one warning. In the specification's words, "a handle is a
name, not a capability." The server must still check that this caller may use
this basket. {doc}`Chapter 5 <05-mcp-authorization>` shows how.

## How can a server ask a question in the middle of a call?

`retry_job` runs a failed job again, so it must ask the user first. In the SDK,
the tool declares that it needs an answer:

```{literalinclude} ../../../omnixamples/software_engineering/model_context_protocol/replicas.py
:language: python
:start-at: class Confirm
:end-at: queued as run
```

Under the old protocol, the server kept the call open, sent a request of its own
to the client, and waited. The answer had to come back to the same replica. Now
the server **ends** the call with a question. B sends this reply, shown here
with a shortened state and without its `_meta` block:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "inputRequests": {
      "__main__:ask_first": {
        "method": "elicitation/create",
        "params": {
          "message": "Retry TR-1042?",
          "mode": "form",
          "requestedSchema": {
            "properties": {"confirm": {"title": "Confirm", "type": "boolean"}},
            "required": ["confirm"],
            "type": "object"
          }
        }
      }
    },
    "requestState": "v1.xIYbnCJpzhMHhxIt3K3Hk...",
    "resultType": "input_required"
  }
}
```

Request 1 is now finished, and B keeps nothing. Everything that a replica needs
to continue is inside `requestState`, which the client cannot read. The client
asks the user. Then it sends the **same call again** with a new ID, the answer,
and the unchanged state:

```{figure} ./assets/mcp-ask-mid-call.svg
---
name: mcp-ask-mid-call
alt: The client calls retry_job on replica B, which replies with a question and a sealed state. The user says yes. The client sends a second request to replica A, which opens the state and runs the job.
---

B asks and A continues. Neither replica remembers anything about the other
request.
```

## Why did replica A refuse the answer at first?

Compare parts 3 and 4. In part 3, the answer reaches A, and A replies
`Invalid or expired requestState`. The state is encrypted. Nobody configured a
key, so each replica invented its own when it started, and A cannot open what B
sealed.

In part 4, both replicas receive the same key, and the job runs:

```python
request_state_security=RequestStateSecurity(keys=[KEY])
```

You cannot find this mistake with one replica, because one process always knows
its own key. With two replicas and evenly spread requests, about half of the
answers fail. Test with two.

## What does the sealed state protect, and what does it not?

Part 5 attacks the state in three ways:

| Attempt                     | Result                 | Why                                                            |
| --------------------------- | ---------------------- | -------------------------------------------------------------- |
| Change one character        | Refused                | The seal is broken.                                            |
| Use the state for `TR-1043` | Refused                | The state is bound to the tool and its input.                  |
| Send the same request again | **The job runs again** | Nothing about the request is false. It is only the second one. |

A seal proves that a message is genuine. It does not prove that the message is
new. The specification says so directly. The protections "do not by themselves
guarantee single-use", and a server that needs single use must "enforce that
invariant server-side".

A repeated request is not an exotic attack. A user clicks twice. A connection
drops, and the client sends the request again. Each time, the server receives a
perfect copy.

## What may a client keep, and for whom?

A client can avoid asking the same question again and again. Two fields in the
reply control that. You saw both in {doc}`chapter 1 <01-how-mcp-works>` in the
replies to `server/discover` and `tools/list`:

-   `ttlMs` says **for how long** a stored reply counts as fresh. The lab says
    `60000`, which is one minute.
-   `cacheScope` says **for whom**. With `private`, a stored reply must not go
    to a caller with another authorization. With `public`, it may go to anyone.

The SDK's defaults are `0` and `private`: keep nothing, share nothing. These
defaults are always safe. Choose `public` only if every caller would receive the
same reply.

## What did the change cost?

-   **Longer requests.** A `tools/call` in this lab has 317 characters, and 199
    of them are `_meta`. The old protocol sent that information once.
-   **A break with old clients.** A client that knows only `initialize` cannot
    talk to a server that knows only `2026-07-28`. All that its user may see is
    the error message, so that message should name the supported version. The
    Python SDK's server answers both kinds of client, and that is how part 1 of
    the lab could run.
-   **A key to manage.** All replicas need the same secret, and you must be able
    to replace it.
-   **Single use is your job.** The protocol does not help you with part 5.

Is it worth it? For one process on one laptop, you gain little. If you run two
replicas, or restart a server while people use it, you gain a lot. No replica is
special, and a restart loses nothing that the protocol needs.

## Your turn: make the replay harmless

Change `retry_job` in `replicas.py` so that it remembers what it has queued:

```python
queued: set[str] = set()


@mcp.tool()
def retry_job(job_id: str, answer: Annotated[Confirm, Resolve(ask_first)]) -> str:
    """Run a failed job again, after asking the user."""
    if not answer.confirm:
        return f"{job_id} left alone"
    if job_id in queued:
        return f"{job_id} is already queued"
    queued.add(job_id)
    return f"{job_id} queued as run {next(runs)}"
```

Then add one line at the end of `main`, so that the same request also reaches B:

```python
        show("B", "exact same request, on B", retry(b, **yes))
```

What will A answer the second time? What will B answer? And how often will the
job run?

```{dropdown} Check your prediction
~~~text
   A  exact same request again       200  TR-1042 is already queued
   B  exact same request, on B       200  TR-1042 queued as run 1
~~~

A refuses, as intended. B says "run 1", which looks fine and is not. It is
**B's** run 1. Each process has its own `queued` and its own `runs`, so the job
runs twice, and no line in the output complains.

A set in memory is a session by another name: it works only if the request
reaches the right replica. The record has to be where every replica can see it.
```

```{dropdown} What does a correct version look like?
Let the database decide who wins:

~~~python
def claim(job_id: str) -> bool:
    """Move the job from failed to queued. The database lets only one caller win."""
    sql = "UPDATE jobs SET status = 'queued' WHERE job_id = ? AND status = 'failed'"
    with sqlite3.connect("jobs.sqlite") as db:
        return db.execute(sql, (job_id,)).rowcount == 1
~~~

Replace the check against `queued` with `if not claim(job_id):`, and delete the
two other lines that use `queued`. With this version and a small `jobs` table,
the same two requests give:

~~~text
   A  exact same request again       200  TR-1042 is already queued
   B  exact same request, on B       200  TR-1042 is already queued
~~~

The check and the change happen in one statement. If you first read the status
and then write it, two replicas can both read `failed`.

One gap is left. Suppose that the job runs, fails a second time, and the old
"yes" arrives once more before the state expires. The status is `failed` again,
so the old answer starts a third run that nobody approved. To close the gap, put
an attempt number into the question and into the `WHERE` clause.
```

## Summary

If I had to compress this chapter into a single sentence: **every request brings
what the server needs to understand it, so any replica can answer, and whatever
must happen only once has to be recorded where all replicas can see it.**

-   Sessions tied a client to one replica, and nobody agreed on what they meant.
-   Version and capabilities travel in `_meta`. Your own data travels as an ID
    that you must still check.
-   A server asks a question by ending the call. The client sends the call again
    with the answer and the sealed state.
-   A seal proves that a request is genuine, not that it is new.

Next, {doc}`put a lock on the server <05-mcp-authorization>`. To test yourself
first, try the {ref}`questions about state <mcp-skill-state>`,
{ref}`about asking mid-call <mcp-skill-asking>` and
{ref}`about caching and versions <mcp-skill-caching>`. If you want to know how
two threads in **one** process can make the same mistake, read
{doc}`Locks for thread safety <../concurrency_parallelism_asynchronous/insights/locks_for_thread_safety>`.

## References and Further Readings

```{admonition} References
:class: seealso

-   [MCP specification: multi round-trip requests](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)
-   [MCP specification: stateful tools and handles](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
-   [MCP specification: caching](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching)
-   [SEP-2575: Make MCP stateless](https://modelcontextprotocol.io/seps/2575-stateless-mcp),
    the proposal that removed the handshake
-   [SEP-2567: Sessionless MCP](https://modelcontextprotocol.io/seps/2567-sessionless-mcp),
    the proposal that removed sessions
-   [SEP-2322: Multi round-trip requests](https://modelcontextprotocol.io/seps/2322-MRTR),
    the proposal behind `input_required`
-   [The old handshake, in revision 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)
```
