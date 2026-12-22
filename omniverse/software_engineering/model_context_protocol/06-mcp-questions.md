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
    "Sixteen questions, eight claims that sound right and are wrong, and one
    problem that needs everything. How well do you really understand MCP?"
myst:
    html_meta:
        "description lang=en":
            "MCP questions and answers with hints: test your grasp of the Model
            Context Protocol, from message IDs and errors to stateless servers
            and authorization."
        "keywords":
            "MCP questions and answers, MCP interview questions, Model Context
            Protocol quiz, MCP exercises"
---

# MCP Questions and Answers: Do You Really Understand It?

[![Twitter Handle](https://img.shields.io/badge/Twitter-@gaohongnan-blue?style=social&logo=twitter)](https://twitter.com/gaohongnan)
[![LinkedIn Profile](https://img.shields.io/badge/LinkedIn-@gaohongnan-blue?style=social&logo=linkedin)](https://linkedin.com/in/gao-hongnan)
[![GitHub Profile](https://img.shields.io/badge/GitHub-gao--hongnan-lightgrey?style=social&logo=github)](https://github.com/gao-hongnan)
![Tag](https://img.shields.io/badge/Tag-Structured_Musings-purple)
![Tag](https://img.shields.io/badge/Level-Intermediate-yellow)

```{contents}
:local:
:depth: 1
```

A good explanation of the Model Context Protocol (MCP) can leave you with the
feeling that you understand it. The feeling is not a test. A question is.

This page asks you questions in three steps. Five short ones find out where you
should start. Sixteen more, two for each of eight skills, make you predict,
explain and object. The final gives you eight claims that sound right and are
wrong, and one problem that needs everything at once.

The page is for readers of this series. It is also for people who already use
MCP and want to find their gaps before a design review or an interview.
Afterwards you know which ideas you can defend, and which chapter to open for
the others.

```{admonition} Prerequisites
:class: note

None. If you have not read the {doc}`series <intro>` yet, the first five
questions tell you which chapter to begin with.
```

## How do you use this page?

1. **Write your answer down before you open anything.** One or two sentences are
   enough. An answer that you only thought of always looks right afterwards.
2. **If you are stuck, open the narrower question.** It does not contain the
   answer. It asks for something smaller.
3. **Count an answer only if it contains the reason.** "Because it is safer" is
   not a reason.
4. **Give yourself a level for each skill**, and be strict:

| Level | What it means                                                    |
| ----- | ---------------------------------------------------------------- |
| 0     | I have never heard of this.                                      |
| 1     | I have heard of it.                                              |
| 2     | I can follow the answer when I read it.                          |
| 3     | I found the answer with the narrower question.                   |
| 4     | I answered without help, on two different days.                  |
| 5     | I can also defend the answer against an objection, and teach it. |

Some skills end on purpose with a question about an **earlier** skill.
Remembering something after you have moved on is the harder test.

## Where should you start?

Answer all five before you open the answers.

**A.** A tool replies with `"isError": false` and `"status": "failed"`. Is that
a bug in the server?

**B.** You move a server from stdio to HTTP. Which of these change: the names of
its tools, the input of its tools, the way credentials arrive, who starts the
server?

**C.** A model asks for a tool that the application never offered to it. What
happens next?

**D.** Two copies of a server share no memory. The first request reaches copy A,
and the second one reaches copy B. Why does that work under MCP revision
`2026-07-28`?

**E.** Your application does not show `delete_job` to ordinary users. What stops
an ordinary user from calling it?

```{dropdown} Answers, and where to begin
|     | Answer                                                                                               | If you missed it, begin with            |
| --- | ---------------------------------------------------------------------------------------------------- | --------------------------------------- |
| A   | No. The tool worked, and it reported that a job had failed.                                          | {doc}`Chapter 1 <01-how-mcp-works>`     |
| B   | Only the last two. The transport does not change what a tool is.                                     | {doc}`Chapter 2 <02-mcp-server-python>` |
| C   | The host refuses, if it checks before the call. A model can ask for anything.                        | {doc}`Chapter 3 <03-mcp-agent-loop>`    |
| D   | Every request carries the protocol version and the client's capabilities, so B needs nothing from A. | {doc}`Chapter 4 <04-stateless-mcp>`     |
| E   | Nothing, unless the server refuses. The user can write the request by hand.                          | {doc}`Chapter 5 <05-mcp-authorization>` |

If you gave the reason for all five, go straight to the sixteen questions. If
you missed two or more, read the chapters in order first.
```

(mcp-skill-roles)=

## Skill 1: Who plays which role?

**Question 1.** A colleague says, "Our chat application is the MCP client." What
is wrong with this sentence, and when does it start to matter?

```{dropdown} A narrower question
The application uses three MCP servers. How many clients does it contain?
```

```{dropdown} Answer
The application is the **host**. It contains one client for each server, so it
has three clients here.

The difference matters when you ask who can see what. Only the host sees the
whole conversation and all three servers. Each client talks to one server, and
no server sees the others.
```

```{dropdown} An objection: "Then the metrics server can never find out that the user asked about job TR-1042."
It can. A server does not see the conversation, but it sees the **arguments** of
every call that it receives. If the model writes "for job TR-1042" into an
argument, the metrics server has it. The host separates the servers only as well
as it checks what goes into the arguments.
```

**Question 2.** Take the language model out of the system. Which MCP messages
stop working?

```{dropdown} A narrower question
In chapter 1, who chose `get_job`?
```

```{dropdown} Answer
None of them. In chapter 1, a line of Python chose the tool, and every message
was there. The model talks to the host and never speaks MCP. The protocol starts
to work only after somebody has made the choice.
```

(mcp-skill-messages)=

## Skill 2: What is in a message?

**Question 3.** A log shows two open requests with `"id": 3` at the same moment.
Is that a bug?

```{dropdown} A narrower question
Who sent each of the two requests, and over which connection?
```

```{dropdown} Answer
Not necessarily. A request ID matches a reply to a request from **one sender**.
In chapter 3, the jobs client and the metrics client each sent a request 3, and
nothing went wrong.

It is a bug if one client has two open requests with the same ID. It could then
not tell which reply belongs to which request, and the specification forbids it.
```

**Question 4.** A server receives this message. What does it reply?

```json
{"jsonrpc": "2.0", "id": 7, "method": "tools/list", "params": {}}
```

```{dropdown} A narrower question
What must every request bring along, besides its method?
```

```{dropdown} Answer
A protocol error with ID 7 and code `-32602`. The `_meta` block is missing, and
with it the protocol version and the client's capabilities. The server may not
take them from an earlier request, so it cannot answer.

You can check this with the server from chapter 1:

~~~bash
echo '{"jsonrpc":"2.0","id":7,"method":"tools/list","params":{}}' |
  python3 mcp_lab.py --server | python3 -m json.tool
~~~

~~~json
{
    "jsonrpc": "2.0",
    "id": 7,
    "error": {
        "code": -32602,
        "message": "Missing or invalid clientCapabilities in params._meta"
    }
}
~~~
```

(mcp-skill-errors)=

## Skill 3: What kind of failure is this?

**Question 5.** Sort these events into protocol error, tool error and normal
result:

-   (a) The model sends the ID `1042` instead of `TR-1042`.
-   (b) The client sends the method `tools/missing`.
-   (c) The database behind the server does not answer.
-   (d) The job exists, and its status is `failed`.

```{dropdown} A narrower question
For each event, ask: could a model do something sensible with this information?
```

```{dropdown} Answer
-   (a) Tool error. The model can correct the ID and try again.
-   (b) Protocol error. Only the client's programmer can fix it.
-   (c) Tool error. The model can tell the user, or try again later.
-   (d) Normal result. The tool did its work, and the news is bad.
```

**Question 6.** A teammate proposes: "We return `isError: true` whenever a job
has failed. Then the model pays attention." What goes wrong?

```{dropdown} A narrower question
What does the model believe after it reads `isError: true`?
```

```{dropdown} Answer
It believes that the **lookup** failed. It may repeat the lookup, or tell the
user that the job cannot be found, although the reason for the failure is in the
reply. Your monitoring is wrong as well, because it counts healthy lookups as
errors.
```

```{dropdown} Looking back: how many clients does a host with three servers have, and which of them sees the whole conversation?
Three, and none of them. Only the host sees the whole conversation.
```

(mcp-skill-transports)=

## Skill 4: What does the transport change?

**Question 7.** Your server works when you start it in a terminal. When your
chat application launches it over stdio, it says that `JOBS_API_KEY` is missing.
The code is the same. What do you check first?

```{dropdown} A narrower question
Who starts the process now, and what does the process receive at that moment?
```

```{dropdown} Answer
The environment. In the terminal, the server inherits every variable of your
shell. Now the client starts it, and the official Python client passes on only a
few variables, such as `HOME` and `PATH`. Your key must be passed by name, with
`env`.
```

**Question 8.** The `Mcp-Name` header of a request says `get_job`. The body says
`delete_job`. Which one should the server believe?

```{dropdown} A narrower question
A gateway in front of the server reads only the header. What can a caller do if
the server believes the body?
```

```{dropdown} Answer
Neither. The server must refuse the request with status `400` and code `-32020`.
If it believed the body, a caller could show the gateway a harmless name and run
another tool. If it believed the header, every program that inspects the body
would be wrong about what ran.
```

```{dropdown} An objection: "Then leave the header out, and the problem is gone."
The problem would be gone, and so would the benefit. Every gateway would have to
parse the body of every request before it could route, log or block it. The
header saves that work. The check is the price.
```

(mcp-skill-state)=

## Skill 5: Where does the state live?

**Question 9.** "MCP is stateless, so nobody can build a shopping basket with
it." Find the flaw.

```{dropdown} A narrower question
What exactly is stateless: the protocol, or the application?
```

```{dropdown} Answer
Only the protocol. A server may store as much as it likes. It may not assume
that request 7 belongs with request 6. So it stores the basket under an ID, and
the client passes that ID with every call.
```

**Question 10.** An agent starts two helpers. They fill one shared basket, but
each needs its own browser. Why could a session not express this, and what can?

```{dropdown} A narrower question
Your only choice is "both helpers use the same session" or "each helper has its
own". What happens to the basket and to the browser in each case?
```

```{dropdown} Answer
A session is all or nothing. With one session, the helpers share the basket, but
they also fight over the browser. With two sessions, each has a browser, but the
basket is split.

Handles separate the two decisions. The agent gives both helpers the same
`basket_id` and gives each one its own `browser_id`.
```

```{dropdown} An objection: "Then anybody who learns the basket ID can empty the basket."
Only if the server treats the ID as proof. A server with a login must check on
every request that **this caller** may use this basket. A server without a login
has nothing else to check, so the ID itself must be impossible to guess and must
expire.
```

(mcp-skill-asking)=

## Skill 6: How does a server ask a question?

**Question 11.** Replica B asks, "Retry TR-1042?" While the user is thinking,
somebody restarts B. What is lost?

```{dropdown} A narrower question
After B has asked, what does B still remember, and who holds the rest?
```

```{dropdown} Answer
Nothing, if the replicas use a key that you configured. The client holds the
sealed state, and every replica with that key can continue until the state
expires.

If B invented its own key at startup, the restarted process has a different one.
It cannot open the state, and it replies `Invalid or expired requestState`.
```

**Question 12.** The state is encrypted. It is bound to the user and to the
tool's input, and it expires after ten minutes. The user clicks "Yes" twice. How
often does the job run?

```{dropdown} A narrower question
Is anything about the second request false?
```

```{dropdown} Answer
Twice, unless the server keeps a record. Both requests are genuine, come from
the right user and arrive in time. Encryption, binding and expiry cannot tell
the first from the second. The server has to record that the job was queued, and
check that record before it acts.
```

```{dropdown} An objection: "We already do that. We keep a Python set of the jobs that were queued."
With one process, that works. With two replicas, each has its own set, and the
second click may reach the other one. In chapter 4, both replicas then report
"run 1", so the output looks correct while the job runs twice. The record
belongs in a place that all replicas share.
```

```{dropdown} Looking back: a replica cannot open a state and replies with an error and the code -32602. Is that a protocol error or a tool error, and can the model fix it?
A protocol error, because the reply contains `error` and no `result`. The model
cannot fix it, because it never sees the state. The client can start the call
again from the beginning, and the server asks its question once more.
```

(mcp-skill-caching)=

## Skill 7: What may be reused, and which version is this?

**Question 13.** A reply contains `"ttlMs": 60000` and
`"cacheScope": "private"`. Ten seconds later, a shared gateway gives Alice's
stored reply to Bob. Which of the two fields did the gateway ignore?

```{dropdown} A narrower question
One field is about time and one is about people. Which is which?
```

```{dropdown} Answer
`cacheScope`. The reply was still fresh, so `ttlMs` was respected. But the reply
was made for Alice, and `private` means that it must not go to a caller with
another authorization.
```

```{dropdown} An objection: "So we mark the reply as private, and Alice's data is protected."
No. The field asks caches to behave. It is a label, not a lock, and nothing
stops a gateway that ignores it. Alice is protected by the checks of skill 8,
and by gateways that you trust.
```

**Question 14.** A client from 2025 opens with `initialize`. The server knows
only revision `2026-07-28`. What happens, and who can repair it?

```{dropdown} A narrower question
Which of the two programs is able to speak the other one's language?
```

```{dropdown} Answer
Neither, so the connection fails. The old client knows no other way to begin,
and the server has no `initialize`. Because the user may see only the error
message, the specification says that the server SHOULD name the versions it
supports. The server from chapter 1 does:

~~~json
{
    "jsonrpc": "2.0",
    "id": 1,
    "error": {
        "code": -32022,
        "message": "This server speaks only MCP 2026-07-28",
        "data": {
            "requested": "2025-11-25",
            "supported": [
                "2026-07-28"
            ]
        }
    }
}
~~~

One side has to learn both. The Python SDK's server answers old and new clients.
Its client tries `server/discover` first and falls back to `initialize`.
```

(mcp-skill-authorization)=

## Skill 8: Who may do what?

**Question 15.** Alice's token is genuine. It has not expired, and it contains
the scope `jobs:read`. The jobs server still answers `401`. Give one good
reason.

```{dropdown} A narrower question
Which server was the token issued for?
```

```{dropdown} Answer
It was issued for another server, for example for a calendar. If the jobs server
accepted it, then everybody who receives a token from Alice could use it here. A
token must name its audience, and the server must check that the audience is
itself.
```

**Question 16.** A tool takes the arguments `job_id` and `tenant`. Your
application always fills in `tenant` from the user who is signed in. Is that
safe?

```{dropdown} A narrower question
How can the server know that a request comes from your application?
```

```{dropdown} Answer
No. The server cannot know it. Anybody who can reach the server can send any
`tenant`, with or without your application. The server must take the tenant from
the verified token.

It gets worse if the model fills in the field. A document that the model reads
can then change what it writes.
```

```{dropdown} An objection: "Our server can only be reached from the company network."
Then everybody on that network, and every program on it, can read the jobs of
every tenant. A network answers the question "May this machine connect?" It does
not answer "Who is this user?"
```

```{dropdown} Looking back: why must the server check the token on every request, and not only on the first one?
Because no request may rely on an earlier one. The next request can also reach
another replica, which has never seen the first.
```

## Final, part 1: what is wrong with these claims?

Each claim sounds right, and each one is wrong. There is one for each skill.
Write one sentence per claim before you open the answers.

1. "The server decides which tool the model uses."
2. "The JSON-RPC ID tells the server which job is meant."
3. "HTTP status 200 means that the call worked."
4. "When we move to HTTP, we have to rewrite our tools."
5. "A stateless server must not use a database."
6. "An encrypted state can be used only once."
7. "A client must call `server/discover` before it does anything else."
8. "If a tool is not in the list, users cannot call it."

```{dropdown} Answers
1. The server offers tools. The model asks for one, and the host decides.
2. The ID matches a reply to a request. The job is named by the `job_id`
   argument.
3. Chapter 4 shows `200` next to a protocol error, and chapter 5 shows `200`
   next to a tool error. You have to read the body.
4. The tools stay as they are, and one line selects the transport. What you have
   to add is authorization.
5. Only the protocol is stateless. The server may store data. It may not depend
   on the previous request.
6. Encryption shows that the state is genuine. Only a shared record shows
   whether it was used before.
7. Clients may skip it, because every request carries its own version.
8. They can write the request themselves. The server has to refuse it.
```

## Final, part 2: trace one request from end to end

An engineer at Acme types this into a chat application:

> Retry TR-1042 if the OCR problem is over.

The application uses two MCP servers over HTTP. The `jobs` server runs as two
replicas, and the `metrics` server runs as one.

Write down everything that happens, from the question to the final answer. For
each step, name who acts and which ID is in use. Then mark the steps where
something could go wrong without any error message. About ten lines are enough.

```{dropdown} One good answer
1. The host sends the question and the list of allowed tools to the model.
2. The model asks for the timeout numbers, as `call_A`. The host checks the name
   and passes the request to its metrics client, which sends it under a request
   ID of its own.
3. The metrics server checks the token: is it valid, for this server, and good
   for reading?
4. The numbers come back with `"isError": false`. The host returns them under
   `call_A`. The model sees that the timeout rate is normal again. **Silent
   risk:** if the numbers were missing and the model read that as good news,
   nobody would notice.
5. The model asks for `retry_job` with `TR-1042`, as `call_B`. The host checks
   the name again.
6. The jobs client sends the request, and it reaches replica A. A checks the
   token, the scope for writing, and that `TR-1042` belongs to Acme. It takes
   "Acme" from the token.
7. A replies `input_required`, with a question and a sealed state, and keeps
   nothing.
8. The host asks the **engineer**, not the model. The engineer says yes.
9. The client sends the call again with a new request ID, the answer and the
   unchanged state. This time it reaches replica B. B checks the token again and
   opens the state with the shared key.
10. B records in the shared database that the job is queued, and only then
    confirms it. **Silent risk:** without that record, a second click runs the
    job twice, and both replies look fine.
11. The host returns the result under `call_B`. The model reports what the
    metrics show and that the job is queued. **Silent risk:** "queued" is not
    "completed", and the answer must not say so.
```

```{dropdown} How to score your answer
Give yourself one point for each of these:

1. The host decides and asks the user. The model only proposes.
2. IDs in the conversation and request IDs are kept apart.
3. Missing numbers are not read as good news, and "queued" is not read as
   "done".
4. The token travels with every HTTP request.
5. No step depends on which replica answers.
6. The answer goes back with a new request ID and the unchanged state, and the
   job is recorded in one shared place.
7. Nothing in your answer needs a handshake or a session. If you used a stored
   tool list, it was not another user's.
8. The server checks the owner of the job, and takes the caller's identity from
   the token.

Eight points mean that you can defend a design like this one. For every point
that you missed, go back to the skill with the same number.
```

## Keep your own skill map

Copy this table into your notes and fill it in:

| Skill                             | My level, 0 to 5 | What I got wrong | Read again                                                                |
| --------------------------------- | ---------------- | ---------------- | ------------------------------------------------------------------------- |
| 1. Roles                          |                  |                  | {doc}`Chapter 1 <01-how-mcp-works>`, {doc}`chapter 3 <03-mcp-agent-loop>` |
| 2. Messages and IDs               |                  |                  | {doc}`Chapter 1 <01-how-mcp-works>`, {doc}`chapter 3 <03-mcp-agent-loop>` |
| 3. Kinds of failure               |                  |                  | {doc}`Chapter 1 <01-how-mcp-works>`                                       |
| 4. Transports                     |                  |                  | {doc}`Chapter 2 <02-mcp-server-python>`                                   |
| 5. State and handles              |                  |                  | {doc}`Chapter 4 <04-stateless-mcp>`                                       |
| 6. Asking in the middle of a call |                  |                  | {doc}`Chapter 4 <04-stateless-mcp>`                                       |
| 7. Caching and versions           |                  |                  | {doc}`Chapter 4 <04-stateless-mcp>`                                       |
| 8. Authorization and trust        |                  |                  | {doc}`Chapter 5 <05-mcp-authorization>`                                   |

Raise a level only after you have answered without help on two different days.
Lower it when you miss a question that you once knew. You are finished when
every skill is at level 4.

## Summary

If I had to compress this page into a single sentence: **you understand MCP when
you can say, for any message, who sent it, what the receiver may assume, and who
is able to refuse.**

If one question surprised you, run the matching command from the
{doc}`series introduction <intro>` and look at the real messages once more. A
trace that you read yourself is easier to remember than an answer that you were
given.

## References and Further Readings

```{admonition} References
:class: seealso

-   [Model Context Protocol specification, revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28)
-   [Which client works with which server](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)
-   [MCP security best practices](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)
```
