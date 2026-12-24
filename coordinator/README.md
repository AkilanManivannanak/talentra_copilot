# Coordinator

Two agents that take routine work off a team, with a person making every decision:

- **Recruiting coordination:** reads a candidate's reply, prepares the booking or answer, and waits for approval.
- **Call prep:** turns past meeting notes and SEC filings into a one-page brief. Click any line to see the words it came from.

![A reply on the left with the deciding words marked, the prepared booking on the right](../docs/media/coordinator.png)

```bash
npm ci
npm run demo      # http://localhost:8787, invented people, no keys, no database to install
```

TypeScript, React, Node (Fastify) and Postgres. The demo runs on PGlite, which is Postgres compiled to WebAssembly, so both use the same SQL.

## What happens to a reply

| Step | Where |
|---|---|
| Quoted history is removed, so times we offered are not read as the candidate's choice | `server/interpret.ts` |
| Contact details are removed, then a model reads it. Its answer must fit the schema, quote the message exactly and point at a time that was offered, or it is thrown away | `server/llm.ts` |
| Rules read it too. If the two disagree, the reply is marked for a closer look | `server/agent.ts` |
| One next step is prepared: book, offer new times, close, or answer | `server/agent.ts` |
| **A person approves, edits, corrects or dismisses it** | `server/decide.ts` |
| A Gmail draft is created, and the stage is updated in Talentra and Airtable | `server/connectors.ts` |

## Call prep

A line reaches the brief only if its quote is really in the source it names and every number in it is in that quote. The rest are removed, and the brief says how many. Without a model it quotes the sources directly.

SEC data comes from the SEC's public APIs. It stays off until you set `SEC_USER_AGENT`, because the SEC asks automated tools to identify themselves.

## Where people stay in control

- `approve()` is the only code that books, changes a stage or creates a message. The MCP server has no approve tool.
- The agent never makes up an answer. It leaves a gap, and a reply with a gap cannot be approved.
- If someone edits the reply so it no longer mentions the time being booked, approval is refused.
- Postgres itself refuses a double booking, even when two people approve at the same moment.
- Messages that try to instruct the system go straight to a person and never reach the model.
- Every action goes into a hash-chained log. The app says so if an entry was altered.

## How well does it read?

Measured on 50 replies written after the rules were frozen, and scored once:

| Reader | Read correctly | Harmful suggestions | Misses handed to a person |
|---|---|---|---|
| Rules only | 48% | 2 of 50 | 23 of 26 |
| **Claude Haiku 5.5 with the same checks** | **94%** | **0 of 50** | **3 of 3** |

"Harmful" means suggesting a booking or closing an application when the person did not say that. Nothing happens without approval, but these are the errors that matter.

The model run cost $0.0055 for all 50 replies, about $0.11 per 1,000. All three misses were questions or requests for another time that it read as something else, and none led to a booking. This is one run on a small set, so treat 94% as an estimate. Full output: [`eval/results.model.json`](eval/results.model.json).

**The first version of this test said 100%, and that was wrong.** The test replies had been written alongside the rules, and their wording had leaked in. A fresh set scored 42.5% with 5 harmful suggestions. The rules were then changed to suggest a booking only on a clear yes, and scored again on the new set above. Rules are the safety net here; the model does the reading.

**Before a team relies on it,** they can paste replies they already handled into Results and see what it would have done. Nothing is stored.

To repeat the model run: set `ANTHROPIC_API_KEY`, `AI_PRICE_IN` and `AI_PRICE_OUT`, then `npm run eval -- --model --write`.

The replies are invented, by one author. Real ones will differ.

## Running it for a team

```bash
cp .env.example .env                       # set DATABASE_URL; for Google see GOOGLE_SETUP.md
npm ci && npm run build
NEW_PASSWORD="a long passphrase" npm run user:add -- you@example.com "Your Name" admin
npm start
```

Roles: **viewer** looks, **coordinator** handles replies, **admin** also sets the AI budget, interviewers and settings.

**Time saved** stays blank until an admin enters how long a reply took before. It then counts only replies people handled in the app.

**AI spending** is recorded per call. At the monthly limit, or when switched off, the rules take over.

`npm run mcp` starts an MCP server that can list work and suggest times.

## Putting the demo online

It runs at **[talentra-copilot.onrender.com](https://talentra-copilot.onrender.com)**. The free server sleeps when idle, so the first load can take a minute. The public demo uses the rules only, with no model key, so strangers cannot spend it.

It needs a host that runs Node, so Streamlit Cloud will not work. On Render's free plan, create a Web Service from this repo:

| Field | Value |
|---|---|
| Root Directory | `coordinator` |
| Build Command | `npm ci --include=dev && npm run build` |
| Start Command | `npm run start:demo` |
| Instance Type | Free |
| Environment variable | `DEMO_DATABASE_URL` = a new, empty Postgres database, for example on Neon |

The separate database matters: the built-in one needs about 650 MB of memory, and the free plan has 512 MB. The demo wipes its database, so it refuses to start on one that holds anything else.

The demo is shared and has open sign-in. It holds invented people only, and refreshes when it goes quiet or the queue is empty.

## Not done yet

- Google, Airtable and the SEC are tested against stand-in servers, not live accounts. Talentra was tested live.
- Approved interviews are not written to Google Calendar. Download the calendar file instead.
- Meeting notes are typed or pasted. There is no CRM connection.
- The background check runs inside the app, so run one copy of it.
- No team has used this for real work yet.

## Tests

`npm test` runs 44 tests. Set `TEST_DATABASE_URL` to an empty Postgres database to run them on a real server, as CI does.
