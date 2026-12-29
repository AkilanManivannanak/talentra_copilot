# Coordinator

Agents that take routine work off a team, with a person making every decision:

- **Recruiting coordination:** reads a candidate's reply, prepares the booking or answer, and waits for approval.
- **After a sales call:** turns rough notes into a HubSpot update (note, tasks, next step) and a follow-up email.
- **Reviews:** checks invoices, answers support questions from help articles, and compares screening alerts, always showing the evidence.
- **Call prep:** turns past meeting notes and SEC filings into a one-page brief. Click any line to see the words it came from.

![A reply on the left with the deciding words marked, the prepared booking on the right](../docs/media/coordinator.png)

```bash
npm ci
npm run demo      # http://localhost:8787, invented people, no keys, no database to install
```

**It works like a desk.** Replies are letters in a tray, and sheets can be dragged around. Marker shows the words the agent relied on, and a thread ties each claim to its record. Nothing leaves until a person holds down the stamp. It works by keyboard, on a phone, and with motion turned off.

TypeScript, React, Node (Fastify) and Postgres. The demo runs on PGlite, which is Postgres compiled to WebAssembly, so both use the same SQL.

## What happens to a reply

| Step | Where |
|---|---|
| Quoted history is removed, so times we offered are not read as the candidate's choice | `server/interpret.ts` |
| Contact details are removed, then a model reads it. Its answer must fit the schema, quote the message exactly and point at a time that was offered, or it is thrown away | `server/llm.ts` |
| Rules read it too. If the two disagree, the reply is marked for a closer look | `server/agent.ts` |
| One next step is prepared: book, offer new times, close, or answer | `server/agent.ts` |
| **A person approves, edits, corrects or dismisses it** | `server/decide.ts` |
| A Gmail draft and a Google Calendar event are created, and the stage is updated in Talentra and Airtable | `server/connectors.ts` |

## After a sales call

![Items found in call notes, with the words each came from](../docs/media/deals.png)

| Step | Where |
|---|---|
| Open deals, the contact and the current next step are read from HubSpot | `server/hubspot.ts` |
| A model lists what each side promised, meetings, blockers and budget. An item stays only if its quote is really in the notes and it adds no numbers | `server/followup.ts` |
| Days are worked out in code from the words used ("by Friday"). A vague one is left for a person | `server/dates.ts` |
| The email is assembled from the checked items, not written freely | `server/followup.ts` |
| **A person ticks, edits and approves** | `server/followup.ts` |
| A Postgres-backed queue writes to HubSpot and creates a Gmail draft | `server/worker.ts` |

**When things go wrong:**

- HubSpot is busy: it waits and tries again.
- No answer after sending: it stops and asks a person to check, because trying again could create a second copy.
- Someone changed the next step in HubSpot meanwhile: their version stays.

**How well does it read?** 30 invented call notes with 50 things to find, written after the rules were frozen and scored once:

| Reader | Found | Correct | Wrong tasks |
|---|---|---|---|
| Rules only | 20% | 77% | 2 |
| Model with the same checks | not measured yet | | |

Rules alone miss most of it. They are a safety net, and this needs a model to be useful. To measure one, set the same keys as below and run `npm run eval:calls -- --model --write`.

## Reviews

![A screening alert: what was compared, what matched, and a decision that needs a reason](../docs/media/reviews.png)

| Kind | What it checks | What a person decides |
|---|---|---|
| **Invoice** (finance) | Known vendor, paid before, purchase order, money left on it, goods received, bank account on file | Approve for payment or hold. No money moves |
| **Support question** | Finds the help article that fits and answers in its exact sentences. Money back, legal, security, safety and upset messages always go to a person | Approve the reply or hand over |
| **Screening alert** (compliance) | Name, other names, date of birth and country against a sanctions list | Escalate, or close as a different person |

**Why it can be trusted:**

- Each check shows what was found next to the record it was compared with.
- Going against a warning needs a written reason, which is kept.
- Postgres refuses to approve the same invoice twice. An order's money cannot be used twice, even by two people at the same moment.
- Screening uses no model, so an examiner can repeat it and get the same answer. It never clears anyone by itself, and a missing birth date means "not enough to decide".

**How well does it work?** Invented cases, written after the rules were frozen and scored once (`eval/reviews.ts`):

| | Result | What matters most |
|---|---|---|
| 30 support messages, rules only | 77% handled correctly | 0 wrong answers. All 7 misses went to a person |
| 24 name pairs | 0 of 12 real matches missed | 2 of 12 different people sent to a person anyway |
| 10 invoices, 40 fields | 88% read correctly | 1 wrong value: a bank account read as the total, which the amount check stops |

One author wrote both the rules and the cases, so real ones will be harder. To score a model on the support messages: `npm run eval:reviews -- --model --write`.

## Other agents, over MCP

`/mcp` lets another AI agent use this app. Set `APP_URL` to turn it on, then add the agent under Results.

- **Its own identity.** Each agent has its own id and secret, and swaps them for a token that lasts 15 minutes (OAuth client credentials). Only hashes are stored. Removing access works at once.
- **Only what it was given.** Four permissions. An agent sees only the tools it may use.
- **It can propose, not decide.** There is no approve tool.
- **Everything is logged.** Every tool call, refused ones included, goes into the same hash-chained log as people's actions, without the text.

Tested with the official MCP client. It has no browser sign-in, so apps that only support that cannot connect.

## Who uses it

Results shows a table by week: how many people finished work, what they finished, and how much they approved without editing. Opening a page does not count.

## Under load

40 clients at once for 20 seconds on Postgres 16, against a stand-in HubSpot that is slow and refuses one write in ten. Client and server shared a 2-core machine:

| | p50 | p95 |
|---|---|---|
| List deals | 63 ms | 91 ms |
| Agent tool call | 155 ms | 207 ms |
| Prepare a follow-up (rules, no model) | 266 ms | 329 ms |
| Approve | 102 ms | 142 ms |

7,015 requests (348 a second), 0 errors. 817 follow-ups approved, 817 notes written, 0 written twice, log intact. The first run managed 146 a second and missed its 500 ms budget: two indexes were missing and the worker did one job at a time.

Repeat it with `LOAD_DATABASE_URL=postgres://... npm run load` on an empty database.

## Call prep

**Before a call** on any deal reads its notes from HubSpot first.

A line reaches the brief only if its quote is really in the source it names and every number in it is in that quote. The rest are removed, and the brief says how many. Without a model it quotes the sources directly.

SEC data comes from the SEC's public APIs. It stays off until you set `SEC_USER_AGENT`, because the SEC asks automated tools to identify themselves.

## Where people stay in control

- `approve()`, `approveFollowUp()` and `decide()` are the only code that books, changes a record, creates a message or settles a review. The MCP server has no approve tool.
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

**After more hard replies, on December 29.** Trying to fool the rules found bookings the candidate had not agreed to, such as "Friday works, but could we make it 30 minutes later?" and a weekday that did not match its date. Those now go to a person. The rules score 50% with 1 harmful suggestion on the same 50 emails, but one of them had already been seen when the fix was written, so the table keeps the earlier clean score. The model has not been run again since.

To compare models on the same emails, with prices per million tokens from the provider's page: `npm run eval -- --compare claude-haiku-5-5:0.10:0.50,claude-sonnet-5-6:2:10 --write`. It shows accuracy, harmful suggestions, cost per 1,000 replies and typical time.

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

`npm run mcp` starts a local MCP server for someone who already has the database address. For other agents, use `/mcp` above.

**HubSpot:** in HubSpot, open Development, Keys, Service keys and create one with read access to deals, contacts and companies, and write access to deals. Notes and tasks also need read and write access; HubSpot shows the exact permission if one is missing. Put it in `HUBSPOT_TOKEN`. Try it on a test account first.

**Hosting it:** [`DEPLOY.md`](DEPLOY.md) has the steps for Google Cloud Run.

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

- HubSpot, Google, Airtable and the SEC are tested against stand-in servers, not live accounts. Talentra was tested live.
- The screening list is typed in. Importing an official list, such as OFAC's, is not built, so this is not a compliance product.
- Approved support replies are copied by hand. No help desk is connected.
- Invoices are pasted as text. PDFs and scans are not read.
- Meeting notes are typed, pasted or sent by another agent.
- The Cloud Run steps have not been run end to end.
- The background check runs inside the app, so run one copy of it.
- No team has used this for real work yet.

## Tests

`npm test` runs 131 tests. Set `TEST_DATABASE_URL` to an empty Postgres database to run them on a real server, as CI does.
