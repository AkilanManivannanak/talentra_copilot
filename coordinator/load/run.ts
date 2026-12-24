import { fork } from "node:child_process";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { createAgent } from "../server/agents.ts";
import { buildApp } from "../server/app.ts";
import { verifyAudit } from "../server/audit.ts";
import { startSession } from "../server/auth.ts";
import { openDb } from "../server/db.ts";
import { startWorker } from "../server/worker.ts";

/**
 * People and agents use the app at the same time while HubSpot is slow and sometimes says no.
 * It measures speed, then checks what matters more: each approved item was written once, and the log is intact.
 *   LOAD_DATABASE_URL=postgres://... npm run load     (an empty database; the test wipes it)
 */
const url = process.env.LOAD_DATABASE_URL;
if (!url) throw new Error("Set LOAD_DATABASE_URL to an empty Postgres database. The test wipes it.");
const SECONDS = Number(process.env.LOAD_SECONDS ?? 20);
const CLIENTS = Number(process.env.LOAD_CLIENTS ?? 40);
const BUDGET_MS = 500;

if (process.argv[2] === "serve") {
  // Its own process, so the clients do not compete with it for one thread.
  const env: Record<string, string> = { HUBSPOT_TOKEN: "load", HUBSPOT_URL: process.argv[3]! };
  const db = await openDb(url);
  const app = await buildApp({ db, env });
  await app.listen({ port: 0, host: "127.0.0.1" });
  env.APP_URL = `http://127.0.0.1:${(app.server.address() as AddressInfo).port}`;
  const stops = [startWorker(db, env, 200), startWorker(db, env, 200)];
  process.send!(env.APP_URL);
  process.on("message", () => void Promise.all(stops.map((s) => s())).then(() => app.close()).then(() => db.close()).then(() => process.exit(0)));
} else {
  const db = await openDb(url);
  if ((await db.query("select 1 from users where email not like '%@load.local' limit 1")).length) throw new Error("This database has real accounts in it, so the load test will not touch it.");
  await db.query("truncate users, sessions, candidates, interviewers, ai_calls, settings, audit, accounts, deals, follow_ups, crm_writes, agents, agent_tokens restart identity cascade");

  const notes = new Map<string, number>();
  let tasks = 0; let slowedDown = 0;
  const crm = createServer((request, response) => {
    let raw = "";
    request.on("data", (c) => (raw += c));
    request.on("end", () => setTimeout(() => {
      const send = (status: number, json: unknown) => response.writeHead(status, { "content-type": "application/json", ...(status === 429 ? { "retry-after": "1" } : {}) }).end(JSON.stringify(json));
      if (request.method === "POST" && Math.random() < 0.1) { slowedDown++; return send(429, {}); }
      if (request.url!.endsWith("/notes")) { const ref = raw.match(/ref (\d+)/)![1]!; notes.set(ref, (notes.get(ref) ?? 0) + 1); }
      if (request.url!.endsWith("/tasks")) tasks++;
      send(200, { id: "1", properties: { hs_next_step: "" } });
    }, 20 + Math.random() * 60));
  });
  await new Promise<void>((r) => crm.listen(0, "127.0.0.1", r));

  await db.query("insert into users (email, name, role) values ('a@load.local', 'Load', 'admin')");
  const user = { id: 1, email: "a@load.local", name: "Load", role: "admin" as const };
  const session = await startSession(db, 1);
  await db.query("insert into deals (hubspot_id, name, contact_email) select g::text, 'Deal ' || g, 'x@example.com' from generate_series(1, 20000) g");
  await db.query("update deals set open = false where id > 200"); // a realistic list, with a long tail of old deals
  const child = fork(fileURLToPath(import.meta.url), ["serve", `http://127.0.0.1:${(crm.address() as AddressInfo).port}`], { env: process.env });
  const base = await new Promise<string>((r) => child.once("message", (m) => r(m as string)));

  const agents: string[] = [];
  for (let i = 0; i < 40; i++) {
    const a = await createAgent(db, user, { name: `Agent ${i}`, scopes: ["deals:read"] });
    const answer = await fetch(`${base}/oauth/token`, { method: "POST", body: new URLSearchParams({ grant_type: "client_credentials", client_id: a.clientId, client_secret: a.clientSecret }) });
    agents.push(((await answer.json()) as { access_token: string }).access_token);
  }

  const times: Record<string, number[]> = {};
  let bad = 0; let limited = 0; let approved = 0; let nextDeal = 201; let nextAgent = 0;
  const hit = async (name: string, path: string, body?: object, bearer = session) => {
    const t = performance.now();
    const response = await fetch(base + path, { method: body ? "POST" : "GET", headers: { authorization: `Bearer ${bearer}`, accept: "application/json, text/event-stream", ...(body ? { "content-type": "application/json" } : {}) }, body: body && JSON.stringify(body) });
    const json = (await response.json()) as any;
    (times[name] ??= []).push(performance.now() - t);
    if (response.status === 429) limited++;
    else if (!response.ok) { bad++; if (bad < 5) console.error(name, response.status, json); }
    return json;
  };
  const started = Date.now();
  await Promise.all(Array.from({ length: CLIENTS }, async () => {
    while (Date.now() - started < SECONDS * 1000) {
      const dice = Math.random();
      if (dice < 0.6) await hit("list deals", "/api/deals");
      else if (dice < 0.85) await hit("agent tool call", "/mcp", { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "list_deals", arguments: {} } }, agents[nextAgent++ % agents.length]);
      else {
        const { id } = await hit("prepare follow-up", `/api/deals/${nextDeal++}/follow-up`, { callDate: "2027-01-05", notes: "We will send the form by Friday. Let's meet again on January 14." });
        const f = await hit("open follow-up", `/api/follow-ups/${id}`);
        await hit("approve", `/api/follow-ups/${id}/approve`, { version: f.version, seconds: 1, subject: f.subject, email: f.email, items: f.items.map((i: any, index: number) => ({ index, text: i.text, due: i.due })), sendTo: { hubspot: true, gmail: false } });
        approved++;
      }
    }
  }));
  const seconds = (Date.now() - started) / 1000;
  const drain = Date.now();
  const waiting = async () => (await db.query<{ n: number }>("select count(*)::int as n from crm_writes where status in ('queued', 'working')"))[0]!.n;
  const backlog = await waiting();
  while ((await waiting()) > 0 && Date.now() - drain < 300_000) await new Promise((r) => setTimeout(r, 250));
  const drained = (Date.now() - drain) / 1000;
  const statuses = await db.query("select status, count(*)::int as n from crm_writes group by status order by status");
  const log = await verifyAudit(db);
  child.send("stop");
  await new Promise((r) => child.once("exit", r));
  crm.close();
  await db.close();

  const at = (list: number[], q: number) => Math.round(list[Math.min(list.length - 1, Math.floor(list.length * q))]!);
  const total = Object.values(times).reduce((n, t) => n + t.length, 0);
  const speed = Object.fromEntries(Object.entries(times).map(([name, list]) => { list.sort((a, b) => a - b); return [name, { requests: list.length, p50: at(list, 0.5), p95: at(list, 0.95), p99: at(list, 0.99) }]; }));
  const repeated = [...notes.values()].filter((n) => n > 1).length;
  const report = { clients: CLIENTS, seconds: Math.round(seconds), requests: total, per_second: Math.round(total / seconds), errors: bad, rate_limited: limited, speed_ms: speed,
    hubspot: { approved, notes_written: notes.size, written_twice: repeated, tasks_written: tasks, refused_then_retried: slowedDown, backlog_at_end: backlog, seconds_to_clear: +drained.toFixed(1), statuses }, log };
  console.log(JSON.stringify(report, null, 2));
  const slow = Object.entries(speed).filter(([, s]) => s.p95 > BUDGET_MS).map(([name]) => name);
  const pass = bad === 0 && repeated === 0 && notes.size === approved && tasks === approved * 2 && log.brokenAt === null && slow.length === 0;
  console.log(pass ? "PASS" : `FAIL${slow.length ? `: p95 over ${BUDGET_MS} ms for ${slow.join(", ")}` : ""}`);
  process.exit(pass ? 0 : 1);
}
