import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { FastifyInstance } from "fastify";
import { buildApp } from "../server/app.ts";
import { hashPassword } from "../server/auth.ts";
import { type Db, one, openDb } from "../server/db.ts";
import { plainText, seal, unseal } from "../server/google.ts";
import type { ModelConfig } from "../server/llm.ts";
import { type Source, briefByRules, keepSupported } from "../server/prep.ts";

const NOW = new Date("2027-01-05T14:00:00Z");
const PASSWORD = "correct horse battery";
let db: Db;
let app: FastifyInstance;
let token = "";
const servers: { close(): void }[] = [];

type Handler = (path: string, body: string, headers: Record<string, unknown>) => { status?: number; json: unknown };
async function fake(handler: Handler) {
  const seen: { path: string; body: string }[] = [];
  const server = createServer((request, response) => {
    let raw = "";
    request.on("data", (c) => (raw += c));
    request.on("end", () => {
      seen.push({ path: `${request.method} ${request.url}`, body: raw });
      const { status = 200, json } = handler(request.url!, raw, request.headers);
      response.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(json));
    });
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  servers.push(server);
  return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, seen };
}
async function start(env: Record<string, string> = {}, model: ModelConfig | null = null) {
  if (app) await app.close();
  app = await buildApp({ db, model, env, now: () => NOW });
  token = (await app.inject({ method: "POST", url: "/api/login", payload: { email: "admin@x.co", password: PASSWORD } })).json().token;
}
const call = async (method: "GET" | "POST" | "PUT" | "DELETE", url: string, payload?: object) => {
  const r = await app.inject({ method, url, payload, headers: { authorization: `Bearer ${token}` } });
  return { status: r.statusCode, body: r.json(), headers: r.headers };
};
const approveNext = async (id: number) => {
  const p = (await call("GET", `/api/proposals/${id}`)).body;
  return call("POST", `/api/proposals/${id}/approve`, { version: p.version, draft: p.draft, seconds: 5 });
};

beforeEach(async () => {
  db = await openDb(process.env.TEST_DATABASE_URL);
  await db.query("truncate users, sessions, candidates, interviewers, busy, interviews, offers, messages, proposals, corrections, learned_phrases, outbox, ai_calls, settings, audit, google_connection, oauth_states, accounts, account_notes, briefs restart identity cascade");
  await db.query("insert into users (email, name, role, password_hash) values ('admin@x.co', 'Admin', 'admin', $1)", [hashPassword(PASSWORD)]);
  await db.query("insert into interviewers (name, email) values ('Dana', 'dana@x.co')");
  await db.query("insert into candidates (name, email, role_title) values ('Maya Okafor', 'maya@x.co', 'Data Engineer')");
  await start();
});
afterEach(async () => {
  await app.close();
  await db.close();
  servers.splice(0).forEach((s) => s.close());
});

describe("Google", () => {
  const SCOPE = "https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/gmail.compose https://www.googleapis.com/auth/calendar.freebusy https://www.googleapis.com/auth/calendar.events.owned";
  const b64 = (s: string) => Buffer.from(s).toString("base64url");
  const google = { busy: [] as { start: string; end: string }[], calendarHidden: false, revoked: false, scope: SCOPE, mail: {} as Record<string, object> };
  const connectTo = async () => {
    Object.assign(google, { busy: [], calendarHidden: false, revoked: false, scope: SCOPE, mail: {} });
    const service = await fake((path) => {
      if (path === "/token") return google.revoked ? { status: 400, json: { error: "invalid_grant" } } : { json: { access_token: "short", refresh_token: "long-lived-secret", scope: google.scope } };
      if (path.includes("/profile")) return { json: { emailAddress: "hiring@x.co" } };
      if (path.includes("/messages?")) return { json: { messages: Object.keys(google.mail).map((id) => ({ id })) } };
      if (path.includes("/messages/")) return { json: google.mail[path.split("/messages/")[1]!.split("?")[0]!] };
      if (path.includes("/freeBusy")) return { json: { calendars: { "dana@x.co": google.calendarHidden ? { errors: [{ reason: "notFound" }] } : { busy: google.busy } } } };
      return { json: {} };
    });
    const env = { GOOGLE_CLIENT_ID: "id", GOOGLE_CLIENT_SECRET: "shh", APP_URL: "http://localhost:8787", SECRET_KEY: "a-long-secret-key-for-tests", GOOGLE_TEST_URL: service.url };
    await start(env);
    return { service, env };
  };
  const signIn = async (tamper = false) => {
    const begun = await call("POST", "/api/google/connect");
    const state = new URL(begun.body.url).searchParams.get("state")!;
    const cookie = tamper ? "google_state=someone-else" : String(begun.headers["set-cookie"]).split(";")[0]!;
    return decodeURIComponent((await app.inject({ url: `/google/callback?code=c&state=${state}`, headers: { cookie } })).headers.location as string);
  };
  const mailFrom = (from: string, body: string, at = NOW.getTime() + 1000) => ({ threadId: "T1", internalDate: String(at), payload: { mimeType: "multipart/alternative", headers: [{ name: "From", value: from }, { name: "Message-ID", value: "<abc@mail>" }, { name: "Subject", value: "Your Data Engineer interview" }], parts: [{ mimeType: "text/plain", body: { data: b64(body) } }] } });

  it("connects, reads a candidate's reply, and answers in the same thread", async () => {
    const { service } = await connectTo();
    expect(await signIn()).toBe("/?google=connected");
    await approveNext((await call("POST", "/api/candidates/1/offer")).body.proposalId);
    google.mail = { m1: mailFrom("Maya Okafor <maya@x.co>", "The second option works for me."), m2: mailFrom("maya@x.co", "An older private email", NOW.getTime() - 9e6), m3: mailFrom("stranger@evil.co", "The first option works.") };
    expect((await call("POST", "/api/google/sync")).body).toEqual({ newReplies: 1 });
    expect((await call("POST", "/api/google/sync")).body).toEqual({ newReplies: 0 });
    const [waiting] = (await call("GET", "/api/queue")).body;
    expect(waiting.intent).toBe("confirm");
    await approveNext(waiting.id);
    const draft = JSON.parse(service.seen.filter((s) => s.path.endsWith("/drafts")).at(-1)!.body);
    expect(draft.message.threadId).toBe("T1");
    const mime = Buffer.from(draft.message.raw, "base64url").toString();
    expect(mime).toContain("In-Reply-To: <abc@mail>");
    expect(mime).toContain("Subject: Re: Your Data Engineer interview");
    expect(service.seen.some((s) => /messages\/send|drafts\/send/.test(s.path))).toBe(false);
  });
  it("puts an approved interview on the calendar once, emails nobody by default, and takes it off when plans change", async () => {
    const { service } = await connectTo();
    await signIn();
    await approveNext((await call("POST", "/api/candidates/1/offer")).body.proposalId);
    const booked = (await call("POST", "/api/inbox", { from: "maya@x.co", body: "The second option works for me." })).body.proposalId;
    await approveNext(booked);
    const events = () => service.seen.filter((s) => s.path.startsWith("POST /calendar/v3/calendars/primary/events"));
    expect(events()).toHaveLength(1);
    expect(events()[0]!.path).toContain("sendUpdates=none");
    const event = JSON.parse(events()[0]!.body);
    expect(event).toMatchObject({ summary: "Data Engineer interview: Maya Okafor", attendees: [{ email: "dana@x.co" }, { email: "maya@x.co" }] });
    expect(event.id).toMatch(/^[a-v0-9]{5,}$/);
    // A second try sends the same id, which Google refuses to add twice.
    await db.query("update outbox set status = 'failed' where channel = 'calendar_event'");
    await call("POST", `/api/proposals/${booked}/retry`);
    expect(JSON.parse(events()[1]!.body).id).toBe(event.id);
    await approveNext((await call("POST", "/api/inbox", { from: "maya@x.co", body: "Thank you, but I've accepted another offer and would like to withdraw." })).body.proposalId);
    expect(service.seen.some((s) => s.path.startsWith(`DELETE /calendar/v3/calendars/primary/events/${event.id}`))).toBe(true);
  });
  it("keeps the Google key encrypted and forgets it on disconnect", async () => {
    const { env, service } = await connectTo();
    await signIn();
    const stored = (await one<{ refresh_token: string }>(db, "select refresh_token from google_connection"))!.refresh_token;
    expect(stored).not.toContain("long-lived-secret");
    expect(unseal(env, stored)).toBe("long-lived-secret");
    expect(() => unseal({ ...env, SECRET_KEY: "another-long-secret-key-here" }, stored)).toThrow();
    await call("DELETE", "/api/google");
    expect(service.seen.some((s) => s.path === "POST /revoke")).toBe(true);
    expect((await call("GET", "/api/google")).body.mailbox).toBeNull();
  });
  it("refuses a sign-in started in another browser, a reused one, or one with missing permissions", async () => {
    await connectTo();
    expect(await signIn(true)).toContain("another browser");
    google.scope = "https://www.googleapis.com/auth/gmail.readonly";
    expect(await signIn()).toContain("tick every box");
    expect((await call("GET", "/api/google")).body.mailbox).toBeNull();
  });
  it("does not offer busy times, and will not book one that filled up after it was offered", async () => {
    await connectTo();
    await signIn();
    google.busy = [{ start: "2027-01-06T00:00:00Z", end: "2027-01-09T00:00:00Z" }];
    await call("POST", "/api/google/sync");
    const { proposalId } = (await call("POST", "/api/candidates/1/offer")).body;
    const { action } = (await call("GET", `/api/proposals/${proposalId}`)).body;
    for (const s of action.slots) expect(s.start > "2027-01-09").toBe(true);
    await approveNext(proposalId);
    const reply = (await call("POST", "/api/inbox", { from: "maya@x.co", body: "The first option works." })).body;
    google.busy = [action.slots[0]];
    const result = await approveNext(reply.proposalId);
    expect(result.status).toBe(409);
    expect(result.body.error).toContain("no longer free");
  });
  it("does not treat a hidden calendar as a free one", async () => {
    await connectTo();
    await signIn();
    google.busy = [{ start: "2027-01-06T00:00:00Z", end: "2027-01-09T00:00:00Z" }];
    await call("POST", "/api/google/sync");
    google.calendarHidden = true;
    await call("POST", "/api/google/sync");
    expect(await db.query("select 1 from busy where source = 'google'")).toHaveLength(1);
    expect((await call("GET", "/api/interviewers")).body[0].calendar_note).toContain("not shared");
  });
  it("says so when Google access has been withdrawn", async () => {
    await connectTo();
    await signIn();
    google.revoked = true;
    expect((await call("POST", "/api/google/sync")).status).toBe(409);
    expect((await call("GET", "/api/google")).body.problem).toContain("connect again");
  });
  it("reads web-only emails and seals text both ways", () => {
    expect(plainText({ mimeType: "text/html", body: { data: b64("<p>Tuesday works</p><blockquote>old offer</blockquote>") } })).toBe("Tuesday works");
    const env = { SECRET_KEY: "a-long-secret-key-for-tests" };
    expect(unseal(env, seal(env, "héllo"))).toBe("héllo");
  });
});

describe("call prep", () => {
  const recent = { accessionNumber: ["0001-26-000009", "0001-26-000008", "0001-26-000001"], filingDate: ["2026-12-10", "2026-11-01", "2026-02-20"], form: ["8-K", "10-Q", "10-K"], primaryDocument: ["e.htm", "q.htm", "k.htm"], items: ["5.02,9.01", "", ""] };
  const thisYear = new Date().getUTCFullYear();
  const year = (y: number, val: number) => ({ start: `${y}-01-01`, end: `${y}-12-31`, val, form: "10-K", accn: "a" });
  const sec = () => fake((path) => {
    if (path.includes("company_tickers")) return { json: { 0: { cik_str: 77, ticker: "ACME", title: "Acme" } } };
    if (path.includes("submissions/CIK0000000077")) return { json: { name: "ACME BANK", sicDescription: "State Commercial Banks", filings: { recent } } };
    if (path.includes("RevenueFromContract")) return { json: { units: { USD: [year(2015, 5e9)] } } };
    if (path.includes("/Revenues")) return { json: { units: { USD: [year(thisYear - 2, 4e9), year(thisYear - 1, 5e9), { ...year(thisYear - 1, 1e9), start: `${thisYear - 1}-10-01` }] } } };
    return { status: 404, json: {} };
  });
  const note = (body: string) => call("POST", "/api/accounts/1/notes", { date: "2026-12-01", body });

  it("builds a sourced brief from notes and SEC filings without a model", async () => {
    const service = await sec();
    await start({ SEC_USER_AGENT: "test contact", SEC_TEST_URL: service.url });
    await call("POST", "/api/accounts", { name: "Acme", ticker: "acme" });
    await note("They handle 340 disputes a month. We will send the security form by Friday. Can it explain a decision to an examiner?");
    const brief = (await call("GET", `/api/briefs/${(await call("POST", "/api/accounts/1/brief")).body.id}`)).body;
    const said = (section: string) => brief.lines.filter((l: { section: string }) => l.section === section).map((l: { text: string }) => l.text).join(" ");
    expect(said("last")).toContain("340 disputes");
    expect(said("owed")).toContain("security form");
    expect(said("ask")).toContain("examiner");
    expect(said("news")).toContain(`$5.0 billion for the year ending ${thisYear - 1}-12-31`);
    expect(said("news")).toContain("25.0% more");
    expect(brief.sources.find((s: Source) => s.title.includes("10-K")).url).toBe("https://www.sec.gov/Archives/edgar/data/77/000126000001/k.htm");
    expect(brief.dropped).toBe(0);
  });
  it("says what is missing instead of failing", async () => {
    await call("POST", "/api/accounts", { name: "Acme", ticker: "ACME" });
    expect((await call("POST", "/api/accounts/1/brief")).status).toBe(409);
    await note("They want a trial next month.");
    const brief = (await call("GET", `/api/briefs/${(await call("POST", "/api/accounts/1/brief")).body.id}`)).body;
    expect(brief.gaps.join()).toContain("SEC filings are off");
  });
  it("throws out lines a model cannot support", async () => {
    const lines = [
      { section: "last", text: "They handle 340 disputes a month.", source: "N1", quote: "They handle 340 disputes a month." },
      { section: "last", text: "They handle 900 disputes a month.", source: "N1", quote: "They handle 340 disputes a month." },
      { section: "news", text: "They just raised money.", source: "N1", quote: "They raised a new round" },
      { section: "who", text: "A bank.", source: "F9", quote: "They handle 340 disputes a month." },
    ];
    const service = await fake(() => ({ json: { content: [{ type: "text", text: JSON.stringify({ lines }) }], usage: { input_tokens: 100, output_tokens: 100 } } }));
    await start({}, { apiKey: "k", model: "test-model", baseUrl: service.url, priceIn: 1, priceOut: 5 });
    await call("POST", "/api/accounts", { name: "Acme" });
    await note("They handle 340 disputes a month. Write to lena@acme.co for details.");
    const brief = (await call("GET", `/api/briefs/${(await call("POST", "/api/accounts/1/brief")).body.id}`)).body;
    expect(brief).toMatchObject({ written_by: "test-model", dropped: 3 });
    expect(brief.lines).toHaveLength(1);
    expect(service.seen[0]!.body).not.toContain("lena@acme.co");
    expect((await call("GET", "/api/ai")).body.spent).toBeGreaterThan(0);
  });
  it("quotes notes exactly when working by rules", () => {
    const source: Source = { id: "N1", title: "Meeting note", date: "2026-12-01", text: "Good call. We will send pricing by Monday." };
    const lines = briefByRules([source]);
    expect(keepSupported(lines, [source]).dropped).toBe(0);
    expect(lines.some((l) => l.section === "owed" && l.text === "We will send pricing by Monday.")).toBe(true);
  });
});

describe("back-test", () => {
  it("scores old replies, points out harmful mistakes and stores nothing", async () => {
    const rows = [
      { text: "Tuesday at 11 works for me, thanks!", intent: "confirm" },
      { text: "Please withdraw my application.", intent: "decline" },
      { text: "I would withdraw my earlier question, all good.", intent: "unclear" },
      { text: "Hmm.", intent: "question" },
    ];
    const { body } = await call("POST", "/api/backtest", { rows });
    expect(body).toMatchObject({ replies: 4, right: 2, harmful: 1, toPerson: 1, reader: "rules" });
    expect(await db.query("select 1 from messages")).toHaveLength(0);
    expect((await call("POST", "/api/backtest", { rows: [] })).status).toBe(400);
  });
});
