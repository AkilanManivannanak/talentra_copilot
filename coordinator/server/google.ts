import { createCipheriv, createDecipheriv, createHash, randomBytes, scryptSync } from "node:crypto";
import { UserError, receive } from "./agent.ts";
import { audit } from "./audit.ts";
import { type Db, type Queryable, one } from "./db.ts";
import type { ModelConfig } from "./llm.ts";

export type Env = Record<string, string | undefined>;

/** Read mail, write drafts, see when people are busy, and manage events on the mailbox's own calendar. */
const SCOPES = [
  "https://www.googleapis.com/auth/gmail.readonly",
  "https://www.googleapis.com/auth/gmail.compose",
  "https://www.googleapis.com/auth/calendar.freebusy",
  "https://www.googleapis.com/auth/calendar.events.owned",
];
const sha = (value: string) => createHash("sha256").update(value).digest("hex");
const host = (env: Env, real: string) => env.GOOGLE_TEST_URL ?? real;

export const googleReady = (env: Env) => Boolean(env.GOOGLE_CLIENT_ID && env.GOOGLE_CLIENT_SECRET && env.APP_URL && (env.SECRET_KEY?.length ?? 0) >= 24);
const redirectUri = (env: Env) => `${env.APP_URL!.replace(/\/$/, "")}/google/callback`;

const key = (env: Env) => scryptSync(env.SECRET_KEY!, "talentra-google", 32);
export function seal(env: Env, text: string): string {
  const iv = randomBytes(12);
  const cipher = createCipheriv("aes-256-gcm", key(env), iv);
  const body = Buffer.concat([cipher.update(text, "utf8"), cipher.final()]);
  return Buffer.concat([iv, cipher.getAuthTag(), body]).toString("base64");
}
export function unseal(env: Env, sealed: string): string {
  const raw = Buffer.from(sealed, "base64");
  const decipher = createDecipheriv("aes-256-gcm", key(env), raw.subarray(0, 12));
  decipher.setAuthTag(raw.subarray(12, 28));
  return Buffer.concat([decipher.update(raw.subarray(28)), decipher.final()]).toString("utf8");
}

/** Start the sign-in. The state is also set as a cookie, so a link made in one browser cannot be finished in another. */
export async function beginConnect(db: Queryable, env: Env, userId: number): Promise<{ url: string; state: string }> {
  if (!googleReady(env)) throw new UserError("Google is not set up on this server yet.", 409);
  const state = randomBytes(24).toString("base64url");
  await db.query("delete from oauth_states where expires_at < now()");
  await db.query("insert into oauth_states values ($1, $2, now() + interval '10 minutes')", [sha(state), userId]);
  const query = new URLSearchParams({
    client_id: env.GOOGLE_CLIENT_ID!, redirect_uri: redirectUri(env), response_type: "code", scope: SCOPES.join(" "),
    access_type: "offline", prompt: "consent", state,
  });
  return { url: `https://accounts.google.com/o/oauth2/v2/auth?${query}`, state };
}

async function tokenCall(env: Env, body: Record<string, string>): Promise<{ access_token: string; refresh_token?: string; scope?: string }> {
  const response = await fetch(`${host(env, "https://oauth2.googleapis.com")}/token`, {
    method: "POST",
    body: new URLSearchParams({ client_id: env.GOOGLE_CLIENT_ID!, client_secret: env.GOOGLE_CLIENT_SECRET!, ...body }),
    signal: AbortSignal.timeout(15_000),
  });
  if (response.status === 400 || response.status === 401) throw new UserError("Google needs you to connect again.", 409);
  if (!response.ok) throw new Error(`Google sign-in answered HTTP ${response.status}`);
  return (await response.json()) as { access_token: string; refresh_token?: string; scope?: string };
}

export async function finishConnect(db: Db, env: Env, input: { code: string; state: string; cookie: string }): Promise<void> {
  if (!input.state || input.state !== input.cookie) throw new UserError("This sign-in was started in another browser. Please try again.", 400);
  const [row] = await db.query<{ user_id: number }>("delete from oauth_states where state_hash = $1 and expires_at > now() returning user_id", [sha(input.state)]);
  if (!row) throw new UserError("This sign-in expired. Please try again.", 400);
  const tokens = await tokenCall(env, { grant_type: "authorization_code", code: input.code, redirect_uri: redirectUri(env) });
  const granted = (tokens.scope ?? "").split(" ");
  if (!tokens.refresh_token || !SCOPES.every((s) => granted.includes(s))) throw new UserError("Please tick every box on Google's page, so the app can read replies, write drafts, check calendars and add interviews.", 400);
  const profile = await get<{ emailAddress: string }>(env, tokens.access_token, "https://gmail.googleapis.com", "/gmail/v1/users/me/profile");
  await db.tx(async (q) => {
    await q.query(
      `insert into google_connection (id, mailbox, refresh_token, connected_by) values (1, $1, $2, $3)
       on conflict (id) do update set mailbox = excluded.mailbox, refresh_token = excluded.refresh_token, connected_by = excluded.connected_by, problem = null, last_sync = null`,
      [profile.emailAddress, seal(env, tokens.refresh_token!), row.user_id]);
    const user = await one<{ email: string }>(q, "select email from users where id = $1", [row.user_id]);
    await audit(q, user!.email, "connected", "google", { mailbox: profile.emailAddress });
  });
}

export async function disconnect(db: Db, env: Env, actor: string): Promise<void> {
  const row = await one<{ refresh_token: string }>(db, "select refresh_token from google_connection");
  if (!row) return;
  // Best effort: forget our copy even if Google cannot be reached.
  await fetch(`${host(env, "https://oauth2.googleapis.com")}/revoke`, { method: "POST", body: new URLSearchParams({ token: unseal(env, row.refresh_token) }), signal: AbortSignal.timeout(10_000) }).catch(() => {});
  await db.tx(async (q) => {
    await q.query("delete from google_connection");
    await q.query("delete from busy where source = 'google'");
    await audit(q, actor, "disconnected", "google");
  });
}

/** A short-lived access token, or null when no mailbox is connected. */
export async function accessToken(db: Queryable, env: Env): Promise<string | null> {
  if (!googleReady(env)) return null;
  const row = await one<{ refresh_token: string }>(db, "select refresh_token from google_connection");
  return row ? (await tokenCall(env, { grant_type: "refresh_token", refresh_token: unseal(env, row.refresh_token) })).access_token : null;
}

async function get<T>(env: Env, token: string, base: string, path: string, body?: object): Promise<T> {
  const response = await fetch(host(env, base) + path, {
    method: body ? "POST" : "GET",
    headers: { authorization: `Bearer ${token}`, ...(body ? { "content-type": "application/json" } : {}) },
    body: body && JSON.stringify(body),
    signal: AbortSignal.timeout(20_000),
  });
  if (!response.ok) throw new Error(`Google answered HTTP ${response.status}`);
  return (await response.json()) as T;
}

interface Part { mimeType?: string; headers?: { name: string; value: string }[]; body?: { data?: string }; parts?: Part[] }
const decode = (data: string) => Buffer.from(data, "base64url").toString("utf8");
export function plainText(part: Part): string {
  const find = (p: Part, type: string): string | undefined =>
    p.mimeType === type && p.body?.data ? decode(p.body.data) : p.parts?.map((x) => find(x, type)).find((x) => x !== undefined);
  const html = () => find(part, "text/html")?.replace(/<(style|script)[\s\S]*?<\/\1>/gi, "").replace(/<blockquote[\s\S]*<\/blockquote>/gi, "").replace(/<(br|\/p|\/div)[^>]*>/gi, "\n").replace(/<[^>]+>/g, "")
    .replace(/&nbsp;/g, " ").replace(/&#39;|&rsquo;/g, "'").replace(/&quot;/g, '"').replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&");
  return (find(part, "text/plain") ?? html() ?? "").trim();
}

/** Fetch new mail from candidates we have already written to, sent after we wrote. Every other message in the mailbox is left unread by this app. */
async function pullReplies(db: Db, model: ModelConfig | null, env: Env, token: string, now: Date): Promise<number> {
  const people = await db.query<{ email: string; since: Date }>("select c.email, min(p.decided_at) as since from candidates c join proposals p on p.candidate_id = c.id and p.status = 'approved' group by c.id, c.email order by c.id");
  let added = 0;
  for (let i = 0; i < people.length; i += 20) {
    const q = `from:(${people.slice(i, i + 20).map((p) => p.email).join(" OR ")}) newer_than:14d -in:drafts`;
    const list = await get<{ messages?: { id: string }[] }>(env, token, "https://gmail.googleapis.com", `/gmail/v1/users/me/messages?maxResults=50&q=${encodeURIComponent(q)}`);
    for (const { id } of (list.messages ?? []).reverse()) {
      if (await one(db, "select 1 from messages where external_id = $1", [`gmail:${id}`])) continue;
      const mail = await get<{ threadId: string; internalDate: string; payload: Part }>(env, token, "https://gmail.googleapis.com", `/gmail/v1/users/me/messages/${id}?format=full`);
      const header = (name: string) => mail.payload.headers?.find((h) => h.name.toLowerCase() === name)?.value ?? "";
      const from = (header("from").match(/<([^>]+)>/)?.[1] ?? header("from")).trim().toLowerCase();
      const body = plainText(mail.payload);
      const person = people.find((p) => p.email === from);
      if (!body || !person || Number(mail.internalDate) < person.since.getTime()) continue;
      await receive(db, model, { from, body: body.slice(0, 20_000), externalId: `gmail:${id}`, threadId: mail.threadId, rfcId: header("message-id"), subject: header("subject") }, now);
      added++;
    }
  }
  return added;
}

/** Copy busy times, never event details, for the next six weeks. */
export async function pullBusy(db: Db, env: Env, token: string, now: Date): Promise<void> {
  const people = await db.query<{ id: number; email: string }>("select id, email from interviewers order by id");
  if (!people.length) return;
  const answer = await get<{ calendars: Record<string, { busy?: { start: string; end: string }[]; errors?: unknown[] }> }>(env, token, "https://www.googleapis.com", "/calendar/v3/freeBusy", {
    timeMin: now.toISOString(), timeMax: new Date(now.getTime() + 42 * 86_400_000).toISOString(), items: people.map((p) => ({ id: p.email })),
  });
  await db.tx(async (q) => {
    for (const person of people) {
      const calendar = answer.calendars[person.email];
      const hidden = !calendar || Boolean(calendar.errors?.length);
      await q.query("update interviewers set calendar_note = $2 where id = $1", [person.id, hidden ? "Calendar not shared with this mailbox" : null]);
      if (hidden) continue; // Keep what we knew. Dropping it would make a busy person look free.
      await q.query("delete from busy where interviewer_id = $1 and source = 'google'", [person.id]);
      for (const b of calendar.busy ?? []) if (Date.parse(b.end) > Date.parse(b.start)) await q.query("insert into busy (interviewer_id, starts_at, ends_at, source) values ($1,$2,$3,'google')", [person.id, b.start, b.end]);
    }
  });
}

export async function sync(db: Db, model: ModelConfig | null, env: Env, now = new Date()): Promise<{ newReplies: number }> {
  try {
    const token = await accessToken(db, env);
    if (!token) throw new UserError("No Google mailbox is connected.", 409);
    // Calendars first, so times suggested for a new reply are already right.
    await pullBusy(db, env, token, now);
    const newReplies = await pullReplies(db, model, env, token, now);
    await db.query("update google_connection set last_sync = $1, problem = null", [now]);
    return { newReplies };
  } catch (error) {
    await db.query("update google_connection set problem = $1", [(error as Error).message]);
    throw error;
  }
}
