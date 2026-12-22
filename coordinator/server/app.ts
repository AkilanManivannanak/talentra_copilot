import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import fastifyStatic from "@fastify/static";
import Fastify, { type FastifyInstance, type FastifyRequest } from "fastify";
import { DateTime } from "luxon";
import { z } from "zod";
import { UserError, getSetting, receive, suggestTimes } from "./agent.ts";
import { audit, verifyAudit } from "./audit.ts";
import { type Role, type User, allows, endSession, login, startSession, userFor } from "./auth.ts";
import { connected, deliver } from "./connectors.ts";
import { type Db, one } from "./db.ts";
import { approve, correct, dismiss } from "./decide.ts";
import { INTENTS } from "./interpret.ts";
import { type ModelConfig, monthSpend } from "./llm.ts";
import { ics, label } from "./scheduling.ts";
import { resetDemo } from "./seed.ts";

declare module "fastify" {
  interface FastifyRequest { user: User; token: string }
}
export interface AppOptions { db: Db; model?: ModelConfig | null; demo?: boolean; env?: Record<string, string | undefined>; now?: () => Date }

const Id = z.object({ id: z.coerce.number().int().positive() });
const Zone = z.string().refine((zone) => DateTime.local({ zone }).isValid, "Unknown time zone.");
const Seconds = z.number().min(0).max(86_400);

export async function buildApp({ db, model = null, demo = false, env = process.env, now = () => new Date() }: AppOptions): Promise<FastifyInstance> {
  const app = Fastify({ logger: env.LOG === "1", bodyLimit: 200_000 });

  app.setErrorHandler((error, _request, reply) => {
    if (error instanceof UserError) return reply.code(error.status).send({ error: error.message });
    if (error instanceof z.ZodError) return reply.code(400).send({ error: error.issues[0]?.message ?? "Invalid input." });
    const status = (error as { statusCode?: number }).statusCode;
    if (status && status < 500) return reply.code(status).send({ error: (error as Error).message });
    console.error(error);
    return reply.code(500).send({ error: "Something went wrong on our side." });
  });

  const needs = (role: Role) => async (request: FastifyRequest) => {
    const token = request.headers.authorization?.match(/^Bearer (.+)$/)?.[1] ?? "";
    const user = token ? await userFor(db, token) : undefined;
    if (!user) throw new UserError("Please sign in.", 401);
    if (!allows(user, role)) throw new UserError(`This needs the ${role} role.`, 403);
    request.user = user;
    request.token = token;
  };
  const read = { preHandler: needs("viewer") };
  const work = { preHandler: needs("coordinator") };
  const admin = { preHandler: needs("admin") };

  app.get("/health", async () => {
    await db.query("select 1");
    return { status: "ok" };
  });

  // --- shared public demo: refreshes when it has gone quiet or run dry, and cannot be flooded ---
  let lastSeen = Date.now();
  let writes = { minute: 0, count: 0 };
  let resetting: Promise<void> | null = null;
  if (demo)
    app.addHook("onRequest", async (request) => {
      if (request.headers.authorization) lastSeen = Date.now();
      if (request.method === "GET") return;
      const minute = Math.floor(Date.now() / 60_000);
      writes = writes.minute === minute ? { minute, count: writes.count + 1 } : { minute, count: 1 };
      if (writes.count > 120) throw new UserError("The demo is busy. Try again in a minute.", 429);
    });

  // --- sign-in ---
  const attempts = new Map<string, { count: number; until: number }>();
  app.post("/api/login", async (request) => {
    const body = z.object({ email: z.email(), password: z.string().min(1).max(200) }).parse(request.body);
    const key = `${request.ip}|${body.email.toLowerCase()}`;
    const seen = attempts.get(key);
    if (seen && seen.until > Date.now() && seen.count >= 8) throw new UserError("Too many attempts. Try again in 15 minutes.", 429);
    const token = await login(db, body.email, body.password);
    if (!token) {
      attempts.set(key, { count: seen && seen.until > Date.now() ? seen.count + 1 : 1, until: Date.now() + 15 * 60_000 });
      throw new UserError("Email or password is wrong.", 401);
    }
    attempts.delete(key);
    return { token };
  });
  if (demo)
    app.post("/api/demo-login", async (request) => {
      const { role } = z.object({ role: z.enum(["viewer", "coordinator", "admin"]) }).parse(request.body);
      const waiting = await one(db, "select 1 from proposals where status = 'pending' limit 1");
      if (!waiting || Date.now() - lastSeen > 10 * 60_000) await (resetting ??= resetDemo(db).finally(() => { resetting = null; }));
      lastSeen = Date.now();
      const user = await one<{ id: number }>(db, "select id from users where email = $1", [`${role}@demo.local`]);
      if (!user) throw new UserError("Demo data is missing.", 500);
      return { token: await startSession(db, user.id) };
    });
  app.post("/api/logout", read, async (request) => {
    await endSession(db, request.token);
    return { ok: true };
  });
  app.get("/api/config", async () => ({ demo }));
  app.get("/api/me", read, async (request) => request.user);

  // --- queue ---
  app.get("/api/queue", read, async () =>
    db.query(`select p.id, p.intent, p.needs_care, p.source, p.created_at, c.name, c.role_title, left(coalesce(m.body, ''), 120) as preview
              from proposals p join candidates c on c.id = p.candidate_id left join messages m on m.id = p.message_id
              where p.status = 'pending' order by p.needs_care desc, p.created_at, p.id`));

  app.get("/api/proposals/:id", read, async (request) => {
    const { id } = Id.parse(request.params);
    const row = await one<Record<string, unknown> & { candidate_id: number; timezone: string }>(db,
      `select p.*, c.name, c.email, c.timezone, c.role_title, c.stage, m.body, u.name as decided_by_name
       from proposals p join candidates c on c.id = p.candidate_id left join messages m on m.id = p.message_id
       left join users u on u.id = p.decided_by where p.id = $1`, [id]);
    if (!row) throw new UserError("Not found.", 404);
    const offer = await one<{ slots: { start: string; end: string }[] }>(db, "select slots from offers where candidate_id = $1 and status = 'open'", [row.candidate_id]);
    const outbox = await db.query("select id, channel, status, error from outbox where proposal_id = $1 order by id", [id]);
    return { ...row, offered: (offer?.slots ?? []).map((s) => ({ ...s, label: label(s.start, row.timezone) })), outbox };
  });

  app.post("/api/proposals/:id/approve", work, async (request) => {
    const { id } = Id.parse(request.params);
    const body = z.object({ version: z.number().int(), draft: z.string().max(10_000), seconds: Seconds }).parse(request.body);
    await approve(db, request.user, id, body, now());
    await deliver(db, id, env);
    return { outbox: await db.query("select channel, status, error from outbox where proposal_id = $1 order by id", [id]) };
  });
  app.post("/api/proposals/:id/correct", work, async (request) => {
    const { id } = Id.parse(request.params);
    const body = z.object({ version: z.number().int(), intent: z.enum(INTENTS), slot: z.number().int().min(0).nullable().default(null), phrase: z.string().max(200).optional() }).parse(request.body);
    await correct(db, request.user, id, body, now());
    return { ok: true };
  });
  app.post("/api/proposals/:id/dismiss", work, async (request) => {
    const { id } = Id.parse(request.params);
    await dismiss(db, request.user, id, z.object({ version: z.number().int(), seconds: Seconds }).parse(request.body), now());
    return { ok: true };
  });
  app.post("/api/proposals/:id/retry", work, async (request) => {
    const { id } = Id.parse(request.params);
    await db.query("update outbox set status = 'queued' where proposal_id = $1 and status in ('failed', 'not_connected')", [id]);
    await deliver(db, id, env);
    await db.tx((q) => audit(q, request.user.email, "retried delivery", `proposal:${id}`));
    return db.query("select channel, status, error from outbox where proposal_id = $1 order by id", [id]);
  });

  app.get("/api/undelivered", read, async () => db.query("select o.proposal_id, o.channel, o.error, c.name from outbox o join proposals p on p.id = o.proposal_id join candidates c on c.id = p.candidate_id where o.status = 'failed' order by o.id"));

  // --- intake ---
  const Incoming = z.object({ from: z.email(), body: z.string().trim().min(1).max(20_000), externalId: z.string().max(200).optional() });
  app.post("/api/inbox", work, async (request) => receive(db, model, Incoming.parse(request.body), now()));
  /** For a mail rule, form or Zapier-style tool. Uses its own key, which can add messages and do nothing else. */
  app.post("/hooks/inbox", async (request) => {
    if (!env.INGEST_KEY || request.headers["x-ingest-key"] !== env.INGEST_KEY) throw new UserError("Unknown key.", 401);
    return receive(db, model, Incoming.parse(request.body), now());
  });

  app.get("/api/candidates", read, async () =>
    db.query(`select c.*, exists(select 1 from proposals p where p.candidate_id = c.id and p.status = 'pending') as waiting,
              exists(select 1 from offers o where o.candidate_id = c.id and o.status = 'open') as offered from candidates c order by c.name`));
  app.post("/api/candidates", work, async (request) => {
    const c = z.object({ name: z.string().trim().min(1).max(120), email: z.email(), roleTitle: z.string().trim().min(1).max(120),
      timezone: Zone.default("America/New_York"),
      talentraId: z.string().optional(), airtableId: z.string().optional() }).parse(request.body);
    const row = await one<{ id: number }>(db, "insert into candidates (name, email, role_title, timezone, talentra_id, airtable_id) values ($1, lower($2), $3, $4, $5, $6) on conflict (email) do nothing returning id",
      [c.name, c.email, c.roleTitle, c.timezone, c.talentraId ?? null, c.airtableId ?? null]);
    if (!row) throw new UserError("A candidate with this email already exists.", 409);
    await db.tx((q) => audit(q, request.user.email, "added", `candidate:${row.id}`));
    return row;
  });
  app.post("/api/candidates/:id/offer", work, async (request) => ({ proposalId: await suggestTimes(db, Id.parse(request.params).id, request.user.email, now()) }));

  // --- interviewers and the times they cannot do ---
  app.get("/api/interviewers", read, async () => db.query("select id, name, email, timezone, start_hour, end_hour, (select count(*)::int from busy b where b.interviewer_id = v.id and b.ends_at > now()) as blocks from interviewers v order by name"));
  app.post("/api/interviewers", admin, async (request) => {
    const v = z.object({ name: z.string().trim().min(1).max(120), email: z.email(), timezone: Zone.default("America/New_York"), startHour: z.number().int().min(0).max(23).default(9), endHour: z.number().int().min(1).max(24).default(17) })
      .refine((x) => x.endHour > x.startHour, "The day has to end after it starts.").parse(request.body);
    const row = await one<{ id: number }>(db, "insert into interviewers (name, email, timezone, start_hour, end_hour) values ($1, lower($2), $3, $4, $5) on conflict (email) do nothing returning id", [v.name, v.email, v.timezone, v.startHour, v.endHour]);
    if (!row) throw new UserError("An interviewer with this email already exists.", 409);
    await db.tx((q) => audit(q, request.user.email, "added", `interviewer:${row.id}`));
    return row;
  });
  /** Block out whole days, for everyone when no interviewer is given (holidays). */
  app.post("/api/time-off", work, async (request) => {
    const t = z.object({ interviewerId: z.number().int().positive().nullable().default(null), from: z.iso.date(), to: z.iso.date() }).refine((x) => x.to >= x.from, "The last day is before the first.").parse(request.body);
    const people = await db.query<{ id: number; timezone: string }>("select id, timezone from interviewers where $1::int is null or id = $1", [t.interviewerId]);
    if (!people.length) throw new UserError("Interviewer not found.", 404);
    await db.tx(async (q) => {
      for (const p of people) {
        const start = DateTime.fromISO(t.from, { zone: p.timezone });
        await q.query("insert into busy values ($1, $2, $3)", [p.id, start.toUTC().toISO(), DateTime.fromISO(t.to, { zone: p.timezone }).plus({ days: 1 }).toUTC().toISO()]);
      }
      await audit(q, request.user.email, "blocked days", "calendar", t);
    });
    return { blocked: people.length };
  });

  // --- interviews ---
  app.get("/api/interviews", read, async () =>
    (await db.query<{ starts_at: Date; timezone: string }>(
      `select i.id, i.starts_at, i.ends_at, c.name, c.role_title, c.timezone, v.name as interviewer from interviews i
       join candidates c on c.id = i.candidate_id join interviewers v on v.id = i.interviewer_id where i.status = 'booked' order by i.starts_at`))
      .map((i) => ({ ...i, label: label(i.starts_at.toISOString(), i.timezone) })));
  app.get("/api/interviews/:id/invite", read, async (request, reply) => {
    const i = await one<{ id: number; starts_at: Date; ends_at: Date; name: string; role_title: string; email: string; host: string }>(db,
      `select i.id, i.starts_at, i.ends_at, c.name, c.role_title, c.email, v.email as host from interviews i
       join candidates c on c.id = i.candidate_id join interviewers v on v.id = i.interviewer_id where i.id = $1`, [Id.parse(request.params).id]);
    if (!i) throw new UserError("Not found.", 404);
    return reply.type("text/calendar").send(ics(i.id, { start: i.starts_at.toISOString(), end: i.ends_at.toISOString() }, `${i.role_title} interview: ${i.name}`, [i.email, i.host]));
  });

  // --- results: only what people actually did ---
  app.get("/api/results", read, async () => {
    const r = (await one<{ handled: number; approved: number; corrected: number; median: number | null }>(db,
      `select count(*) filter (where status <> 'pending')::int as handled, count(*) filter (where status = 'approved')::int as approved,
              count(*) filter (where status <> 'pending' and corrected)::int as corrected,
              percentile_cont(0.5) within group (order by handling_seconds) filter (where status <> 'pending')::float8 as median from proposals`))!;
    const seconds = (await one<{ s: number }>(db, "select coalesce(sum(handling_seconds), 0)::int as s from proposals where status <> 'pending'"))!.s;
    const baseline = await getSetting<number | null>(db, "baseline_minutes", null);
    const weekly = await db.query("select to_char(date_trunc('week', decided_at), 'YYYY-MM-DD') as week, count(*)::int as handled, count(*) filter (where corrected)::int as corrected from proposals where status <> 'pending' group by 1 order by 1");
    return { handled: r.handled, approved: r.approved, corrected: r.corrected, medianSeconds: r.median, baselineMinutes: baseline,
      // No baseline, no claim.
      hoursSaved: baseline === null || r.handled === 0 ? null : (r.handled * baseline * 60 - seconds) / 3600, weekly };
  });

  app.get("/api/ai", read, async () => ({
    model: model?.model ?? null,
    enabled: await getSetting(db, "ai_enabled", true),
    budget: await getSetting(db, "monthly_budget_usd", 20),
    spent: await monthSpend(db),
    calls: await db.query("select outcome, count(*)::int as calls, sum(input_tokens)::int as input, sum(output_tokens)::int as output, percentile_cont(0.5) within group (order by latency_ms)::int as median_ms from ai_calls where at >= date_trunc('month', now()) group by outcome order by 2 desc"),
    connected: connected(env),
    learned: await db.query("select l.phrase, l.intent, u.name as taught_by from learned_phrases l join users u on u.id = l.created_by order by l.phrase"),
    baselineMinutes: await getSetting<number | null>(db, "baseline_minutes", null),
  }));
  app.put("/api/settings", admin, async (request) => {
    const changes = z.object({ ai_enabled: z.boolean(), monthly_budget_usd: z.number().min(0).max(100_000), baseline_minutes: z.number().min(0.5).max(240).nullable() }).partial().parse(request.body);
    await db.tx(async (q) => {
      for (const [key, value] of Object.entries(changes))
        await q.query("insert into settings values ($1, $2) on conflict (key) do update set value = excluded.value", [key, JSON.stringify(value)]);
      await audit(q, request.user.email, "changed settings", "settings", changes);
    });
    return { ok: true };
  });
  app.delete("/api/learned", admin, async (request) => {
    const { phrase } = z.object({ phrase: z.string() }).parse(request.body);
    await db.tx(async (q) => {
      await q.query("delete from learned_phrases where phrase = $1", [phrase]);
      await audit(q, request.user.email, "removed phrase", "learned", { phrase });
    });
    return { ok: true };
  });
  app.get("/api/audit", read, async () => ({ ...(await verifyAudit(db)), rows: await db.query("select id, at, actor, action, entity, detail from audit order by id desc limit 200") }));

  const dist = fileURLToPath(new URL("../dist", import.meta.url));
  if (existsSync(dist)) await app.register(fastifyStatic, { root: dist });
  return app;
}
