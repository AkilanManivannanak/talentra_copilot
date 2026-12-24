import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import type { FastifyInstance, FastifyReply, FastifyRequest } from "fastify";
import { z } from "zod";
import { UserError } from "./agent.ts";
import { OAuthError, SCOPES, type Scope, agentFor, createAgent, isScope, issueToken, revokeAgent } from "./agents.ts";
import { audit } from "./audit.ts";
import { type Db, one } from "./db.ts";
import { Approval, type Deal, type Item, KINDS, approveFollowUp, dismissFollowUp, prepareFollowUp, writeEmail } from "./followup.ts";
import { importNotes, refreshDeal, syncDeals } from "./hubspot.ts";
import type { ModelConfig } from "./llm.ts";
import { prepare } from "./prep.ts";
import { TOOLS, buildMcp, logCall, scopeList } from "./mcp.ts";

type Env = Record<string, string | undefined>;
type Guard = { preHandler: (request: FastifyRequest) => Promise<void> };
export interface Context { db: Db; model: ModelConfig | null; env: Env; now: () => Date; read: Guard; work: Guard; admin: Guard }

const Id = z.object({ id: z.coerce.number().int().positive() });
const id = (request: FastifyRequest) => Id.parse(request.params).id;

export function dealRoutes(app: FastifyInstance, { db, model, env, now, read, work }: Context) {
  app.get("/api/deals", read, async () => ({
    connected: Boolean(env.HUBSPOT_TOKEN),
    deals: await db.query(`select d.id, d.name, d.company, d.stage, d.amount, d.next_step,
      (select f.id from follow_ups f where f.deal_id = d.id and f.status = 'pending') as waiting,
      (select max(f.id) from follow_ups f where f.deal_id = d.id and f.status = 'approved') as last from deals d where d.open order by (select f.id from follow_ups f where f.deal_id = d.id and f.status = 'pending') is null, d.name`),
  }));
  app.post("/api/deals/sync", work, async (request) => syncDeals(db, env, request.user.email));
  app.post("/api/deals/:id/follow-up", work, async (request) => {
    const input = z.object({ callDate: z.iso.date(), notes: z.string().trim().min(10, "Add a little more about the call.").max(20_000) }).parse(request.body);
    await refreshDeal(db, env, id(request));
    return { id: await prepareFollowUp(db, model, request.user.email, { dealId: id(request), ...input }) };
  });
  app.post("/api/deals/:id/brief", work, async (request) => {
    const account = await importNotes(db, env, request.user.email, id(request));
    return { id: await prepare(db, model, env, request.user, account) };
  });
  app.get("/api/follow-ups/:id", read, async (request) => {
    const row = await one(db, `select f.*, f.call_date::text as call_date, d.name as deal, d.company, d.next_step, d.contact_name, d.contact_email, u.name as decided_by_name
      from follow_ups f join deals d on d.id = f.deal_id left join users u on u.id = f.decided_by where f.id = $1`, [id(request)]);
    if (!row) throw new UserError("Not found.", 404);
    return { ...row, writes: await db.query("select id, kind, payload, status, error, external_id from crm_writes where follow_up_id = $1 order by id", [id(request)]) };
  });
  /** Rewrite the email after items were changed or left out. */
  app.post("/api/follow-ups/:id/email", work, async (request) => {
    const { items } = z.object({ items: z.array(z.object({ kind: z.enum(KINDS), text: z.string().max(300) })).max(20) }).parse(request.body);
    const deal = await one<Deal>(db, "select d.* from deals d join follow_ups f on f.deal_id = d.id where f.id = $1", [id(request)]);
    if (!deal) throw new UserError("Not found.", 404);
    return writeEmail(deal, items as Item[]);
  });
  app.post("/api/follow-ups/:id/approve", work, async (request) => {
    await approveFollowUp(db, request.user, id(request), Approval.parse(request.body), now());
    return { ok: true };
  });
  app.post("/api/follow-ups/:id/dismiss", work, async (request) => {
    await dismissFollowUp(db, request.user, id(request), z.object({ version: z.number().int(), seconds: z.number().min(0).max(86_400) }).parse(request.body), now());
    return { ok: true };
  });
  app.post("/api/writes/:id/retry", work, async (request) => {
    const row = await one<{ follow_up_id: number }>(db, "update crm_writes set status = 'queued', attempts = 0, error = null, next_at = $2 where id = $1 and status in ('failed', 'unsure', 'not_connected') returning follow_up_id", [id(request), now()]);
    if (!row) throw new UserError("There is nothing to try again.", 409);
    await db.tx((q) => audit(q, request.user.email, "retried write", `follow-up:${row.follow_up_id}`));
    return { ok: true };
  });
  app.get("/api/sales-results", read, async () => one(db, `select count(*) filter (where status <> 'pending')::int as handled, count(*) filter (where status = 'approved')::int as approved,
    count(*) filter (where status = 'approved' and not edited)::int as unchanged, percentile_cont(0.5) within group (order by handling_seconds) filter (where status <> 'pending')::float8 as median from follow_ups`));
  /** Who really uses this, week by week. Counts only finished work, and people, not page views. */
  app.get("/api/usage", read, async () => db.query(`
    select to_char(date_trunc('week', at), 'YYYY-MM-DD') as week, count(distinct person)::int as people,
      count(*) filter (where kind = 'reply')::int as replies, count(*) filter (where kind = 'follow-up')::int as follow_ups, count(*) filter (where kind = 'brief')::int as briefs, count(*) filter (where kind = 'review')::int as reviews,
      round(100.0 * count(*) filter (where same) / nullif(count(*) filter (where same is not null), 0))::int as unchanged
    from (
      select decided_at as at, decided_by as person, 'reply' as kind, not corrected as same from proposals where status <> 'pending' and decided_by is not null
      union all select decided_at, decided_by, 'follow-up', case when status = 'approved' then not edited end from follow_ups where status <> 'pending'
      union all select created_at, created_by, 'brief', null from briefs
      union all select decided_at, decided_by, 'review', null from reviews where status = 'decided'
    ) work group by 1 order by 1 desc limit 12`));
}

/** The MCP server over HTTP. Each agent signs in as itself, sees only the tools it was given, and every call is logged. */
export function agentRoutes(app: FastifyInstance, { db, model, env, now, read, admin }: Context) {
  app.get("/api/agents", read, async () => ({
    scopes: SCOPES, url: env.APP_URL ? `${env.APP_URL.replace(/\/$/, "")}/mcp` : null,
    agents: await db.query(`select a.id, a.name, a.client_id, a.scopes, a.created_at, a.last_used, a.revoked_at,
      (select count(*)::int from audit x where x.entity = 'agent:' || a.id and x.action like 'called %') as calls from agents a order by a.revoked_at is not null, a.name`),
  }));
  app.post("/api/agents", admin, async (request) => createAgent(db, request.user, z.object({
    name: z.string().trim().min(1).max(60).regex(/^[\w .-]+$/, "Use letters, numbers, spaces, dots and dashes."),
    scopes: z.array(z.string().refine(isScope, "Unknown permission.")).min(1, "Pick at least one permission."),
  }).parse(request.body) as { name: string; scopes: Scope[] }));
  app.delete("/api/agents/:id", admin, async (request) => { await revokeAgent(db, request.user, id(request)); return { ok: true }; });

  const base = () => {
    if (!env.APP_URL) throw new UserError("Set APP_URL to turn on access for other agents.", 404);
    return env.APP_URL.replace(/\/$/, "");
  };
  const resource = () => ({ resource: `${base()}/mcp`, authorization_servers: [base()], scopes_supported: scopeList, bearer_methods_supported: ["header"], resource_name: "Coordinator" });
  app.get("/.well-known/oauth-protected-resource", async () => resource());
  app.get("/.well-known/oauth-protected-resource/mcp", async () => resource());
  app.get("/.well-known/oauth-authorization-server", async () => ({
    issuer: base(), token_endpoint: `${base()}/oauth/token`, authorization_endpoint: `${base()}/oauth/authorize`,
    grant_types_supported: ["client_credentials"], response_types_supported: [], token_endpoint_auth_methods_supported: ["client_secret_basic", "client_secret_post"], scopes_supported: scopeList,
  }));
  // Clients expect this address to exist, but there is no browser sign-in: an admin creates each agent.
  app.get("/oauth/authorize", async (_request, reply) => reply.code(400).send({ error: "unsupported_response_type", error_description: "An admin adds agents in the app. Use client credentials." }));

  app.addContentTypeParser("application/x-www-form-urlencoded", { parseAs: "string" }, (_request, body, done) => done(null, new URLSearchParams(body as string)));
  const failures = limiter(20, 15 * 60_000);
  app.post("/oauth/token", async (request, reply) => {
    reply.header("cache-control", "no-store");
    try {
      if (failures.full(request.ip)) throw new OAuthError("temporarily_unavailable", "Too many failed attempts. Try again in 15 minutes.", 429);
      return await issueToken(db, request.body instanceof URLSearchParams ? request.body : new URLSearchParams(), request.headers.authorization, `${base()}/mcp`);
    } catch (error) {
      if (!(error instanceof OAuthError)) throw error;
      if (error.code === "invalid_client") { failures.add(request.ip); reply.header("www-authenticate", "Basic"); }
      return reply.code(error.status).send({ error: error.code, error_description: error.message });
    }
  });

  const calls = limiter(120, 60_000);
  const refuse = (reply: FastifyReply, status: number, code: number, message: string, requestId: unknown = null) => reply.code(status).send({ jsonrpc: "2.0", id: requestId, error: { code, message } });
  app.post("/mcp", async (request, reply) => {
    // Browsers send Origin. A page on another site must not be able to reach this through someone's browser.
    if (request.headers.origin && request.headers.origin !== new URL(base()).origin) return refuse(reply, 403, -32000, "This origin is not allowed.");
    const token = request.headers.authorization?.match(/^Bearer (.+)$/i)?.[1];
    const agent = token ? await agentFor(db, token) : undefined;
    if (!agent) {
      reply.header("www-authenticate", `Bearer ${token ? 'error="invalid_token", ' : ""}resource_metadata="${base()}/.well-known/oauth-protected-resource/mcp"`);
      return refuse(reply, 401, -32001, "Sign in first.");
    }
    if (Array.isArray(request.body)) return refuse(reply, 400, -32600, "Send one message at a time.");
    if (calls.full(String(agent.id))) { reply.header("retry-after", "60"); return refuse(reply, 429, -32002, "Too many calls. Wait a minute."); }
    calls.add(String(agent.id));
    const message = (request.body ?? {}) as { id?: unknown; method?: string; params?: { name?: string } };
    if (message.method === "tools/call") {
      await db.query("update agents set last_used = now() where id = $1", [agent.id]);
      const tool = Object.hasOwn(TOOLS, message.params?.name ?? "") ? TOOLS[message.params!.name!] : undefined;
      if (tool && !agent.scopes.includes(tool.scope)) {
        await logCall(db, agent, message.params!.name!, "not allowed");
        return { jsonrpc: "2.0", id: message.id ?? null, result: { isError: true, content: [{ type: "text", text: `This agent does not have the ${tool.scope} permission.` }] } };
      }
    }
    const server = buildMcp(db, agent, { model, env, now });
    const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined, enableJsonResponse: true });
    reply.hijack();
    reply.raw.on("close", () => { void transport.close(); void server.close(); });
    try {
      await server.connect(transport);
      await transport.handleRequest(request.raw, reply.raw, request.body);
    } catch (error) {
      console.error(error);
      if (!reply.raw.headersSent) reply.raw.writeHead(500, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: null, error: { code: -32603, message: "Something went wrong on our side." } }));
    }
  });
  // No long-lived streams and no sessions, so there is nothing to open or close.
  for (const method of ["GET", "DELETE"] as const) app.route({ method, url: "/mcp", handler: async (_request, reply) => { reply.header("allow", "POST"); return refuse(reply, 405, -32000, "Use POST."); } });
}

/** Counts per key in memory. With several copies of the app, each one counts for itself. */
function limiter(max: number, windowMs: number) {
  const seen = new Map<string, { count: number; until: number }>();
  const current = (key: string) => { const s = seen.get(key); return s && s.until > Date.now() ? s : undefined; };
  return {
    full: (key: string) => (current(key)?.count ?? 0) >= max,
    add: (key: string) => {
      const s = current(key);
      if (s) { s.count++; return; }
      if (seen.size > 10_000) seen.clear();
      seen.set(key, { count: 1, until: Date.now() + windowMs });
    },
  };
}
