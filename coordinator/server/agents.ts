import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import { UserError } from "./agent.ts";
import { audit } from "./audit.ts";
import type { User } from "./auth.ts";
import { type Db, type Queryable, one } from "./db.ts";

/** What another AI agent can be allowed to do. None of them can approve, so there is nothing here to grant that. */
export const SCOPES = {
  "deals:read": "See deals and their next steps",
  "followups:propose": "Prepare follow-ups for a person to review",
  "interviews:read": "See the queue and booked interviews",
  "interviews:propose": "Suggest interview times for a person to review",
} as const;
export type Scope = keyof typeof SCOPES;
export const isScope = (s: string): s is Scope => Object.hasOwn(SCOPES, s);

export interface Agent { id: number; name: string; scopes: Scope[] }
const TOKEN_MINUTES = 15;
const sha = (v: string) => createHash("sha256").update(v).digest("hex");
const same = (a: string, b: string) => timingSafeEqual(Buffer.from(a, "hex"), Buffer.from(b, "hex"));

/** The secret is shown once and only its hash is kept. It is 32 random bytes, so a fast hash is enough. */
export async function createAgent(db: Db, user: User, input: { name: string; scopes: Scope[] }): Promise<{ id: number; clientId: string; clientSecret: string }> {
  const clientId = `agent_${randomBytes(9).toString("base64url")}`;
  const clientSecret = randomBytes(32).toString("base64url");
  return db.tx(async (q) => {
    const row = await one<{ id: number }>(q, "insert into agents (name, client_id, secret_hash, scopes, created_by) values ($1,$2,$3,$4,$5) on conflict (name) do nothing returning id",
      [input.name, clientId, sha(clientSecret), JSON.stringify(input.scopes), user.id]);
    if (!row) throw new UserError("An agent with this name already exists.", 409);
    await audit(q, user.email, "added", `agent:${row.id}`, { name: input.name, scopes: input.scopes });
    return { id: row.id, clientId, clientSecret };
  });
}

/** Takes effect at once: tokens already handed out stop working too. */
export async function revokeAgent(db: Db, user: User, id: number): Promise<void> {
  await db.tx(async (q) => {
    const row = await one(q, "update agents set revoked_at = now() where id = $1 and revoked_at is null returning id", [id]);
    if (!row) throw new UserError("Agent not found.", 404);
    await q.query("delete from agent_tokens where agent_id = $1", [id]);
    await audit(q, user.email, "revoked", `agent:${id}`);
  });
}

export class OAuthError extends Error {
  constructor(readonly code: string, message: string, readonly status = 400) { super(message); }
}

/** OAuth 2.1 client credentials: an agent swaps its id and secret for a token that lasts minutes and may carry fewer permissions. */
export async function issueToken(db: Queryable, form: URLSearchParams, authorization: string | undefined, resource: string): Promise<{ access_token: string; token_type: "Bearer"; expires_in: number; scope: string }> {
  if (form.get("grant_type") !== "client_credentials") throw new OAuthError("unsupported_grant_type", "Only client_credentials is supported.");
  let id = form.get("client_id") ?? "";
  let secret = form.get("client_secret") ?? "";
  const basic = authorization?.match(/^Basic (.+)$/i)?.[1];
  if (basic) {
    const [user = "", ...rest] = Buffer.from(basic, "base64").toString().split(":");
    try { [id, secret] = [decodeURIComponent(user), decodeURIComponent(rest.join(":"))]; } catch { throw new OAuthError("invalid_client", "Unreadable credentials.", 401); }
  }
  const agent = await one<Agent & { secret_hash: string }>(db, "select id, name, scopes, secret_hash from agents where client_id = $1 and revoked_at is null", [id]);
  // Compare either way, so timing does not reveal which ids exist.
  if (!same(sha(secret), agent?.secret_hash ?? "0".repeat(64)) || !agent) throw new OAuthError("invalid_client", "Unknown agent or wrong secret.", 401);
  if (form.has("resource") && form.get("resource")!.replace(/\/$/, "") !== resource) throw new OAuthError("invalid_target", "This server only issues tokens for its own MCP address.");
  const asked = (form.get("scope") ?? "").split(" ").filter(Boolean);
  const extra = asked.filter((s) => !(agent.scopes as string[]).includes(s));
  if (extra.length) throw new OAuthError("invalid_scope", `Not allowed for this agent: ${extra.join(", ")}.`);
  const scopes = asked.length ? asked : agent.scopes;
  const token = randomBytes(32).toString("base64url");
  await db.query("delete from agent_tokens where expires_at < now()");
  await db.query("insert into agent_tokens (token_hash, agent_id, scopes, expires_at) values ($1,$2,$3, now() + make_interval(mins => $4))", [sha(token), agent.id, JSON.stringify(scopes), TOKEN_MINUTES]);
  return { access_token: token, token_type: "Bearer", expires_in: TOKEN_MINUTES * 60, scope: scopes.join(" ") };
}

export async function agentFor(db: Queryable, token: string): Promise<Agent | undefined> {
  return one<Agent>(db, `select a.id, a.name, t.scopes from agent_tokens t join agents a on a.id = t.agent_id
                         where t.token_hash = $1 and t.expires_at > now() and a.revoked_at is null`, [sha(token)]);
}
