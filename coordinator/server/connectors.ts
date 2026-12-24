import type { Db } from "./db.ts";
import { accessToken, googleReady } from "./google.ts";

interface Item { id: number; channel: string; payload: Record<string, string | null> }
type Env = Record<string, string | undefined>;
export class NotConnected extends Error {}

const need = (value: string | null | undefined, what: string): string => {
  if (!value) throw new NotConnected(what);
  return value;
};

async function send(url: string, method: string, body: object, token?: string) {
  const response = await fetch(url, {
    method,
    headers: { "content-type": "application/json", ...(token ? { authorization: `Bearer ${token}` } : {}) },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(15_000),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
}

const encodeHeader = (value: string) => {
  const oneLine = value.replace(/[\r\n]+/g, " ");
  return /^[\x20-\x7e]*$/.test(oneLine) ? oneLine : `=?UTF-8?B?${Buffer.from(oneLine).toString("base64")}?=`;
};

export const CHANNELS: Record<string, (p: Item["payload"], env: Env) => Promise<void>> = {
  /** Creates a draft in the recruiter's Gmail. It deliberately does not send. */
  async gmail_draft(p, env) {
    const token = need(env.GMAIL_ACCESS_TOKEN, "Google");
    const mime = [`To: ${encodeHeader(p.to!)}`, `Subject: ${encodeHeader(p.subject!)}`, ...(p.replyTo ? [`In-Reply-To: ${encodeHeader(p.replyTo)}`, `References: ${encodeHeader(p.replyTo)}`] : []), "MIME-Version: 1.0", 'Content-Type: text/plain; charset="UTF-8"', "Content-Transfer-Encoding: base64", "", Buffer.from(p.body!).toString("base64")].join("\r\n");
    await send(`${env.GMAIL_URL ?? env.GOOGLE_TEST_URL ?? "https://gmail.googleapis.com"}/gmail/v1/users/me/drafts`, "POST", { message: { raw: Buffer.from(mime).toString("base64url"), ...(p.thread ? { threadId: p.thread } : {}) } }, token);
  },
  /** Moves the candidate in Talentra's own pipeline. */
  async talentra_stage(p, env) {
    const base = need(env.TALENTRA_URL, "Talentra");
    await send(`${base}/ats/candidates/${encodeURIComponent(need(p.candidate, "Talentra id"))}/stage`, "POST", { stage: p.stage });
  },
  async airtable_stage(p, env) {
    const token = need(env.AIRTABLE_TOKEN, "Airtable");
    const table = `${need(env.AIRTABLE_BASE, "Airtable")}/${encodeURIComponent(need(env.AIRTABLE_TABLE, "Airtable"))}`;
    await send(`${env.AIRTABLE_URL ?? "https://api.airtable.com"}/v0/${table}/${encodeURIComponent(need(p.record, "Airtable id"))}`, "PATCH", { fields: { [env.AIRTABLE_STAGE_FIELD ?? "Stage"]: p.stage } }, token);
  },
};

/** Deliver approved work. A failure is recorded and can be retried; it never undoes the approval. */
export async function deliver(db: Db, proposalId: number, env: Env = process.env): Promise<void> {
  const items = await db.query<Item>("select id, channel, payload from outbox where proposal_id = $1 and status in ('queued', 'failed') order by id", [proposalId]);
  for (const item of items) {
    let status = "done";
    let error: string | null = null;
    try {
      if (item.channel === "gmail_draft" && googleReady(env)) env = { ...env, GMAIL_ACCESS_TOKEN: (await accessToken(db, env)) ?? env.GMAIL_ACCESS_TOKEN };
      await CHANNELS[item.channel]!(item.payload, env);
    } catch (caught) {
      status = caught instanceof NotConnected ? "not_connected" : "failed";
      error = caught instanceof NotConnected ? `${caught.message} is not connected` : (caught as Error).message;
    }
    await db.query("update outbox set status = $2, error = $3, attempts = attempts + 1 where id = $1", [item.id, status, error]);
  }
}

export const connected = (env: Env = process.env) => ({
  hubspot: Boolean(env.HUBSPOT_TOKEN),
  talentra: Boolean(env.TALENTRA_URL),
  airtable: Boolean(env.AIRTABLE_TOKEN && env.AIRTABLE_BASE && env.AIRTABLE_TABLE),
});
