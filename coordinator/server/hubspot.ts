import { UserError } from "./agent.ts";
import { audit } from "./audit.ts";
import { NotConnected } from "./connectors.ts";
import { type Db, one } from "./db.ts";
import { span } from "./trace.ts";

type Env = Record<string, string | undefined>;
type Props = Record<string, string | null>;
interface Item { id: string; properties: Props; associations?: Record<string, { results: { id: string }[] }> }

const OBJECTS = "/crm/objects/2026-03";
/** HubSpot's own ids for "note belongs to deal" and "task belongs to deal". */
const TO_DEAL = { notes: 214, tasks: 216 } as const;

/** The request may or may not have reached HubSpot. Creating again could leave two copies. */
export class Unsure extends Error {}
/** Worth trying again by itself: HubSpot was busy or briefly down, and nothing was written. */
export class Busy extends Error {
  constructor(message: string, readonly waitSeconds?: number) { super(message); }
}

async function hubspot<T>(env: Env, method: "GET" | "POST" | "PATCH", path: string, body?: object, creates = false): Promise<T> {
  if (!env.HUBSPOT_TOKEN) throw new NotConnected("HubSpot");
  return span(`hubspot ${method} ${path.split("?")[0]!.replace(/\/\d+(?=\/|$)/g, "/{id}")}`, { "http.request.method": method }, async (s) => {
    let response: Response;
    try {
      response = await fetch(`${env.HUBSPOT_URL ?? "https://api.hubapi.com"}${path}`, {
        method,
        headers: { authorization: `Bearer ${env.HUBSPOT_TOKEN}`, ...(body ? { "content-type": "application/json" } : {}) },
        body: body ? JSON.stringify(body) : undefined,
        signal: AbortSignal.timeout(15_000),
      });
    } catch (error) {
      // A refused connection never arrived. A timeout or a dropped connection might have.
      const refused = ["ECONNREFUSED", "ENOTFOUND"].includes(((error as Error).cause as { code?: string })?.code ?? "");
      if (creates && !refused) throw new Unsure("HubSpot did not answer. Check the deal before trying again.");
      throw new Busy("HubSpot could not be reached");
    }
    s.setAttribute("http.response.status_code", response.status);
    if (response.status === 429) throw new Busy("HubSpot asked us to slow down", Number(response.headers.get("retry-after")) || undefined);
    if (response.status >= 500) throw creates ? new Unsure(`HubSpot answered HTTP ${response.status}. Check the deal before trying again.`) : new Busy(`HubSpot answered HTTP ${response.status}`);
    if (response.status === 401) throw new Error("HubSpot does not accept the key");
    if (response.status === 403) throw new Error("The HubSpot key is missing a permission");
    if (response.status === 404) throw new Error("HubSpot no longer has this record");
    if (!response.ok) throw new Error(`HubSpot answered HTTP ${response.status}`);
    return (await response.json()) as T;
  });
}

/** Turn a connection problem into something the person at the screen can act on. */
const readable = (error: unknown): never => {
  if (error instanceof NotConnected) throw new UserError("HubSpot is not connected. Add HUBSPOT_TOKEN on the server.", 409);
  throw error instanceof UserError ? error : new UserError(`${(error as Error).message}.`, 502);
};

const DEAL = ["dealname", "dealstage", "amount", "hs_next_step", "hs_is_closed", "hs_lastmodifieddate"];

/** The 200 most recently changed deals. Read only. */
export async function syncDeals(db: Db, env: Env, actor: string): Promise<{ deals: number }> {
  const deals: Item[] = [];
  let after: string | undefined;
  try {
    do {
      const page = await hubspot<{ results: Item[]; paging?: { next?: { after: string } } }>(env, "POST", `${OBJECTS}/deals/search`, {
        properties: DEAL, sorts: [{ propertyName: "hs_lastmodifieddate", direction: "DESCENDING" }], limit: 100, ...(after ? { after } : {}),
      });
      deals.push(...page.results);
      after = page.paging?.next?.after;
    } while (after && deals.length < 200);
  } catch (error) { readable(error); }
  await db.tx(async (q) => {
    for (const { id, properties: p } of deals)
      await q.query(
        `insert into deals (hubspot_id, name, stage, amount, next_step, open, synced_at) values ($1,$2,$3,$4,$5,$6,now())
         on conflict (hubspot_id) do update set name = excluded.name, stage = excluded.stage, amount = excluded.amount, next_step = excluded.next_step, open = excluded.open, synced_at = now()`,
        [id, p.dealname ?? "Untitled deal", p.dealstage ?? "", p.amount ? Number(p.amount) : null, p.hs_next_step ?? "", p.hs_is_closed !== "true"]);
    await audit(q, actor, "read deals", "hubspot", { deals: deals.length });
  });
  return { deals: deals.length };
}

/** Look up who the deal is with, and its current next step, right before preparing a follow-up. */
export async function refreshDeal(db: Db, env: Env, dealId: number): Promise<void> {
  const deal = await one<{ hubspot_id: string | null }>(db, "select hubspot_id from deals where id = $1", [dealId]);
  if (!deal?.hubspot_id || !env.HUBSPOT_TOKEN) return;
  try {
    const record = await hubspot<Item>(env, "GET", `${OBJECTS}/deals/${deal.hubspot_id}?properties=${DEAL.join(",")}&associations=contacts,companies`);
    const linked = async (type: "contacts" | "companies", properties: string): Promise<Props | null> => {
      const id = record.associations?.[type]?.results[0]?.id;
      return id ? (await hubspot<Item>(env, "GET", `${OBJECTS}/${type}/${id}?properties=${properties}`)).properties : null;
    };
    const contact = await linked("contacts", "firstname,lastname,email");
    const company = await linked("companies", "name");
    await db.query("update deals set next_step = $2, contact_name = $3, contact_email = $4, company = $5, synced_at = now() where id = $1", [
      dealId, record.properties.hs_next_step ?? "", [contact?.firstname, contact?.lastname].filter(Boolean).join(" ") || null, contact?.email ?? null, company?.name ?? null]);
  } catch (error) { readable(error); }
}

/** HubSpot stores notes as HTML. Only the words are kept. */
export const plain = (html: string) => html.replace(/<(br|\/p|\/li|\/div)[^>]*>/gi, "\n").replace(/<[^>]*>/g, "")
  .replace(/&nbsp;/g, " ").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, "&").replace(/\n{2,}/g, "\n").trim();

/** Bring a deal's latest notes into call prep, and return the company they are filed under. Read only. */
export async function importNotes(db: Db, env: Env, actor: string, dealId: number): Promise<number> {
  await refreshDeal(db, env, dealId);
  const deal = await one<{ hubspot_id: string | null; name: string; company: string | null }>(db, "select hubspot_id, name, company from deals where id = $1", [dealId]);
  if (!deal) throw new UserError("Deal not found.", 404);
  let notes: Item[] = [];
  if (deal.hubspot_id && env.HUBSPOT_TOKEN) try {
    const record = await hubspot<Item>(env, "GET", `${OBJECTS}/deals/${deal.hubspot_id}?associations=notes`);
    const ids = [...new Set((record.associations?.notes?.results ?? []).map((n) => n.id))].slice(-100);
    if (ids.length) notes = (await hubspot<{ results: Item[] }>(env, "POST", `${OBJECTS}/notes/batch/read`, { properties: ["hs_note_body", "hs_timestamp"], inputs: ids.map((id) => ({ id })) })).results;
  } catch (error) { readable(error); }
  return db.tx(async (q) => {
    const name = deal.company ?? deal.name;
    await q.query("insert into accounts (name) values ($1) on conflict (name) do nothing", [name]);
    const { id } = (await one<{ id: number }>(q, "select id from accounts where name = $1", [name]))!;
    let read = 0;
    for (const { id: noteId, properties: p } of notes) {
      const body = plain(p.hs_note_body ?? "").slice(0, 20_000);
      if (!body || !p.hs_timestamp) continue;
      await q.query("insert into account_notes (account_id, happened_on, body, hubspot_id) values ($1,$2,$3,$4) on conflict (hubspot_id) do update set body = excluded.body, happened_on = excluded.happened_on", [id, new Date(p.hs_timestamp).toISOString().slice(0, 10), body, noteId]);
      read++;
    }
    if (read) await audit(q, actor, "read notes", `deal:${dealId}`, { notes: read });
    return id;
  });
}

const html = (text: string) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/\n/g, "<br>");
const linkTo = (deal: string, type: keyof typeof TO_DEAL) => [{ to: { id: deal }, types: [{ associationCategory: "HUBSPOT_DEFINED", associationTypeId: TO_DEAL[type] }] }];

/** Each returns the id HubSpot gave the new record. Only the worker calls these, and only for approved work. */
export const WRITES = {
  note: async (env: Env, p: { deal: string; at: string; body: string }) =>
    (await hubspot<Item>(env, "POST", `${OBJECTS}/notes`, { properties: { hs_timestamp: p.at, hs_note_body: html(p.body) }, associations: linkTo(p.deal, "notes") }, true)).id,
  task: async (env: Env, p: { deal: string; due: string; subject: string; body: string }) =>
    (await hubspot<Item>(env, "POST", `${OBJECTS}/tasks`, { properties: { hs_timestamp: p.due, hs_task_subject: p.subject, hs_task_body: html(p.body), hs_task_status: "NOT_STARTED", hs_task_type: "TODO" }, associations: linkTo(p.deal, "tasks") }, true)).id,
  next_step: async (env: Env, p: { deal: string; from: string; to: string }) => {
    const { properties } = await hubspot<Item>(env, "GET", `${OBJECTS}/deals/${p.deal}?properties=hs_next_step`);
    const current = properties.hs_next_step ?? "";
    if (current === p.to) return p.deal;
    // Someone edited the deal after this was approved. Their words win.
    if (current !== p.from) throw new Error(`The next step was changed in HubSpot to "${current}", so it was left alone`);
    await hubspot(env, "PATCH", `${OBJECTS}/deals/${p.deal}`, { properties: { hs_next_step: p.to } });
    return p.deal;
  },
};
