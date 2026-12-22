import { createHash } from "node:crypto";
import type { Queryable } from "./db.ts";

interface Row {
  id: number;
  at: Date;
  actor: string;
  action: string;
  entity: string;
  detail: string;
  prev_hash: string;
  hash: string;
}

const digest = (r: Pick<Row, "at" | "actor" | "action" | "entity" | "detail" | "prev_hash">) =>
  createHash("sha256")
    .update(JSON.stringify([r.prev_hash, r.at.toISOString(), r.actor, r.action, r.entity, r.detail]))
    .digest("hex");

/** Append one entry. Call inside the transaction that makes the change, so neither exists without the other. */
export async function audit(q: Queryable, actor: string, action: string, entity: string, detail: object = {}) {
  await q.query("select pg_advisory_xact_lock(727274)");
  const [last] = await q.query<{ hash: string }>("select hash from audit order by id desc limit 1");
  const row = { at: new Date(), actor, action, entity, detail: JSON.stringify(detail), prev_hash: last?.hash ?? "" };
  await q.query(
    "insert into audit (at, actor, action, entity, detail, prev_hash, hash) values ($1,$2,$3,$4,$5,$6,$7)",
    [row.at, row.actor, row.action, row.entity, row.detail, row.prev_hash, digest(row)],
  );
}

/** Recompute the chain. Returns the id of the first entry that was edited or removed, or null if intact. */
export async function verifyAudit(q: Queryable): Promise<{ entries: number; brokenAt: number | null }> {
  const rows = await q.query<Row>("select * from audit order by id");
  let previous = "";
  for (const row of rows) {
    if (row.prev_hash !== previous || digest(row) !== row.hash) return { entries: rows.length, brokenAt: row.id };
    previous = row.hash;
  }
  return { entries: rows.length, brokenAt: null };
}
