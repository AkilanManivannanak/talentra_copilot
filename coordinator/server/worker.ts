import { audit } from "./audit.ts";
import { CHANNELS, NotConnected } from "./connectors.ts";
import type { Db } from "./db.ts";
import { accessToken, googleReady } from "./google.ts";
import { Busy, Unsure, WRITES } from "./hubspot.ts";
import { span } from "./trace.ts";

type Env = Record<string, string | undefined>;
interface Job { id: number; follow_up_id: number; kind: keyof typeof WRITES | "gmail_draft"; payload: any; attempts: number }

const LEASE_SECONDS = 60;
const MAX_ATTEMPTS = 6;
/** Requests to HubSpot at once, per copy of the app. Most of a job is waiting for an answer. */
const LANES = 4;

/** Claim one due job. `skip locked` lets several copies of the app work through the queue without taking the same job. */
async function claim(db: Db, now: Date): Promise<Job | undefined> {
  const [job] = await db.query<Job>(
    `update crm_writes set status = 'working', attempts = attempts + 1, lease_until = $1::timestamptz + make_interval(secs => ${LEASE_SECONDS})
     where id = (select id from crm_writes where status = 'queued' and next_at <= $1 order by next_at, id limit 1 for update skip locked)
     returning id, follow_up_id, kind, payload, attempts`, [now]);
  return job;
}

async function perform(db: Db, env: Env, job: Job): Promise<string | null> {
  if (job.kind === "gmail_draft") {
    const token = googleReady(env) ? await accessToken(db, env) : env.GMAIL_ACCESS_TOKEN;
    await CHANNELS.gmail_draft!(job.payload, { ...env, GMAIL_ACCESS_TOKEN: token ?? undefined });
    return null;
  }
  if (env.HUBSPOT_TOKEN && !job.payload.deal) throw new Error("This deal is not from HubSpot");
  return WRITES[job.kind](env, job.payload);
}

/** Do everything that is due. Returns how many jobs were handled. */
export async function work(db: Db, env: Env, now: () => Date = () => new Date()): Promise<number> {
  // The app stopped in the middle of these. Reading and updating is safe to repeat, creating is not.
  await db.query(
    `update crm_writes set lease_until = null, status = case when kind = 'next_step' then 'queued' else 'unsure' end,
     error = case when kind = 'next_step' then null else 'The app stopped while sending. Check before trying again.' end
     where status = 'working' and lease_until < $1`, [now()]);
  const lanes = await Promise.all(Array.from({ length: LANES }, () => drain(db, env, now)));
  return lanes.reduce((a, b) => a + b);
}

async function drain(db: Db, env: Env, now: () => Date): Promise<number> {
  let handled = 0;
  for (let job = await claim(db, now()); job; job = await claim(db, now())) {
    const current = job;
    await span(`write ${job.kind}`, { "app.job_id": job.id, "app.attempt": job.attempts }, async (s) => {
      let status = "done";
      let error: string | null = null;
      let id: string | null = null;
      let wait = 0;
      try {
        id = await perform(db, env, current);
      } catch (caught) {
        error = (caught as Error).message;
        if (caught instanceof NotConnected) { status = "not_connected"; error = `${error} is not connected`; }
        else if (caught instanceof Unsure) status = "unsure";
        else if (caught instanceof Busy && current.attempts < MAX_ATTEMPTS) { status = "queued"; wait = caught.waitSeconds ?? 2 ** current.attempts * 5; }
        else status = "failed";
      }
      s.setAttribute("app.outcome", status);
      await db.tx(async (q) => {
        await q.query("update crm_writes set status = $2, error = $3, external_id = $4, lease_until = null, next_at = $5 where id = $1", [current.id, status, error, id, new Date(now().getTime() + wait * 1000)]);
        if (status !== "queued") await audit(q, "worker", status === "done" ? "wrote" : `could not write (${status.replace("_", " ")})`, `${current.kind.replace("_", " ")}:${current.follow_up_id}`, { externalId: id });
      });
    });
    handled++;
  }
  return handled;
}

/** Check the queue every few seconds, one round at a time. */
export function startWorker(db: Db, env: Env, everyMs = 3000): () => Promise<void> {
  let stopped = false;
  let timer: NodeJS.Timeout;
  let round: Promise<unknown> = Promise.resolve();
  const loop = () => {
    round = work(db, env).catch((e: Error) => console.error("Worker:", e.message)).then(() => { if (!stopped) timer = setTimeout(loop, everyMs); });
  };
  loop();
  return async () => { stopped = true; clearTimeout(timer); await round; };
}
